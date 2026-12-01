"""E13: replay the intraday market state on 2026 (out of sample) and line it up with what happened.

Pre-registered 2026-11-26, before any 2026 output was computed.

State   signals.market_regime.intraday_state (intraday-market-state@1), frozen model
        models/intraday_range_v1.json: fit 2016-02..2024-12, validated on 2025, NEVER refit.
        So every 2026 row here is out of sample.
Data    fresh Alpaca SIP 5-minute bars 2025-11-01..2026-11-25 for SPY, QQQ (adjustment=all) and
        VIXY (split), fetched by the module's own live fetch path. 2025-11/12 only warm up the
        20-session windows; evaluation is 2026-01-02..2026-11-25.
        Parity: the fresh fetch is compared with the research cache on their overlap (..2026-11-20).
Timing  each row's available_at = clock bar close + 16 min (the SIP delay the live publisher
        waits). This is the replay's assumption, labelled; it is what a live run would have had.
Checks (fixed now)
  1. Calibration: realised rest-of-day range / typical-at-that-clock, by published bucket. The state
     is useful only if realised ratios rise monotonically QUIET < NORMAL < ACTIVE < VOLATILE.
  2. Skill: MSE of log rest-of-day range vs (a) a time-of-day-only forecast (the training median
     at each clock) and (b) the same frozen model fed the 10:00 session features all day (E5's
     "compute once at 10:00" arm), overall and by month. The 30-minute state should beat both.
  3. Recent window: 2026-10-01..2026-11-25 (the selloff), same metrics, plus a picture.
Direction is not tested: the state publishes no direction (E5).

    PYTHONPATH=. .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e13_intraday_state_replay.py
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.market_regime import intraday_state as I  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
CACHE = REPO / "Data" / "research" / "regime_40y" / "bars_5m_e13"  # fresh fetch, immutable once written
FETCH_START = datetime(2025, 11, 1, tzinfo=timezone.utc)
FETCH_END = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
EVAL_START, RECENT_START = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01")
ORDER = ["QUIET", "NORMAL", "ACTIVE", "VOLATILE"]


def fresh_bars(sym: str) -> pd.DataFrame:
    path = CACHE / f"{sym}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    d = I._fetch_5m(sym, FETCH_START, FETCH_END, feed="SIP")
    d = d.reset_index() if "timestamp" not in d.columns else d
    d.to_parquet(path)
    (CACHE / f"{sym}_manifest.json").write_text(json.dumps({
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(), "rows": len(d),
        "source": f"alpaca SIP 5Min adjustment={'split' if sym == I.VOL_PROXY else 'all'}",
        "start": FETCH_START.isoformat(), "end": FETCH_END.isoformat()}))
    return d


def parity(sym: str, fresh: pd.DataFrame) -> dict:
    cache = pd.read_parquet(I.TRAIN_BARS[sym])
    a = I.normalize_bars(cache).set_index(["session", "bar_min"])
    b = I.normalize_bars(fresh).set_index(["session", "bar_min"])
    common = a.index.intersection(b.index)
    lo = b.index.get_level_values(0).min()
    a_win = a[a.index.get_level_values(0) >= lo]
    diff = (a.loc[common, "close"] - b.loc[common, "close"]).abs() / a.loc[common, "close"]
    return {"overlap_bars": int(len(common)), "cache_bars_in_window_missing_from_fresh": int(len(a_win.index.difference(b.index))),
            "max_rel_close_diff": float(diff.max()), "share_close_diff_gt_1bp": float((diff > 1e-4).mean())}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    model = I.load_model()
    raw = {s: fresh_bars(s) for s in (*I.SYMBOLS, I.VOL_PROXY)}
    par = {s: parity(s, raw[s]) for s in raw}
    print("parity vs research cache:", json.dumps(par, indent=1), flush=True)
    vixy = I.normalize_bars(raw[I.VOL_PROXY])
    fomc = I.fomc_statement_days()
    parts = []
    for sym in I.SYMBOLS:
        st = I.session_states(sym, I.normalize_bars(raw[sym]), vixy, fomc_days=fomc, with_targets=True)
        parts.append(I.apply_model(st, model))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["session"] >= EVAL_START].reset_index(drop=True)
    df["typical"] = model.typical(df["symbol"], df["clock_min"])
    df["realised_ratio"] = np.exp(df["y_range"]) / df["typical"]
    df["available_at"] = [I.clock_as_of(s, c) + I.SIP_DELAY for s, c in zip(df["session"], df["clock_min"])]
    df.to_parquet(OUT / "e13_replay_rows.parquet")

    scored = df.dropna(subset=["y_range", "range_ratio"]).copy()
    # (a) time-of-day only: training medians in log space are the model's typical table
    scored["pred_tod"] = np.log(scored["typical"])
    scored["pred"] = np.log(scored["forecast_rest_range_pct"] / 100.0)
    # (b) 10:00 state carried all day (E5 arm b): re-predict with session features frozen at 10:00,
    #     clock-dependent inputs (minutes left, FOMC-after-14:05) kept current.
    first = scored[scored["clock_min"] == 600].set_index(["symbol", "session"])[list(I.SESSION_FEATURES)]
    carried = scored.drop(columns=list(I.SESSION_FEATURES)).join(first, on=["symbol", "session"])
    ok_b = carried[list(I.MODEL_FEATURES)].notna().all(axis=1)
    scored["pred_10am"] = np.nan
    scored.loc[ok_b.to_numpy(), "pred_10am"] = model.predict_log_range(carried.loc[ok_b])

    def block(d: pd.DataFrame) -> dict:
        y = d["y_range"]
        out = {"rows": int(len(d)), "sessions": int(d["session"].nunique()),
               "mse_model": float(((y - d["pred"]) ** 2).mean()),
               "mse_time_of_day": float(((y - d["pred_tod"]) ** 2).mean()),
               "mse_10am_state": float(((y - d["pred_10am"]) ** 2).mean()),
               "corr_model": float(np.corrcoef(y, d["pred"])[0, 1])}
        out["reduction_vs_time_of_day"] = 1 - out["mse_model"] / out["mse_time_of_day"]
        out["reduction_vs_10am_state"] = 1 - out["mse_model"] / out["mse_10am_state"]
        return out

    summary = {"parity": par, "model_meta": {k: model.meta[k] for k in ("train_start", "train_end", "validation_year")}}
    for sym in I.SYMBOLS:
        s = scored[scored["symbol"] == sym]
        summary[sym] = {"all_2026": block(s), "recent_2026_10_01_on": block(s[s["session"] >= RECENT_START])}
        cal = s.groupby("range_state")["realised_ratio"].agg(["count", "median", "mean"])
        cal["share_of_rows"] = cal["count"] / cal["count"].sum()
        summary[sym]["calibration_by_state"] = cal.reindex([o for o in ORDER if o in cal.index]).round(3).to_dict("index")
        rec = s[s["session"] >= RECENT_START]
        summary[sym]["recent_state_mix"] = rec["range_state"].value_counts(normalize=True).round(3).to_dict()
        summary[sym]["by_month"] = {
            str(k): {"rows": int(len(g)), "red_vs_tod": round(1 - ((g.y_range - g.pred) ** 2).mean() / ((g.y_range - g.pred_tod) ** 2).mean(), 3),
                     "median_forecast_ratio": round(float(g.range_ratio.median()), 2), "median_realised_ratio": round(float(g.realised_ratio.median()), 2)}
            for k, g in s.groupby(s["session"].dt.to_period("M"))}
    (OUT / "e13_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "parity"}, indent=1, default=str))

    # Session-level table for the recent window: what the state said at 10:00 / 12:00 / 14:30, and what happened.
    rec = df[df["session"] >= RECENT_START]
    piv = rec[rec["clock_min"].isin([600, 720, 870])].pivot_table(
        index=["session", "symbol"], columns="clock_min", values=["range_state", "range_ratio", "realised_ratio"], aggfunc="first")
    piv.columns = [f"{a}_{b // 60:02d}{b % 60:02d}" for a, b in piv.columns]
    piv.reset_index().to_csv(OUT / "e13_recent_sessions.csv", index=False)
    plot(df, model)
    return 0


def plot(df: pd.DataFrame, model) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"QUIET": "#4C9F70", "NORMAL": "#9AA5B1", "ACTIVE": "#E39B2F", "VOLATILE": "#C8423B", "UNKNOWN": "#FFFFFF"}
    s = df[(df["symbol"] == "SPY") & (df["session"] >= RECENT_START)].sort_values(["session", "clock_min"]).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(s))
    ax1.plot(x, s["close"], color="black", lw=1.0, label="SPY close at each 30-min clock (SIP, dividend-adjusted)")
    for state, c in colors.items():
        m = s["range_state"] == state
        if m.any():
            ax1.scatter(x[m], s.loc[m, "close"], color=c, s=14, zorder=3, label=f"state {state}")
    ax1.set_ylabel("SPY ($, adjusted)")
    ax1.legend(loc="lower left", fontsize=8, ncol=3)
    ax1.set_title("Intraday market state, SPY, 2026-10-01..2026-11-25, 10:00-15:30 ET every 30 min\n"
                  "OUT-OF-SAMPLE REPLAY: model frozen on 2016-2024 (validated 2025); available_at = bar close + 16 min (SIP)")
    ax2.plot(x, s["range_ratio"], color="#1F5A99", lw=1.0, label="forecast rest-of-day range / typical at that clock")
    ax2.plot(x, s["realised_ratio"], color="#C8423B", lw=0.8, alpha=0.7, label="realised rest-of-day range / typical")
    for edge, lab in I.RANGE_BUCKETS[:-1]:
        ax2.axhline(edge, color="grey", lw=0.6, ls="--")
    ax2.set_yscale("log")
    ax2.set_ylabel("ratio (log scale)")
    ax2.legend(loc="upper left", fontsize=8)
    starts = s.index[s["clock_min"] == s.groupby("session")["clock_min"].transform("min")]
    ticks = starts[::3]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([s.loc[i, "session"].strftime("%m-%d") for i in ticks], rotation=0, fontsize=8)
    ax2.set_xlabel("session (ET); each tick group = one session's 12 clocks, overnight gaps removed")
    fig.tight_layout()
    fig.savefig(OUT / "e13_spy_recent_state.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
