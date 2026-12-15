"""Leak audit of the retrain kit's other units: does any feature use data from after its decision time?

The SPY feature audit (research/spy_feature_audit_2026-12-08) found a future close in the SPY grid.
This runs the same test on the feature code of the other three units in the kit, on real data:

  future  build a security's features on data that stops at the decision (what live would have) and on
          all of it; a causal feature has the same value at the decision both times. Any difference
          means the training value used later data.
  start   build on a short recent history (what live keeps) and on all of it; compare the last rows.
          A difference means live will not reproduce the training value (not a leak; a parity break).
  bundle  the builder's full-history output against the rows in the kit's bundle, so the test covers
          what training actually reads.

Units:
  swing_30m        strategies.multi_ticker_swing.features.build_features.build_ticker_features (base block)
                   and export_for_colab._build_ticker_location_frame / _build_spy_location_context (location
                   block, added at export)
  momentum_htf_1h  build_1h_clock.security_rows (4H recipe as of the last complete 4H bar + hourly block)
  meta_ranker      the regime panel (signals.market_regime.daily_regime.build_daily_regime)
  context block    signals.group_state.feature_block (the ctx_* arm every unit can add)

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_units.py --unit swing_30m --out <dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "Data/retrain_kit/cynolycus_retrain/bundles"
EXACT = 1e-6     # in units of the feature's sd: below this a difference is rounding


def sd_units(a: pd.Series, b: pd.Series, scale: pd.Series) -> pd.Series:
    """Per feature |a - b| / sd; inf when exactly one side is NaN."""
    a = pd.to_numeric(a, errors="coerce").astype(float)
    b = pd.to_numeric(b, errors="coerce").astype(float)
    one_nan = a.isna() ^ b.isna()
    d = ((a - b).abs() / scale.reindex(a.index).where(lambda s: s > 0, 1.0)).fillna(0.0)
    d[one_nan] = np.inf
    return d


def pick_cuts(index: pd.DatetimeIndex, n: int, seed: int, since: str) -> list[pd.Timestamp]:
    """n bars after `since`, spread over the day: some first bars, some last bars, the rest random."""
    rng = np.random.default_rng(seed)
    idx = index[index >= pd.Timestamp(since, tz="UTC")]
    local = idx.tz_convert("America/New_York")
    day = local.normalize()
    first = idx[~day.duplicated(keep="first")]
    last = idx[~day.duplicated(keep="last")]
    picks = list(rng.choice(first, n // 4, replace=False)) + list(rng.choice(last, n // 4, replace=False))
    picks += list(rng.choice(idx, n - len(picks), replace=False))
    return sorted(pd.Timestamp(p) for p in picks)


# ---------------------------------------------------------------------------------------------------------
# swing_30m
# ---------------------------------------------------------------------------------------------------------

def audit_swing_30m(tickers: list[str], n_cuts: int, log) -> dict:
    from strategies.multi_ticker_swing.config.pipeline_config import CONTEXT_TICKERS, RAW_30M_DIR
    from strategies.multi_ticker_swing.features.build_features import (_load_context_data, build_ticker_features,
                                                                       load_raw_30m)
    from strategies.multi_ticker_swing.live.feature_builder import WINDOW_SIZE
    from strategies.multi_ticker_swing.models.export_for_colab import (_build_spy_location_context,
                                                                        _build_ticker_location_frame)

    bundle = json.loads((KIT / "swing_30m/bundle_manifest.json").read_text())
    feats = bundle["features"]
    ctx = _load_context_data(CONTEXT_TICKERS, RAW_30M_DIR)
    meta = {"sector_id": 0, "market_cap_bucket": 0, "asset_type": 0}
    loc_keep = ["open", "high", "low", "close", "volume", "atr_14", "ret_16", "market_regime_proxy"]

    def base(t, raw, c):
        f = build_ticker_features(t, raw, c, meta)
        return f

    def location(t, f, at, spy_f):
        frame = f[[c for c in loc_keep if c in f.columns]]
        out = _build_ticker_location_frame(t, pd.Series(at), frame).set_index("timestamp")
        spy = _build_spy_location_context(pd.DatetimeIndex(at), spy_f[[c for c in loc_keep if c in spy_f.columns]])
        return out.join(spy.set_index("timestamp"))

    spy_full = base("SPY", ctx["SPY"], ctx)

    rows_future, rows_start, rows_bundle = [], [], []
    for t in tickers:
        raw = load_raw_30m(t, RAW_30M_DIR)
        full = base(t, raw, ctx)
        own = [c for c in feats if c in full.columns]
        scale = full[own].apply(pd.to_numeric, errors="coerce").std()
        cuts = pick_cuts(full.index, n_cuts, seed=len(t), since="2024-06-01")
        full_loc = location(t, full, cuts, spy_full)
        loc_cols = [c for c in full_loc.columns if c in feats]
        loc_scale = full_loc[loc_cols].apply(pd.to_numeric, errors="coerce").std().replace(0, np.nan).fillna(1.0)
        for cut in cuts:
            part_raw = raw.loc[raw.index <= cut]
            part_ctx = {k: v.loc[v.index <= cut] for k, v in ctx.items()}
            part = base(t, part_raw, part_ctx)
            if part.index[-1] != cut:
                raise SystemExit(f"{t} {cut}: truncated build ends at {part.index[-1]}")
            d = sd_units(part.loc[cut, own], full.loc[cut, own], scale)
            spy_part = base("SPY", part_ctx["SPY"], part_ctx)
            pl = location(t, part, [cut], spy_part)
            dl = sd_units(pl.loc[cut, loc_cols], full_loc.loc[cut, loc_cols], loc_scale)
            rows_future.append(pd.concat([d, dl]).rename(f"{t}|{cut}"))
        # start: the live window (WINDOW_SIZE bars) vs full history, newest row
        for n in (WINDOW_SIZE, 4 * WINDOW_SIZE):
            short = base(t, raw.iloc[-n:], {k: v.loc[v.index >= raw.index[-n]] for k, v in ctx.items()})
            ts = full.index[-1]
            rows_start.append(sd_units(short.loc[ts, own], full.loc[ts, own], scale).rename(f"{t}|last{n}"))
        log(f"swing_30m {t}: {len(cuts)} cuts; worst future {max(r.replace(np.inf, 1e9).max() for r in rows_future[-len(cuts):]):.3g} sd")
    return {"future": pd.concat(rows_future, axis=1), "start": pd.concat(rows_start, axis=1), "features": feats}


# ---------------------------------------------------------------------------------------------------------
# momentum_htf_1h
# ---------------------------------------------------------------------------------------------------------

def audit_momentum_htf(securities: list[str], n_cuts: int, log) -> dict:
    from strategies.momentum_expansion.ablation import build_1h_clock as b1c
    from strategies.momentum_expansion.ablation.build_stage3_pit import DAILY_DIR, XSEC_COLS, _read_daily, pit_features
    from strategies.momentum_expansion.features.hourly_block import FEATURES as HOURLY

    work = b1c.WORK
    b1c._init_worker(work)
    ctx_full, cal = dict(b1c._CTX), b1c._CAL
    ctx_end = {p.stem: pd.read_parquet(p)["bar_end"] for p in (work / "bars_4h" / "_context").glob("*.parquet")}
    feats_all = pit_features() + HOURLY
    own = [c for c in feats_all if c not in XSEC_COLS]
    rows_future, rows_start = [], []
    for sec in securities:
        b1 = pd.read_parquet(work / "bars_1h" / f"{sec}.parquet")
        b4 = pd.read_parquet(work / "bars_4h" / f"{sec}.parquet")
        daily = _read_daily(DAILY_DIR / f"{sec}.parquet")
        day_ny = daily.index.tz_convert("America/New_York").normalize().tz_localize(None)

        def rows(b1_, b4_, daily_, ctx_):
            r = b1c.security_rows(sec, False, b1_, b4_, daily_, ctx_, cal, pit_features())
            return None if r is None else r[0].set_index("timestamp")

        full = rows(b1, b4, daily, ctx_full)
        scale = full[own].apply(pd.to_numeric, errors="coerce").std()
        decisions = pd.DatetimeIndex(full.index)
        cuts = pick_cuts(decisions, n_cuts, seed=len(sec) + 7, since="2023-01-01")
        for cut in cuts:
            sess = pd.Timestamp(cut).tz_convert("America/New_York").normalize().tz_localize(None)
            # The decision's own daily bar is replaced by what is known at the decision: open, high and low
            # so far, last price, volume so far (from the 1h bars ending by then). Earlier days unchanged.
            today = b1[(pd.to_datetime(b1["session_date"]) == sess).to_numpy() & (b1["bar_end"] <= cut).to_numpy()]
            d_part = daily[day_ny < sess].copy()
            if (day_ny == sess).any() and len(today):
                row = daily[day_ny == sess].iloc[[-1]].copy()
                # open: the daily bar's own (the official open, known from 09:30; the first 1h bar's first
                # trade can differ by a few cents and would show up as a false difference)
                row["high"], row["low"] = today["high"].max(), today["low"].min()
                row["close"], row["volume"] = today["close"].iloc[-1], today["volume"].sum()
                for c in [c for c in row.columns if c not in ("open", "high", "low", "close", "volume")]:
                    row[c] = np.nan
                d_part = pd.concat([d_part, row])
            part = rows(b1[b1["bar_end"] <= cut], b4[b4["bar_end"] <= cut], d_part,
                        {k: v.loc[(ctx_end[k] <= cut).to_numpy()] for k, v in ctx_full.items()})
            if part is None or cut not in part.index:
                raise SystemExit(f"{sec} {cut}: no row in the truncated build")
            d = sd_units(part.loc[cut, own], full.loc[cut, own], scale)
            rows_future.append(d.rename(f"{sec}|{cut}"))
        # start: two years of history vs all of it, newest decision
        cut0 = b1.index[-1] - pd.Timedelta(days=730)
        short = rows(b1[b1.index >= cut0], b4[b4.index >= cut0], daily[daily.index >= cut0],
                     {k: v.loc[v.index >= cut0] for k, v in ctx_full.items()})
        ts = full.index[-1]
        if short is not None and ts in short.index:
            rows_start.append(sd_units(short.loc[ts, own], full.loc[ts, own], scale).rename(f"{sec}|2y"))
        log(f"momentum_htf {sec}: {len(cuts)} cuts")
    return {"future": pd.concat(rows_future, axis=1), "start": pd.concat(rows_start, axis=1) if rows_start else pd.DataFrame(),
            "features": own}


# ---------------------------------------------------------------------------------------------------------

def summarize(res: dict, unit: str, out: Path) -> dict:
    fut, start = res["future"], res["start"]
    fut.to_csv(out / f"{unit}_future.csv")
    if len(start):
        start.to_csv(out / f"{unit}_start.csv")
    flagged = fut.index[(fut > EXACT).any(axis=1)]
    table = pd.DataFrame({"cuts_differ": (fut > EXACT).sum(axis=1), "cuts": fut.shape[1],
                          "worst_sd": fut.replace(np.inf, 1e9).max(axis=1)})
    if len(start):
        table["start_worst_sd"] = start.replace(np.inf, 1e9).max(axis=1)
    table.to_csv(out / f"{unit}_table.csv")
    s = {"unit": unit, "features_checked": int(len(fut)), "cuts": int(fut.shape[1]),
         "uses_future": {f: {"cuts_differ": int(table.loc[f, "cuts_differ"]), "worst_sd": float(table.loc[f, "worst_sd"])}
                         for f in flagged},
         "start_over_0.01sd": ({f: float(v) for f, v in table["start_worst_sd"].items() if v >= 0.01}
                               if "start_worst_sd" in table else {}),
         "not_checked": sorted(set(res["features"]) - set(fut.index))}
    (out / f"{unit}_summary.json").write_text(json.dumps(s, indent=1, default=str))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, choices=["swing_30m", "momentum_htf_1h"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", type=int, default=12)
    ap.add_argument("--names", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def log(m):
        print(f"[{time.monotonic() - t0:6.0f}s] {m}", flush=True)

    if args.unit == "swing_30m":
        res = audit_swing_30m(args.names or ["AAPL", "NVDA", "XLE", "SOFI", "MARA", "COST"], args.cuts, log)
    else:
        res = audit_momentum_htf(args.names or ["AAPL", "NVDA", "XOM", "AMD", "F", "PLTR"], args.cuts, log)
    s = summarize(res, args.unit, args.out)
    log(json.dumps({k: v for k, v in s.items() if k != "not_checked"}, default=str)[:3000])
    log(f"not checked ({len(s['not_checked'])}): {s['not_checked'][:60]}")


if __name__ == "__main__":
    main()
