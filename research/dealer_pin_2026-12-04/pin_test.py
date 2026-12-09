"""Pre-registered dealer-level pin test (see PLAN.md, written before this ran).

    PYTHONPATH=. .venv/bin/python research/dealer_pin_2026-12-04/pin_test.py

Levels: archived per-minute ladders, live definitions (_core_levels_from_ladder, q=0.90), latest snapshot
at or before each decision time and at most 5 minutes old. Prices: Alpaca SIP 1-minute raw bars (cached
under Data/research/dealer_pin_2026-12-04/bars_1m). Sealed window 2026-10-01..2026-11-30 excluded.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import is_early_close, is_trading_day
from strategies.dealer_positioning.levels import _core_levels_from_ladder

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
BARS = REPO / "Data/research/dealer_pin_2026-12-04/bars_1m"
SYMBOLS = ["SPY", "QQQ", "IWM"]
TIMES = [time(11), time(12), time(13), time(14), time(15)]
SEALED = (date(2026, 10, 1), date(2026, 11, 30))
MAX_AGE = timedelta(minutes=5)
NY = "America/New_York"
RNG = np.random.default_rng(20261204)
FNAME = re.compile(r"gamma_ladder_(\d{8}T\d{6})(?:\.\d+)?_")


def load_bars(sym: str) -> pd.DataFrame:
    path = BARS / f"{sym}.parquet"
    if not path.exists():
        from alpaca.data.enums import DataFeed

        from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday
        df = fetch_intraday(ticker=sym, start="2026-06-11T00:00:00Z", end="2026-12-04T00:00:00Z", timeframe="1Min",
                            limit=None, adjustment="raw", feed=DataFeed.SIP, regular_hours_only=True)
        BARS.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        tcol = next(c for c in df.columns if c.lower() in ("timestamp", "time", "t"))
        df = df.set_index(pd.to_datetime(df[tcol], utc=True))
    if isinstance(df.index, pd.MultiIndex):
        df = df.droplevel(0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()[["open", "high", "low", "close"]]


def ladder_index(sym: str) -> pd.Series:
    files = sorted((REPO / f"Data/dealer_positioning/{sym}/snapshots").glob("gamma_ladder_*.csv"))
    ts = [pd.Timestamp(datetime.strptime(FNAME.match(f.name).group(1), "%Y%m%dT%H%M%S"), tz="UTC") for f in files]
    return pd.Series(files, index=pd.DatetimeIndex(ts)).sort_index()


def build_rows() -> pd.DataFrame:
    rows = []
    for sym in SYMBOLS:
        bars, idx = load_bars(sym), ladder_index(sym)
        et = bars.index.tz_convert(NY)
        for day, day_bars in bars.groupby(et.date):
            if not is_trading_day(day) or is_early_close(day) or SEALED[0] <= day <= SEALED[1]:
                continue
            last = day_bars.iloc[-1]
            if pd.Timestamp(day_bars.index[-1]).tz_convert(NY).time() < time(15, 59):
                continue                                   # incomplete session
            for t in TIMES:
                t_utc = pd.Timestamp(datetime.combine(day, t), tz=NY).tz_convert("UTC")
                cand = idx[(idx.index <= t_utc) & (idx.index >= t_utc - MAX_AGE)]
                at = day_bars[day_bars.index == t_utc - pd.Timedelta(minutes=1)]   # the bar that ENDS at t
                rest = day_bars[day_bars.index >= t_utc]
                if cand.empty or at.empty or rest.empty:
                    continue
                lad = pd.read_csv(cand.iloc[-1])
                spot = float(lad["spot"].iloc[0])
                lv = _core_levels_from_ladder(lad, spot, 0.90)
                if lv["call_wall"] is None or lv["put_wall"] is None:
                    continue
                rows.append({"symbol": sym, "session": pd.Timestamp(day), "t": t.strftime("%H:%M"),
                             "snap_age_s": (t_utc - cand.index[-1]).total_seconds(), "snap_spot": spot,
                             "p": float(at["close"].iloc[0]), "close": float(last["close"]),
                             "hi": float(rest["high"].max()), "lo": float(rest["low"].min()),
                             "pw": lv["put_wall"], "cw": lv["call_wall"], "mag": lv["nearest_magnet"],
                             "flip": lv["gamma_flip"], "net_gex": lv["total_gex"]})
    return pd.DataFrame(rows)


def outcomes(df: pd.DataFrame, pw, cw, mag, flip) -> pd.DataFrame:
    return pd.DataFrame({
        "H1": ((df["close"] >= pw) & (df["close"] <= cw)).astype(float),
        "H2": ((df["lo"] >= pw) & (df["hi"] <= cw)).astype(float),
        "H3": (df["close"] - mag).abs() / df["p"],
        "H4": (df["close"] - flip).abs() / df["p"],
    }, index=df.index)


def transplant_control(df: pd.DataFrame) -> pd.DataFrame:
    """Mean outcome over every other session's levels (same symbol, same time), re-anchored to this price."""
    out = pd.DataFrame(index=df.index, columns=["H1", "H2", "H3", "H4"], dtype=float)
    for (_, _), g in df.groupby(["symbol", "t"]):
        off = {k: ((g[k] - g["p"]) / g["p"]).to_numpy() for k in ("pw", "cw", "mag", "flip")}
        p, c, hi, lo = (g[k].to_numpy()[:, None] for k in ("p", "close", "hi", "lo"))
        lev = {k: p * (1 + v[None, :]) for k, v in off.items()}               # rows = this session, cols = donors
        donor = ~np.eye(len(g), dtype=bool)
        h = {"H1": (c >= lev["pw"]) & (c <= lev["cw"]), "H2": (lo >= lev["pw"]) & (hi <= lev["cw"]),
             "H3": np.abs(c - lev["mag"]) / p, "H4": np.abs(c - lev["flip"]) / p}
        for k, m in h.items():
            m = np.where(donor & ~np.isnan(np.asarray(m, dtype=float)), m, np.nan).astype(float)
            out.loc[g.index, k] = np.nanmean(m, axis=1)
    return out


def boot(per_session: pd.Series, n: int = 10_000) -> dict:
    x = per_session.dropna().to_numpy()
    if len(x) < 5:
        return {"n_sessions": int(len(x))}
    draws = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    se = float(draws.std(ddof=1))
    return {"n_sessions": int(len(x)), "mean": float(x.mean()), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "se": se, "mde80": 2.8 * se}


def summarize(df: pd.DataFrame, act: pd.DataFrame, ctl: pd.DataFrame, cen: pd.DataFrame, label: str) -> dict:
    res = {"label": label, "rows": int(len(df))}
    for h in ("H1", "H2", "H3", "H4"):
        eff = (act[h] - ctl[h]).groupby(df["session"]).mean()
        res[h] = {"actual": float(act[h].mean()), "transplant": float(ctl[h].mean()), "effect": boot(eff)}
        if h in ("H1", "H2"):
            res[h]["centred_band"] = float(cen[h].mean())
            res[h]["effect_vs_centred"] = boot((act[h] - cen[h]).groupby(df["session"]).mean())
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_rows()
    # data checks: the snapshot's own spot must match the bar price at t, or the levels are mis-timed
    gap = (df["snap_spot"] / df["p"] - 1).abs()
    checks = {"rows": len(df), "sessions": int(df["session"].nunique()), "by_symbol": df["symbol"].value_counts().to_dict(),
              "first": str(df["session"].min().date()), "last": str(df["session"].max().date()),
              "snap_age_s_median": float(df["snap_age_s"].median()), "spot_vs_bar_median_pct": float(gap.median() * 100),
              "spot_vs_bar_p99_pct": float(gap.quantile(0.99) * 100),
              "price_between_walls_at_t": float(((df["p"] >= df["pw"]) & (df["p"] <= df["cw"])).mean()),
              "band_width_pct_median": float(((df["cw"] - df["pw"]) / df["p"]).median() * 100)}
    print(json.dumps(checks, indent=1, default=str))
    if checks["spot_vs_bar_p99_pct"] > 0.5:
        raise SystemExit("snapshot spot and bar price disagree: levels may be mis-timed")
    df = df.reset_index(drop=True)
    act = outcomes(df, df["pw"], df["cw"], df["mag"], df["flip"])
    ctl = transplant_control(df)
    w = (df["cw"] - df["pw"]) / 2
    cen = outcomes(df, df["p"] - w, df["p"] + w, df["p"], df["p"])
    med = df["session"].median()
    results = {"checks": checks,
               "all": summarize(df, act, ctl, cen, "all"),
               "first_half": summarize(df[df.session <= med], act[df.session <= med], ctl[df.session <= med], cen[df.session <= med], "first half"),
               "second_half": summarize(df[df.session > med], act[df.session > med], ctl[df.session > med], cen[df.session > med], "second half"),
               "gex_pos": summarize(df[df.net_gex > 0], act[df.net_gex > 0], ctl[df.net_gex > 0], cen[df.net_gex > 0], "net GEX > 0"),
               "gex_neg": summarize(df[df.net_gex <= 0], act[df.net_gex <= 0], ctl[df.net_gex <= 0], cen[df.net_gex <= 0], "net GEX <= 0")}
    for sym in SYMBOLS:
        m = df.symbol == sym
        results[sym] = summarize(df[m], act[m], ctl[m], cen[m], sym)
    for t in sorted(df["t"].unique()):
        m = df.t == t
        results[f"t_{t}"] = summarize(df[m], act[m], ctl[m], cen[m], f"t={t}")
    df.join(act.add_prefix("act_")).join(ctl.add_prefix("ctl_")).to_parquet(OUT / "rows.parquet", index=False)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str))

    def line(r, h):
        e = r[h]["effect"]
        ci = e.get("ci95", [np.nan, np.nan])
        return (f"{r['label']:>14} {h}: actual {r[h]['actual']:.3f} transplant {r[h]['transplant']:.3f} "
                f"effect {e.get('mean', np.nan):+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] MDE80 {e.get('mde80', np.nan):.4f} n={e.get('n_sessions')}")
    for key in ["all", "first_half", "second_half", "gex_pos", "gex_neg", *SYMBOLS] + [k for k in results if k.startswith("t_")]:
        for h in ("H1", "H2", "H3", "H4"):
            print(line(results[key], h))
        if key == "all":
            for h in ("H1", "H2"):
                e = results[key][h]["effect_vs_centred"]
                print(f"{'':>14} {h} vs same-width centred band ({results[key][h]['centred_band']:.3f}): "
                      f"{e['mean']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
