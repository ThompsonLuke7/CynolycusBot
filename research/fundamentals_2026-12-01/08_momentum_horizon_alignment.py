"""Experiment 06: do the fundamentals signals carry information at the MOMENTUM unit's horizon and universe?

    .venv/bin/python research/fundamentals_2026-12-01/08_momentum_horizon_alignment.py > research/fundamentals_2026-12-01/08_results.txt

Why: experiments 02-04 used month-end decisions, the top 1,000 by liquidity and 1-12 month forward returns.
The retrain's momentum unit (strategies/model_training/retrain/momentum_htf.py, matrix build_1h_clock.py)
decides intraday on the top 1,500 by lagged 20-session dollar volume (lagged close >= $1) and labels the
SPY-excess 20-session return ranked WITHIN its volatility decile (L2_20). Before a fundamentals block is
offered to that unit as an arm, check the signals on that universe and label.

Approximation (fixed before the run): weekly decisions at a session's close D (every 5th session), every input
through D (fundamentals filed strictly before D), target = adjusted close D+20 / close D minus SPY's, ranked
within D's decile of 20-session realized volatility (the unit uses ATR%; entry at the next 1h open). Delisted
names are held at their last close. Universe: raw close at D >= $1, top 1,500 by the 20-session mean dollar
volume through D, every PIT stock (with or without fundamentals).

Pre-registered (2026-12-02, before the first run). Decisions 2019-07..2024-12 (momentum's out-of-fold span,
stopping before the fundamentals test months 2025-01..08 and the 2026-05-15 sealed test):
  A1  vol-neutral IC of QMJ with the label's rank > 0, t >= 3 (half-year block bootstrap); ROE and FCF margin
      secondary. Also after neutralizing on size, 12-1 momentum, 20-session return and volatility (the
      momentum model already sees price features; this asks what fundamentals add).
  A2  within cyclical industries, IC of E/P < 0.
  Decision: offer fundamentals to the momentum retrain as an arm (with the arm-X keep rule) only if A1 holds
  for QMJ raw AND its neutralized t >= 2. Otherwise fundamentals stay in the long-term sleeve only.
  Also reported: the L2_20 hit rate (top quintile within vol decile, base 20%) in QMJ's top and bottom fifth.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from fstats import block_stats, fmt, ic_per_date, neutralize  # noqa: E402
from signals.fundamentals.pit_features import (  # noqa: E402
    CIK_MAP, anchor_market_cap, asof_join, industry_flags, quarterly_all, valuation_ratios,
)

FD = REPO / "Data" / "research" / "fundamentals"
FIRST, LAST = pd.Timestamp("2019-07-01"), pd.Timestamp("2024-12-31")
H, STEP, TOP_N = 20, 5, 1500


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_rows() -> pd.DataFrame:
    bp = _load("bp", HERE / "02_build_panel.py")
    scr = _load("scr", HERE / "04_quality_value_screen.py")
    adj = pd.read_parquet(FD / "px_adj.parquet").loc[:"2025-02-28"]
    raw = pd.read_parquet(FD / "px_raw.parquet").loc[:"2025-02-28"]
    dv = pd.read_parquet(FD / "px_dv.parquet").loc[:"2025-02-28"]
    spy = adj["SPY"].dropna()
    cal = spy.index
    stocks = [c for c in adj.columns if c != "SPY"]
    adj, raw, dv = adj[stocks].reindex(cal), raw[stocks].reindex(cal), dv[stocks].reindex(cal)
    pos = np.arange(len(cal))
    dec = pos[(cal >= FIRST) & (cal <= LAST)][::STEP]
    adj_ff = adj.ffill()
    adv20 = dv.rolling(20, min_periods=10).mean()
    r = np.log(adj / adj.shift(1))
    rv20 = r.rolling(20, min_periods=15).std()
    raw_ff5 = raw.ffill(limit=5)
    frames = []
    for i in dec:
        d = cal[i]
        live = adj.iloc[max(i - 5, 0):i + 1].notna().any() & (raw_ff5.iloc[i] >= 1.0)
        a = adv20.iloc[i].where(live).dropna().sort_values(ascending=False).head(TOP_N)
        ids = a.index
        f = pd.DataFrame({"sec_id": ids, "date": d, "adj_d": adj_ff.iloc[i][ids].values,
                          "rv20": rv20.iloc[i][ids].values})
        f["fwd"] = adj_ff.iloc[min(i + H, len(cal) - 1)][ids].values / f["adj_d"].values - 1
        f["xret"] = f["fwd"] - (spy.iloc[min(i + H, len(cal) - 1)] / spy.iloc[i] - 1)
        f["mom_12_1"] = adj_ff.iloc[i - 21][ids].values / adj_ff.iloc[max(i - 252, 0)][ids].values - 1
        f["ret_20"] = f["adj_d"].values / adj_ff.iloc[i - 20][ids].values - 1
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    # label: rank of the SPY-excess return within the date's volatility decile
    rows["vdec"] = rows.groupby("date")["rv20"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    rows["y_rank"] = rows.groupby(["date", "vdec"])["xret"].rank(pct=True)
    rows["y_L2"] = (rows["y_rank"] > 0.8).astype(float).where(rows["y_rank"].notna())
    # fundamentals, strictly before D
    m = pd.read_parquet(CIK_MAP, columns=["sec_id", "cik", "method", "valid", "sic"])
    m.loc[(m["method"] == "fulltext") & ~m["valid"].fillna(False).astype(bool), "cik"] = None
    rows = rows.merge(m[["sec_id", "cik", "sic"]], on="sec_id", how="left")
    q = quarterly_all(ciks=set(rows["cik"].dropna()))
    rows = asof_join(rows, q)
    rows["mcap"] = anchor_market_cap(rows, adj, raw)
    rows = valuation_ratios(rows).join(industry_flags(rows["sic"]))
    dates = pd.DatetimeIndex(sorted(rows["date"].unique()))
    pf = bp.price_features(pd.concat([adj, spy.rename("SPY")], axis=1), dv.reindex(columns=list(adj.columns) + ["SPY"]),
                           spy, dates)
    for k in ("beta", "vol_1y"):
        s = pf[k].stack()
        s.index.names = ["date", "sec_id"]
        rows = rows.merge(s.rename(k).reset_index(), on=["date", "sec_id"], how="left")
    return scr.add_composites(rows)


def main() -> None:
    rows = build_rows()
    print(f"Momentum-unit alignment: {rows['date'].nunique()} weekly decisions {rows['date'].min().date()}.."
          f"{rows['date'].max().date()}, {len(rows):,} rows, median names/date {rows.groupby('date').size().median():.0f}; "
          f"fundamentals (market cap) known {rows['mcap'].notna().mean():.0%}, QMJ known {rows['qmj'].notna().mean():.0%}")
    print("target = SPY-excess 20-session return ranked within the date's volatility decile (L2_20's continuous form)\n")
    ctrl = ["ln_mcap", "mom_12_1", "ret_20", "rv20"]
    for f, sgn in (("qmj", 1), ("roe", 1), ("fcf_margin", 1), ("roic", 1), ("gpa", 1), ("value", 1), ("beta", -1)):
        st = block_stats(ic_per_date(rows, f, "y_rank"), "1m")
        rows["_n"] = neutralize(rows, f, [c for c in ctrl if c != f])
        sn = block_stats(ic_per_date(rows, "_n", "y_rank"), "1m")
        tag = " A1" if f == "qmj" else ""
        print(fmt(f"{f} (expected {'+' if sgn > 0 else '-'}){tag}", st))
        print(fmt(f"   {f} after size/momentum/20d/vol", sn))
    t = rows.dropna(subset=["qmj", "y_L2"]).copy()
    t["b"] = t.groupby("date")["qmj"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    hit = t.groupby("b")["y_L2"].mean()
    print(f"\nL2_20 hit rate by QMJ fifth (base 20%): " + "  ".join(f"Q{int(k) + 1} {v:.1%}" for k, v in hit.items()))
    c = rows[(rows["cyclical_sic"] == 1) & (rows["ep"] > 0)]
    print(fmt("A2: IC(E/P) within cyclical industries (expected -)", block_stats(ic_per_date(c, "ep", "y_rank"), "1m")))
    o = rows[(rows["cyclical_sic"] == 0) & (rows["ep"] > 0)]
    print(fmt("    reference: IC(E/P) other industries", block_stats(ic_per_date(o, "ep", "y_rank"), "1m")))
    yr = ic_per_date(rows, "qmj", "y_rank")
    print("\nQMJ IC by year: " + "  ".join(f"{k}:{v:+.3f}" for k, v in yr.groupby(pd.to_datetime(yr.index).year).mean().items()))


if __name__ == "__main__":
    main()
