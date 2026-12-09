"""Experiment 02: does a low P/E mean the opposite for cyclicals, with cyclicals defined by INDUSTRY?

    .venv/bin/python research/fundamentals_2026-12-01/03_cyclical_pe_sic.py > research/fundamentals_2026-12-01/03_results.txt

Why a re-run: experiment 01's pre-registered cyclicality measure (std of quarterly operating margin)
measured seasonality (INTU, utilities, ski resorts), and its universe held only today's survivors.
Here cyclicality is a fixed list of SEC SIC industries (02_build_panel.CYCLICAL_SIC, fixed before any
result), and the universe includes delisted names (panel_monthly_v1).

Pre-registered (written 2026-12-01 before panel_monthly_v1 existed; same tests and decision span as
experiment 01 so results are comparable; 01 already looked at 2017-2025 E/P x cyclicality, so this
pair has no untouched test window):
  Universe   top 1000 by liquidity, raw close >= $3, market cap known, E/P > 0; decisions = month-ends
             2017-01..2025-08. Target: forward excess return vs the date median.
  P1s  12m: IC(E/P) in cyclical industries minus IC(E/P) in all other industries < 0.
  P1d  12m: the same against the defensive-industry list only (secondary).
  S1s  12m: within cyclicals, IC(normalized E/P, 5-year mean earnings) - IC(E/P) > 0.
  S2s  12m: within cyclicals, IC(operating margin vs its 5-year mean) < 0 (peak margins = sell).
  S3s  3m and 6m: P1s at shorter horizons.
  Robustness (reported, not hypotheses): survivors only (rows from securities alive today), the
  pessimistic delisting bound (distressed stops = -100%), and the quintile spread cheapest - dearest.
Statistics: per-date Spearman IC, block bootstrap over dates (calendar-year blocks at 12m, half-years
otherwise), MDE = 2.8 x SE. Nothing is significant unless its 95% CI excludes zero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date, spread_per_date

REPO = Path(__file__).resolve().parents[2]
PANEL = REPO / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-08-31")


def diff_stat(a: pd.Series, b: pd.Series, h: str) -> dict:
    return block_stats((a - b).dropna(), h)


def main() -> None:
    p = pd.read_parquet(PANEL)
    u = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= FIRST) & (p["date"] <= LAST)].copy()
    pos = u[u["ep"] > 0]
    cyc, oth = pos[pos["cyclical_sic"] == 1], pos[pos["cyclical_sic"] == 0]
    dfn = pos[pos["defensive_sic"] == 1]
    print(f"Universe rows {len(u):,} ({u['date'].nunique()} month-ends); E/P > 0: {len(pos):,}; "
          f"SIC known {pos['cyclical_sic'].notna().mean():.0%}")
    print(f"  per date: cyclical {cyc.groupby('date').size().median():.0f}, other {oth.groupby('date').size().median():.0f}, "
          f"defensive {dfn.groupby('date').size().median():.0f} names (median)")
    print(f"  rows from securities that later stopped trading: {(~u['alive'].astype(bool)).mean():.1%}")
    top = cyc.groupby("symbol").size().sort_values(ascending=False).head(25)
    print("  most frequent cyclical names:", ", ".join(f"{k}({v})" for k, v in top.items()))
    top = cyc.groupby(cyc["sic"].astype(str)).size().sort_values(ascending=False).head(10)
    print("  cyclical SIC codes by rows:", ", ".join(f"{k}:{v}" for k, v in top.items()))

    for label, suffix, filt in (("all names, delisted held at last close", "", None),
                                ("pessimistic: distressed stops = -100%", "_d0", None),
                                ("survivors only (alive today) - the biased view", "", "alive")):
        print(f"\n=== {label} ===")
        for h in ("3m", "6m", "12m"):
            t = f"xs_{h}{suffix}"
            sub = (lambda d: d[d["alive"].astype(bool)]) if filt else (lambda d: d)
            ic_c = ic_per_date(sub(cyc), "ep", t)
            ic_o = ic_per_date(sub(oth), "ep", t)
            ic_d = ic_per_date(sub(dfn), "ep", t)
            print(f"-- {h}")
            print(fmt("IC(E/P) cyclical industries", block_stats(ic_c, h)))
            print(fmt("IC(E/P) other industries", block_stats(ic_o, h)))
            print(fmt("IC(E/P) defensive industries", block_stats(ic_d, h)))
            name = "P1s" if h == "12m" else "S3s"
            print(fmt(f"{name}: cyclical - other   (H: < 0)", diff_stat(ic_c, ic_o, h)))
            if h == "12m":
                print(fmt("P1d: cyclical - defensive   (H: < 0)", diff_stat(ic_c, ic_d, h)))
            sp_c = spread_per_date(sub(cyc), "ep", t)
            sp_o = spread_per_date(sub(oth), "ep", t)
            print(fmt("  cheapest-fifth minus dearest-fifth, cyclical", block_stats(sp_c, h)))
            print(fmt("  cheapest-fifth minus dearest-fifth, other", block_stats(sp_o, h)))
            if suffix or filt:
                continue
            if h == "12m":
                ic_n = ic_per_date(cyc, "ep_norm", t)
                print(fmt("IC(normalized E/P) cyclical", block_stats(ic_n, h)))
                print(fmt("S1s: IC(norm E/P) - IC(E/P), cyclical   (H: > 0)", diff_stat(ic_n, ic_c, h)))
                print(fmt("S2s: IC(margin vs 5y mean), cyclical   (H: < 0)",
                          block_stats(ic_per_date(cyc, "opm_vs_mid", t), h)))
                print(fmt("    reference: IC(margin vs 5y mean), other",
                          block_stats(ic_per_date(oth, "opm_vs_mid", t), h)))

    # Which industries drive it: IC(E/P, 12m) by SIC 2-digit group among cyclicals (descriptive).
    print("\n=== descriptive: IC(E/P, 12m) by cyclical SIC 2-digit group (>= 15 names per date) ===")
    for s2, g in cyc.groupby("sic2"):
        ic = ic_per_date(g, "ep", "xs_12m", min_cell=15)
        if ic.notna().sum() >= 24:
            st = block_stats(ic, "12m")
            print(f"  SIC {int(s2):02d}  {st['mean']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}]  dates {st['n']}  "
                  f"names/date {g.groupby('date').size().median():.0f}")


if __name__ == "__main__":
    main()
