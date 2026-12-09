"""POST-HOC robustness of the results that cleared their tests in experiments 02-03 (validation only).

    .venv/bin/python research/fundamentals_2026-12-01/06_robustness_posthoc.py > research/fundamentals_2026-12-01/06_results.txt

Written after reading 03_results.txt and 04_results.txt, so nothing here is a new test: it asks whether
the passing results come from one year, one size bucket, or one industry.
  * quality (qmj, roe, fcf_margin, roic, gpa): 1m IC by calendar year; by size (largest 300 by market
    cap that month vs the rest); within-industry (feature ranked within SIC 2-digit, >= 5 names).
  * cyclical E/P (experiment 02): 3m IC of E/P inside cyclical industries by year, and with
    semiconductors/electronics (SIC 36) removed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from fstats import block_stats, fmt, ic_per_date

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"


def _screen():
    spec = importlib.util.spec_from_file_location("screen", HERE / "04_quality_value_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def by_year(ic: pd.Series) -> str:
    y = ic.groupby(pd.to_datetime(ic.index).year).mean()
    return "  ".join(f"{k}:{v:+.3f}" for k, v in y.items())


def main() -> None:
    p = pd.read_parquet(PANEL)
    u = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2017-01-01") & (p["date"] <= "2024-12-31")].copy()
    u = _screen().add_composites(u)
    big = u.groupby("date")["mcap"].rank(ascending=False) <= 300
    print("=== Quality: 1m IC by year, by size, within industry (validation 2017-2024) ===")
    for f in ("qmj", "roe", "fcf_margin", "roic", "gpa"):
        ic = ic_per_date(u, f, "xs_1m")
        print(f"{f}: by year  {by_year(ic)}")
        print(fmt(f"  {f} largest 300", block_stats(ic_per_date(u[big], f, "xs_1m"), "1m")))
        print(fmt(f"  {f} the rest", block_stats(ic_per_date(u[~big], f, "xs_1m"), "1m")))
        g = u.groupby(["date", "sic2"])[f]
        u["_ind"] = g.rank(pct=True).where(g.transform("count") >= 5)
        print(fmt(f"  {f} ranked within SIC 2-digit", block_stats(ic_per_date(u, "_ind", "xs_1m"), "1m")))

    print("\n=== Cyclical E/P (experiment 02 universe, E/P > 0, decisions 2017-01..2025-08) ===")
    c = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2017-01-01") & (p["date"] <= "2025-08-31")
          & (p["ep"] > 0) & (p["cyclical_sic"] == 1)]
    ic = ic_per_date(c, "ep", "xs_3m")
    print(f"IC(E/P, 3m) cyclical by year  {by_year(ic)}")
    print(fmt("IC(E/P, 3m) cyclical without SIC 36", block_stats(ic_per_date(c[c["sic2"] != 36], "ep", "xs_3m"), "3m")))
    print(fmt("IC(E/P, 3m) SIC 36 only (min 15 names)", block_stats(ic_per_date(c[c["sic2"] == 36], "ep", "xs_3m", min_cell=15), "3m")))
    print(fmt("IC(E/P, 12m) cyclical without SIC 36", block_stats(ic_per_date(c[c["sic2"] != 36], "ep", "xs_12m"), "12m")))


if __name__ == "__main__":
    main()
