"""Experiment 08: our own price target. Does a fundamentals-implied fair value predict returns?

    .venv/bin/python research/fundamentals_2026-12-01/10_fair_value.py > research/fundamentals_2026-12-01/10_results.txt

Method (Damodaran's relative valuation, README sources): each month-end, among the top-1000 names with fundamentals, fit
  log(EV / Sales) = industry effect + b1 * operating margin + b2 * revenue growth + b3 * gross margin + b4 * beta
on THAT month's cross-section only (prices and filings visible at the decision; inputs winsorized at 1/99% per date;
industry = SIC 2-digit with >= 10 names, else one pooled "other"). For cyclical industries the operating margin is the
NORMALIZED (5-year average) margin, not the current one: experiment 02 found that a low P/E at peak margins misleads
in cyclicals, so the fair multiple should be set by through-cycle profitability. That is the cyclical lens applied as
a valuation ratio rather than a rank filter.
  fair EV = exp(fitted log EV/S) x TTM sales;  fair equity = fair EV - debt + cash;  target price = price x fair
  equity / market cap;  gap = log(fair equity / market cap)  (> 0 = cheap for its fundamentals).

Pre-registered (written 2026-12-03 before the first run). Validation decisions 2017-01..2024-12 (panel_monthly_v1).
  T1  IC(gap, next-month excess) > 0 with t >= 3 (the screen's hurdle); 3m and 12m secondary.
  T2  the gap beats plain cheapness: IC(gap) - IC(sales yield S/P) > 0 (half-year block bootstrap of the per-date
      difference; 12m uses calendar-year blocks).
  T3  within cyclical industries, IC(gap, 3m) > 0, while experiment 02 found IC(E/P, 3m) = -0.055 there.
  Adoption: the target is published as a module output only if T1 passes. Otherwise it is reported as a description.
  Fit quality (cross-sectional R^2 per date) and the coefficients' signs are reported as sanity checks
  (expected: margin +, growth +, gross margin +, beta -).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date

HERE = Path(__file__).resolve().parent
FD = HERE.parents[1] / "Data" / "research" / "fundamentals"
X_COLS = ["opm_used", "rev_g", "gmar", "beta"]


def _winsor(s: pd.Series) -> pd.Series:
    lo, hi = s.quantile([0.01, 0.99])
    return s.clip(lo, hi)


def fair_value(u: pd.DataFrame) -> pd.DataFrame:
    """Adds opm_used, fitted log EV/S, fair equity, gap, target_px, r2 per date (cross-section of each date only)."""
    u = u.copy()
    u["opm_ttm"] = u["oi_ttm"] / u["rev_ttm"].where(u["rev_ttm"] > 0)
    u["opm_norm"] = u["opm_ttm"] - u["opm_vs_mid"]          # through-cycle (5-year mean) margin
    cyc = u["cyclical_sic"] == 1
    u["opm_used"] = np.where(cyc & u["opm_norm"].notna(), u["opm_norm"], u["opm_ttm"])
    u["y"] = np.log(u["ev"].where(u["ev"] > 0) / u["rev_ttm"].where(u["rev_ttm"] > 0))
    out = []
    coefs = []
    for d, g in u.groupby("date"):
        g = g.dropna(subset=["y", *X_COLS]).copy()
        if len(g) < 100:
            continue
        for c in X_COLS + ["y"]:
            g[c] = _winsor(g[c])
        ind = g["sic2"].where(g.groupby("sic2")["sic2"].transform("size") >= 10, -1).fillna(-1).astype(int)
        D = pd.get_dummies(ind, prefix="ind", dtype=float)
        X = np.column_stack([D.to_numpy(), g[X_COLS].to_numpy(float)])
        beta, *_ = np.linalg.lstsq(X, g["y"].to_numpy(), rcond=None)
        fit = X @ beta
        ss = ((g["y"] - g["y"].mean()) ** 2).sum()
        g["fit"] = fit
        g["r2"] = 1 - ((g["y"] - fit) ** 2).sum() / ss if ss > 0 else np.nan
        coefs.append(dict(zip(X_COLS, beta[-len(X_COLS):]), date=d))
        out.append(g[["date", "sec_id", "fit", "r2"]])
    f = pd.concat(out, ignore_index=True)
    u = u.merge(f, on=["date", "sec_id"], how="left")
    fair_ev = np.exp(u["fit"]) * u["rev_ttm"]
    u["fair_eq"] = fair_ev - u["debt"].fillna(0) + u["cash"].fillna(0)
    u["gap"] = np.log(u["fair_eq"].where(u["fair_eq"] > 0) / u["mcap"])
    u["target_px"] = u["raw_d"] * u["fair_eq"] / u["mcap"]
    return u, pd.DataFrame(coefs).set_index("date")


def main() -> None:
    p = pd.read_parquet(FD / "panel_monthly_v1.parquet")
    u = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2017-01-01") & (p["date"] <= "2024-12-31")]
    u, coefs = fair_value(u)
    v = u.dropna(subset=["gap"])
    print(f"Validation 2017-01..2024-12: {v['date'].nunique()} month-ends, {len(v):,} rows with a fair value "
          f"({len(v) / len(u):.0%} of universe rows with a market cap); median names/date {v.groupby('date').size().median():.0f}")
    print(f"cross-sectional R^2 per date: median {v.groupby('date')['r2'].first().median():.2f}")
    print("coefficient signs (share of dates positive): " + ", ".join(
        f"{c} {(coefs[c] > 0).mean():.0%} (median {coefs[c].median():+.2f})" for c in X_COLS))
    print(f"gap distribution: median {v['gap'].median():+.2f}, IQR [{v['gap'].quantile(.25):+.2f}, {v['gap'].quantile(.75):+.2f}]; "
          f"share of names with target above price {(v['gap'] > 0).mean():.0%}")

    print("\n=== T1: IC(gap, forward excess) ===")
    for h in ("1m", "3m", "12m"):
        print(fmt(f"gap {h}" + (" (T1)" if h == "1m" else ""), block_stats(ic_per_date(v, "gap", f"xs_{h}"), h)))
    print("\n=== T2: gap minus plain sales yield ===")
    for h in ("1m", "3m", "12m"):
        a, b = ic_per_date(v, "gap", f"xs_{h}"), ic_per_date(v, "sp", f"xs_{h}")
        print(fmt(f"IC(S/P) {h}", block_stats(b, h)))
        print(fmt(f"IC(gap) - IC(S/P) {h}" + (" (T2)" if h == "1m" else ""), block_stats((a - b).dropna(), h)))
    print("\n=== T3: within cyclical industries (gap uses normalized margins) ===")
    c = v[v["cyclical_sic"] == 1]
    for h in ("1m", "3m", "12m"):
        print(fmt(f"IC(gap) cyclical {h}" + (" (T3)" if h == "3m" else ""), block_stats(ic_per_date(c, "gap", f"xs_{h}"), h)))
    o = v[v["cyclical_sic"] == 0]
    print(fmt("    reference: IC(gap) other industries 3m", block_stats(ic_per_date(o, "gap", "xs_3m"), "3m")))
    # quintile spread, 12m, descriptive
    t = v.dropna(subset=["xs_12m"]).copy()
    t["b"] = t.groupby("date")["gap"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    sp = t.groupby(["date", "b"])["xs_12m"].mean().unstack()
    print(fmt("cheapest-fifth minus dearest-fifth by gap, 12m excess", block_stats(sp[4] - sp[0], "12m")))
    yr = ic_per_date(v, "gap", "xs_1m")
    print("IC(gap, 1m) by year: " + "  ".join(f"{k}:{x:+.3f}" for k, x in yr.groupby(pd.to_datetime(yr.index).year).mean().items()))
    # illustration: MU across the cycle
    mu = v[v["symbol"] == "MU"][["date", "raw_d", "target_px", "gap", "opm_ttm", "opm_used", "xs_12m"]]
    print("\nIllustration (MU, cyclical: normalized margin used):")
    print(mu.iloc[::6].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
