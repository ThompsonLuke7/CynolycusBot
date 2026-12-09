"""Experiment 12: can machine learning get more out of the fundamentals than the simple tests did?

    .venv/bin/python research/fundamentals_2026-12-01/15_ml_fundamentals.py > research/fundamentals_2026-12-01/15_results.txt

User (2026-12-04): "how can you be confident with basic runs and no ML?" and "people rank fundamentals within peers."
Experiments 01-08 tested ratios one or two at a time. A tree model can combine all of them, find thresholds and
interactions (cyclical x margin, quality x value, industry-specific lenses), and use within-industry ranks. If the
simple tests missed something non-linear, this is where it shows.

Pre-registered (written 2026-12-04 before the first run).
Panel   panel_monthly_v1, top 1,000 by liquidity, market cap known, rows on mis-scaled share counts removed
        (fstats.share_scale_flag, both variants). Decisions 2017-01..2024-12 (validation). LATE: 1m decisions
        2025-01..2025-07 (already looked at once, by experiment 07's quality test; reported, not decisive).
Targets per-date percentile rank of xs_1m (primary) and xs_12m (secondary): excess return vs the date median,
        delisted names held at last close.
Features every input is a per-date percentile rank.
        F  fundamentals: ~35 ratios (valuation, profitability, growth, earnings quality, capital allocation, leverage,
           distress, own-history valuation, margin vs 5-year mean) + the WITHIN-INDUSTRY percentile (SIC 2-digit,
           >= 5 names) of each, + cyclical/defensive flags and SIC 2-digit as a categorical.
        P  price: 12-1 momentum, 1/3/12-month return, 1-year volatility, beta, distance from 52-week high, size,
           63-session dollar volume.
Model   LightGBM regression, fixed settings (no tuning: 400 trees, learning rate 0.03, 15 leaves, >= 300 rows per leaf,
        80% row / 70% feature subsampling, L2 1.0, seed 7).
Walk-forward  test years 2019..2024, expanding training window from 2017-01. Embargo: training decisions must have
        their target window closed before the first test decision (1m: decisions <= test start - 1 month;
        12m: <= test start - 12 months).
Arms    F, P, F+P, F_perm (F features, training labels shuffled within date: the noise-trained control),
        QMJ (the validated linear composite from experiment 03, no training), MOM (12-1 momentum alone).
Metrics out-of-sample per-date rank IC (block bootstrap: half-year blocks at 1m, calendar years at 12m), top-minus-
        bottom fifth excess return, IC by year, top gain features.
Criteria (1m primary)
        M1  IC(F) > 0 with t >= 3                         -> ML finds predictive information in fundamentals
        M2  IC(F) - IC(QMJ) > 0, CI excludes 0            -> ML extracts more than the simple composite
        M3  IC(F+P) - IC(P) > 0, CI excludes 0            -> fundamentals add to price information
        Sanity: F_perm IC within its CI of 0.
Post-hoc (added after the first run, labeled in the output): F without the SIC 2-digit categorical, because industry
        identity took ~20% of the gain; it asks whether the model was mostly betting on industries.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date, share_scale_flag, spread_per_date

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"
spec = importlib.util.spec_from_file_location("screen04", HERE / "04_quality_value_screen.py")
screen04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen04)

FUND = ["ep", "ep_norm", "bm", "sp", "cfp", "fcfp", "ebit_ev", "shy", "gpa", "roa", "roe", "cfoa", "gmar", "accruals",
        "fcf_margin", "roic", "g_gp3y", "rev_g", "sue_ni", "lev", "evol", "wc_ta", "re_ta", "ebit_ta", "sales_ta",
        "issuance", "asset_g", "fscore", "altman_z", "opm_vs_mid", "ebit_ev_vs_own", "sp_vs_own", "fcfp_vs_own",
        "ep_vs_own", "gap_12m"]
PRICE = ["mom_12_1", "ret_1m", "ret_3m", "ret_12m", "vol_1y", "beta", "dd_52w", "ln_mcap", "dv63"]
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=7, n_jobs=6, verbose=-1)
TEST_YEARS = range(2019, 2025)


def prepare() -> tuple[pd.DataFrame, list[str], list[str]]:
    p = pd.read_parquet(PANEL)
    bad = share_scale_flag(p) | share_scale_flag(p, pit=False)
    u = p[p["in_universe"] & p["mcap"].notna() & ~bad & (p["date"] >= "2017-01-01") & (p["date"] <= "2025-07-31")].copy()
    u = screen04.add_composites(u)
    fcols, pcols = [], []
    for c in FUND:
        u[f"r_{c}"] = u.groupby("date")[c].rank(pct=True)
        g = u.groupby(["date", "sic2"])[c]
        u[f"i_{c}"] = g.rank(pct=True).where(g.transform("count") >= 5)
        fcols += [f"r_{c}", f"i_{c}"]
    u["sic2_cat"] = u["sic2"].fillna(-1).astype(int).astype("category")
    fcols += ["cyclical_sic", "defensive_sic", "sic2_cat"]
    for c in PRICE:
        u[f"r_{c}"] = u.groupby("date")[c].rank(pct=True)
        pcols.append(f"r_{c}")
    for h in ("1m", "12m"):
        u[f"y_{h}"] = u.groupby("date")[f"xs_{h}"].rank(pct=True)
    return u, fcols, pcols


IMPORTANCE: dict[str, pd.Series] = {}


def walk_forward(u: pd.DataFrame, cols: list[str], h: str, perm: bool = False, late: bool = False,
                 tag: str = "") -> pd.Series:
    preds = []
    years = [2025] if late else TEST_YEARS
    rng = np.random.default_rng(7)
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        end = pd.Timestamp("2025-07-31") if late else pd.Timestamp(f"{y}-12-31")
        cut = start - pd.DateOffset(months=1 if h == "1m" else 12)
        tr = u[(u["date"] < cut) & u[f"y_{h}"].notna()]
        te = u[(u["date"] >= start) & (u["date"] <= end)]
        if late and h == "12m":
            return pd.Series(dtype=float)
        ytr = tr[f"y_{h}"].to_numpy().copy()
        if perm:
            for idx in tr.groupby("date").indices.values():
                ytr[idx] = rng.permutation(ytr[idx])
        m = lgb.LGBMRegressor(**PARAMS)
        m.fit(tr[cols], ytr)
        preds.append(pd.Series(m.predict(te[cols]), index=te.index))
        if tag and not late and y == max(TEST_YEARS) and h == "1m":
            imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
            IMPORTANCE[tag] = imp / imp.sum()
    return pd.concat(preds)


def summarize(u: pd.DataFrame, name: str, pred: pd.Series, h: str, late: bool = False) -> pd.Series:
    d = u.loc[pred.index].assign(pred=pred)
    ic = ic_per_date(d, "pred", f"xs_{h}")
    if late:
        sp = spread_per_date(d, "pred", f"xs_{h}")
        print(f"  {name:<30} mean IC {ic.mean():+.3f} ({(ic > 0).sum()}/{len(ic)} months positive), "
              f"top-bottom fifth {sp.mean():+.2%}/month  (7 months: too few for a CI)")
        return ic
    sp = spread_per_date(d, "pred", f"xs_{h}")
    st, ss = block_stats(ic, h), block_stats(sp, h)
    print(f"  {fmt(name, st, 30)}   top-bottom fifth {ss['mean']:+.2%} [{ss['lo']:+.2%}, {ss['hi']:+.2%}]"
          f"   IC by year: " + " ".join(f"{yy}:{v:+.3f}" for yy, v in ic.groupby(pd.to_datetime(ic.index).year).mean().items()))
    return ic


def main() -> None:
    u, fcols, pcols = prepare()
    val = u[u["date"] <= "2024-12-31"]
    print(f"rows {len(val):,} validation ({val['date'].nunique()} month-ends), {len(fcols)} fundamentals features "
          f"(incl. {sum(c.startswith('i_') for c in fcols)} within-industry ranks), {len(pcols)} price features")
    print(f"test years {TEST_YEARS.start}-{TEST_YEARS.stop - 1}; LightGBM {lgb.__version__}, CPU")
    for h in ("1m", "12m"):
        print(f"\n== {h} horizon: out-of-sample rank IC with forward excess return ==")
        ics = {}
        tested = val[val["date"].dt.year.isin(list(TEST_YEARS))]
        noind = [c for c in fcols if c != "sic2_cat"]
        for name, cols, perm in (("F  fundamentals (ML)", fcols, False), ("P  price (ML)", pcols, False),
                                 ("F+P (ML)", fcols + pcols, False), ("F_perm noise-trained control", fcols, True),
                                 ("F_noind (POST-HOC, no SIC cat)", noind, False)):
            ics[name] = summarize(u, name, walk_forward(val, cols, h, perm, tag=name), h)
        ics["QMJ"] = summarize(u, "QMJ composite (no ML)", tested["qmj"].dropna(), h)
        ics["MOM"] = summarize(u, "MOM 12-1 (no ML)", tested["mom_12_1"].dropna(), h)
        f, q, fp, pp = ics["F  fundamentals (ML)"], ics["QMJ"], ics["F+P (ML)"], ics["P  price (ML)"]
        print(fmt(f"  M2 IC(F) - IC(QMJ)", block_stats((f - q).dropna(), h), 32))
        print(fmt(f"  M3 IC(F+P) - IC(P)", block_stats((fp - pp).dropna(), h), 32))
        if h == "1m":
            imp = IMPORTANCE["F  fundamentals (ML)"]
            print("  top gain features, F model trained through 2023 (r_ = rank in market, i_ = rank within industry):")
            print("   " + ", ".join(f"{k} {v:.1%}" for k, v in imp.head(15).items()))
            print(f"   share of gain from within-industry ranks: {imp[[c for c in imp.index if c.startswith('i_')]].sum():.0%}")
    print("\n== LATE: 1m decisions 2025-01..2025-07 (looked at once before, by experiment 07) ==")
    for name, cols in (("F  fundamentals (ML)", fcols), ("F+P (ML)", fcols + pcols), ("P  price (ML)", pcols)):
        summarize(u, name, walk_forward(u, cols, "1m", late=True), "1m", late=True)


if __name__ == "__main__":
    main()
