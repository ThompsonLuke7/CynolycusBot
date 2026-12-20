"""What does a P/E line up with? Correlations with other fundamentals, what explains a P/E, and what a P/E
forecasts (2026-12-17). Descriptive, written before the run; the longer-horizon IC check at the end is a
companion to 02_pe_tests.py H1.

    .venv/bin/python research/pe_study_2026-12-17/03_pe_correlations.py > research/pe_study_2026-12-17/03_results.txt

Panel: Data/research/fundamentals/panel_monthly_v2.parquet (month-ends, top 1,000 by liquidity among all PIT
stocks, delisted names included). Rows dropped as data errors, as in 02: point-in-time share-scale flag,
E/P > 1, E/P < -3. Decisions 2017-01..2024-12 (DISCOVERY era). Sector = identity sector of the month.

  A  Per-date Spearman correlation of E/P with ~30 other characteristics, whole market and within sector;
     profitable names only for the growth items (P/E defined).
  B  How much of a stock's P/E is explained by its sector, growth, profitability, risk and size: per-date OLS
     R^2 of rank(E/P). B also adds NEXT year's earnings growth, which is look-ahead and only shows what the
     price already anticipates.
  C  What a P/E forecasts: next-year earnings growth by P/E bucket (look-ahead by construction, descriptive;
     same question as fundamentals experiment 09 part D, re-run on panel v2).
  D  Longer horizons: E/P rank IC at 1, 3, 6, 12 months on month-end decisions, forward window ending by
     2024-12-31 (same verdict rules as 02).
Look-ahead columns (suffix _next) are never features; they describe what the market was pricing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "research" / "fundamentals_2026-12-01"))
from fstats import share_scale_flag  # noqa: E402
from pestats import bstats, fmt, ic_by, pooled_within, ref_ic, verdict  # noqa: E402

FD = REPO / "Data" / "research" / "fundamentals"
SECTORS = REPO / "Data" / "research" / "sector_identity" / "sector_identity_pit.parquet"
OUT = HERE / "outputs"
START, END = pd.Timestamp("2017-01-01"), pd.Timestamp("2024-12-31")

FEATURES = [  # (column, plain label, family)
    ("ep_norm", "E/P on 5-year average earnings", "valuation"),
    ("bm", "book / price (B/M)", "valuation"),
    ("sp", "sales / price", "valuation"),
    ("cfp", "operating cash flow / price", "valuation"),
    ("fcfp", "free cash flow / price (FCF yield)", "valuation"),
    ("ebit_ev", "EBIT / enterprise value", "valuation"),
    ("dy", "dividend yield", "valuation"),
    ("shy", "shareholder yield (div + buybacks - issuance)", "valuation"),
    ("roe", "return on equity (ROE)", "profitability"),
    ("roa", "return on assets", "profitability"),
    ("roic", "return on invested capital", "profitability"),
    ("gpa", "gross profit / assets", "profitability"),
    ("gmar", "gross margin", "profitability"),
    ("opm", "operating margin", "profitability"),
    ("fcf_margin", "FCF margin", "profitability"),
    ("accruals", "accruals (earnings not backed by cash)", "earnings quality"),
    ("fscore", "Piotroski F-score", "earnings quality"),
    ("rev_g", "revenue growth, past year", "growth"),
    ("ni_g_past", "earnings growth, past year (E > 0 both years)", "growth"),
    ("g_gp3y", "3-year gross-profit growth / assets", "growth"),
    ("asset_g", "asset growth", "growth"),
    ("lev", "debt / assets", "risk"),
    ("altman_z", "Altman Z (balance-sheet strength)", "risk"),
    ("beta", "beta", "risk"),
    ("vol_1y", "1-year volatility", "risk"),
    ("ln_mcap", "size (log market cap)", "size"),
    ("issuance", "net share issuance", "capital allocation"),
    ("mom_12_1", "12-1 month price momentum", "price"),
    ("ret_1m", "last month's return", "price"),
    ("dd_52w", "distance from 52-week high", "price"),
    ("ni_g_next", "NEXT year's earnings growth (look-ahead)", "look-ahead"),
    ("rev_g_next", "NEXT year's revenue growth (look-ahead)", "look-ahead"),
]


def shifted(p: pd.DataFrame, k: int, cols: list[str]) -> pd.DataFrame:
    """The same security's values k month-ends later (k > 0) or earlier (k < 0)."""
    dates = np.sort(p["date"].unique())
    mi = pd.Series(np.arange(len(dates)), index=dates)
    left = p[["sec_id", "date"]].assign(mi=p["date"].map(mi).values + k)
    right = p[["sec_id", *cols]].assign(mi=p["date"].map(mi).values)
    out = left.merge(right, on=["sec_id", "mi"], how="left")
    return out[cols].set_axis([f"{c}_{'f' if k > 0 else 'b'}{abs(k)}" for c in cols], axis=1).set_axis(p.index)


def per_date_r2(u: pd.DataFrame, y: str, xcols: list[str], dummies: str | None = None) -> pd.Series:
    out = {}
    for d, g in u.dropna(subset=[y, *xcols] + ([dummies] if dummies else [])).groupby("date"):
        if len(g) < 100:
            continue
        cols = [np.ones(len(g))]
        if xcols:
            cols.append(g[xcols].rank(pct=True).to_numpy(float))
        if dummies:
            cols.append(pd.get_dummies(g[dummies], drop_first=True).to_numpy(float))
        X = np.column_stack(cols)
        yy = g[y].rank(pct=True).to_numpy(float)
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        out[d] = 1 - ((yy - X @ b) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    return pd.Series(out)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    p = pd.read_parquet(FD / "panel_monthly_v2.parquet")
    p["scale_flag"] = share_scale_flag(p, pit=True)
    p["opm"] = p["oi_ttm"] / p["rev_ttm"].where(p["rev_ttm"] > 0)
    p["dy"] = p["div_ttm"].fillna(0) / p["mcap"]
    nxt = shifted(p, 12, ["ni_ttm", "rev_ttm", "period_end"])
    prv = shifted(p, -12, ["ni_ttm"])
    p = pd.concat([p, nxt, prv], axis=1)
    fresh = (p["period_end_f12"] - p["period_end"]).dt.days >= 270      # next year's figure really is a new year
    both_pos = (p["ni_ttm"] > 0) & (p["ni_ttm_f12"] > 0)
    p["ni_g_next"] = (p["ni_ttm_f12"] / p["ni_ttm"] - 1).where(both_pos & fresh)          # LOOK-AHEAD
    p["rev_g_next"] = (p["rev_ttm_f12"] / p["rev_ttm"].where(p["rev_ttm"] > 0) - 1).where(fresh)  # LOOK-AHEAD
    p["ni_fell_next"] = (p["ni_ttm_f12"] < p["ni_ttm"]).where(p["ni_ttm_f12"].notna() & fresh)   # LOOK-AHEAD
    p["ni_g_past"] = (p["ni_ttm"] / p["ni_ttm_b12"] - 1).where((p["ni_ttm"] > 0) & (p["ni_ttm_b12"] > 0))
    sec = pd.read_parquet(SECTORS, columns=["sec_id", "snapshot_month", "sector_etf"])
    p["snapshot_month"] = p["date"].dt.to_period("M").dt.to_timestamp()
    p = p.merge(sec, on=["sec_id", "snapshot_month"], how="left")
    bad = p["scale_flag"] | (p["ep"] > 1) | (p["ep"] < -3)
    u = p[p["in_universe"] & ~bad & p["date"].between(START, END)].copy()
    u["ep_pos"] = u["ep"].where(u["ep"] > 0)
    print(f"universe rows {len(u):,}, {u['date'].nunique()} month-ends {u['date'].min().date()}..{u['date'].max().date()}; "
          f"E/P known {u['ep'].notna().mean():.1%}; dropped as data errors {bad[p['in_universe'] & p['date'].between(START, END)].mean():.2%}")
    print("Convention: E/P = 1 / (P/E). A POSITIVE correlation means cheap (low-P/E) stocks have MORE of the item.\n")

    # ---------------------------------------------------------------- A
    print("=" * 110)
    print("A. Per-date Spearman correlation of E/P with other characteristics (mean over month-ends, 95% CI, share of "
          "months with the same sign)")
    print("=" * 110)
    rows = []
    print(f"  {'item':<50} {'all names':>26} {'within sector':>16} {'E/P > 0 only':>14}")
    for col, lab, fam in FEATURES:
        a = bstats(ic_by(u, "ep", col)[0], 6)
        w = bstats(pooled_within(u, "ep", col, "sector_etf", 15), 6)
        pp = bstats(ic_by(u, "ep_pos", col)[0], 6)
        same = max(a["pos"], 1 - a["pos"]) if np.isfinite(a["pos"]) else np.nan
        rows.append({"item": col, "label": lab, "family": fam, "corr_all": a["mean"], "lo": a["lo"], "hi": a["hi"],
                     "same_sign_share": same, "corr_within_sector": w["mean"], "corr_profitable": pp["mean"]})
        print(f"  {lab:<50} {a['mean']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] {same:4.0%}   {w['mean']:+.2f}           "
              f"{pp['mean']:+.2f}")
    pd.DataFrame(rows).to_csv(OUT / "correlations.csv", index=False)

    # ---------------------------------------------------------------- B
    print("\n" + "=" * 110)
    print("B. How much of the cross-section of P/E (rank of E/P) do other things explain? Median per-date R^2")
    print("=" * 110)
    growth = ["rev_g", "g_gp3y"]
    prof = ["roe", "gpa", "opm", "fcf_margin"]
    risk = ["beta", "vol_1y", "lev"]
    size = ["ln_mcap"]
    base = u.dropna(subset=["ep", "sector_etf", *growth, *prof, *risk, *size])
    print(f"  rows with every input: {len(base):,} ({len(base) / u['ep'].notna().sum():.0%} of rows with E/P)")
    specs = [("sector only (11 sectors)", [], "sector_etf"), ("growth only", growth, None),
             ("profitability only", prof, None), ("risk only (beta, vol, leverage)", risk, None),
             ("size only", size, None), ("growth + profitability + risk + size", growth + prof + risk + size, None),
             ("all of the above + sector", growth + prof + risk + size, "sector_etf")]
    for lab, xs, dm in specs:
        r2 = per_date_r2(base, "ep", xs, dm)
        print(f"  {lab:<55} R^2 median {r2.median():.2f}  (IQR {r2.quantile(.25):.2f}-{r2.quantile(.75):.2f})")
    bpos = base[base["ep"] > 0].dropna(subset=["ni_g_next"])
    for lab, xs, dm in (("profitable only: everything + sector", growth + prof + risk + size, "sector_etf"),
                        ("profitable only: everything + sector + NEXT year's growth (look-ahead)",
                         growth + prof + risk + size + ["ni_g_next"], "sector_etf")):
        r2 = per_date_r2(bpos, "ep", xs, dm)
        print(f"  {lab:<55} R^2 median {r2.median():.2f}")

    # ---------------------------------------------------------------- C
    print("\n" + "=" * 110)
    print("C. What a P/E forecasts: next year's earnings by trailing P/E bucket (LOOK-AHEAD, descriptive)")
    print("=" * 110)
    edges = [0, 10, 15, 20, 30, 50, 100, np.inf]
    labels = ["0-10", "10-15", "15-20", "20-30", "30-50", "50-100", ">=100"]
    pe = 1 / u["ep"]
    u["pe_bucket"] = pd.cut(pe.where(u["ep"] > 0), edges, labels=labels, right=False).astype(object)
    crows = []
    for b in labels:
        g = u[u["pe_bucket"] == b]
        gn = g.dropna(subset=["ni_fell_next"])
        crows.append({"bucket": b, "rows": len(g), "median_next_ni_growth": g["ni_g_next"].median(),
                      "share_earnings_fell": gn["ni_fell_next"].mean(), "median_past_ni_growth": g["ni_g_past"].median(),
                      "median_rev_growth_next": g["rev_g_next"].median()})
        print(f"  P/E {b:<7} rows {len(g):6,}  past-year earnings growth {g['ni_g_past'].median():+6.0%}  "
              f"next-year earnings growth {g['ni_g_next'].median():+6.0%}  earnings fell next year {gn['ni_fell_next'].mean():4.0%}  "
              f"next-year revenue growth {g['rev_g_next'].median():+5.0%}")
    pd.DataFrame(crows).to_csv(OUT / "pe_forecasts_growth.csv", index=False)
    st = bstats(ic_by(u, "ep_pos", "ni_g_next")[0], 6)
    print("  " + fmt("IC(E/P, next-year earnings growth), profitable names", st))
    st = bstats(ic_by(u, "ep_pos", "ni_g_past")[0], 6)
    print("  " + fmt("IC(E/P, past-year earnings growth), profitable names", st))

    # ---------------------------------------------------------------- D
    print("\n" + "=" * 110)
    print("D. Longer horizons on month-end decisions: E/P rank IC with forward excess return (window ending by 2024-12-31)")
    print("=" * 110)
    me = np.sort(p["date"].unique())
    drows = []
    for hname, months, hs in (("1m", 1, 21), ("3m", 3, 63), ("6m", 6, 126), ("12m", 12, 252)):
        last_ok = me[np.searchsorted(me, END.to_datetime64(), side="right") - 1 - months]
        d = u[u["date"] <= last_ok]
        for sig, lab in (("ep", "E/P, all names"), ("ep_pos", "E/P > 0 only")):
            s = ic_by(d, sig, f"xs_{hname}")[0]
            st = bstats(s, 12 if months == 12 else 6)
            v = verdict(st, hs)
            drows.append({"h": hname, "signal": lab, **st, "verdict": v})
            print("  " + fmt(f"{hname:>3} {lab}", st) + f"  -> {v}")
        w = pooled_within(d, "ep", f"xs_{hname}", "sector_etf", 15)
        st = bstats(w, 12 if months == 12 else 6)
        print("  " + fmt(f"{hname:>3} E/P within sector", st) + f"  -> {verdict(st, hs)}")
        drows.append({"h": hname, "signal": "E/P within sector", **st, "verdict": verdict(st, hs)})
    pd.DataFrame(drows).to_csv(OUT / "monthly_long_horizons.csv", index=False)
    print(f"\n  (realistic edges used for the verdicts: 1m {ref_ic(21):.3f}, 3m {ref_ic(63):.3f}, 6m {ref_ic(126):.3f}, "
          f"12m {ref_ic(252):.3f})")


if __name__ == "__main__":
    main()
