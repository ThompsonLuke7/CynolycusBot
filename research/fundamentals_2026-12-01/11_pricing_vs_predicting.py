"""Experiment 09: do the numbers matter? Fundamentals that are already KNOWN vs fundamentals that are still AHEAD.

    .venv/bin/python research/fundamentals_2026-12-01/11_pricing_vs_predicting.py > research/fundamentals_2026-12-01/11_results.txt

User question (2026-12-03): if fundamentals have no predictive power, can a P/E 1 stock do as well as a P/E 999 stock,
and does 50%-a-year EPS growth not matter? Why does Wall Street care about the numbers?

This is a DESCRIPTIVE study, not a signal test. Parts B and C deliberately use FUTURE fundamentals (what the company
reports over the next 12 months) to show what the numbers are worth when you know them before the market does. Those
columns are look-ahead by construction and must never become features.

  A  Price level: per-date cross-sectional R^2 of log(market cap) on the company's reported numbers.
  B  Known vs ahead: rank IC of next-12-month excess return with (i) the earnings/revenue change that is already
     reported at the decision, and (ii) the change the company reports over the next 12 months (look-ahead).
  C  The 50%-grower question: names whose net income grew >= 50% over the past year, split by what happened next.
  D  The P/E question: next-12-month excess return AND next-12-month earnings change by trailing P/E bucket.

Panel: panel_monthly_v1 (top 1,000 by liquidity among all PIT stocks, delisted names held at last close; `_d0` =
distressed stops at -100%), minus rows whose market cap rests on a mis-scaled share count (fstats.share_scale_flag,
either variant; ~1% of rows, found by this script's first run). Decisions 2017-01..2024-12 (the validation window; last 12m window ends 2025-12, before
the 2026-04-30 data stop). Growth uses NET INCOME, not EPS, because the SEC share count is not split-adjusted.
"Next year's" numbers = the trailing-12-month figure as known 12 month-ends later, required to cover a period ending
>= 270 days after today's.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date, share_scale_flag, spread_per_date

HERE = Path(__file__).resolve().parent
FD = HERE.parents[1] / "Data" / "research" / "fundamentals"
START, END = "2017-01-01", "2024-12-31"


def shifted(p: pd.DataFrame, k: int, cols: list[str]) -> pd.DataFrame:
    """The same security's values k month-ends later (k > 0) or earlier (k < 0), aligned to each row."""
    dates = np.sort(p["date"].unique())
    mi = pd.Series(np.arange(len(dates)), index=dates)
    left = p[["sec_id", "date"]].assign(mi=p["date"].map(mi).values + k)
    right = p[["sec_id", *cols]].assign(mi=p["date"].map(mi).values)
    out = left.merge(right, on=["sec_id", "mi"], how="left")
    return out[cols].set_axis([f"{c}_{'f' if k > 0 else 'b'}{abs(k)}" for c in cols], axis=1).set_axis(p.index)


def per_date_r2(u: pd.DataFrame, xcols: list[str]) -> pd.Series:
    out = {}
    for d, g in u.dropna(subset=["ln_mcap", *xcols]).groupby("date"):
        if len(g) < 100:
            continue
        X = np.column_stack([np.ones(len(g)), g[xcols].to_numpy(float)])
        y = g["ln_mcap"].to_numpy(float)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[d] = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return pd.Series(out)


def bucket_table(u: pd.DataFrame, bucket: pd.Series, order: list[str]) -> pd.DataFrame:
    rows = []
    for b in order:
        g = u[bucket == b]
        if g.empty:
            continue
        st = block_stats(g.groupby("date")["xs_12m"].mean(), "12m")
        nf = g.dropna(subset=["ni_ttm_f12"])
        pos = nf[nf["ni_ttm"] > 0]
        rows.append({
            "bucket": b, "names/month": len(g) / u["date"].nunique(),
            "xs12 mean": st["mean"], "CI lo": st["lo"], "CI hi": st["hi"],
            "xs12 median": g["xs_12m"].median(), "xs12 d0 mean": g["xs_12m_d0"].mean(),
            "past NI growth (med)": (g["ni_ttm"] / g["ni_ttm_b12"].where(g["ni_ttm_b12"] > 0) - 1).median(),
            "next NI growth (med)": (pos["ni_ttm_f12"] / pos["ni_ttm"] - 1).median() if len(pos) else np.nan,
            "NI falls next yr": (nf["ni_ttm_f12"] < nf["ni_ttm"]).mean(),
            "distressed stop 12m": (g["delist_12m"] & g["distressed_stop"]).mean(),
        })
    return pd.DataFrame(rows).set_index("bucket")


def main() -> None:
    p = pd.read_parquet(FD / "panel_monthly_v1.parquet")
    p = p.join(shifted(p, 12, ["ni_ttm", "rev_ttm", "period_end"])).join(shifted(p, -12, ["ni_ttm", "rev_ttm"]))
    fresh = (p["period_end_f12"] - p["period_end"]).dt.days >= 270
    p.loc[~fresh, ["ni_ttm_f12", "rev_ttm_f12"]] = np.nan
    bad = share_scale_flag(p) | share_scale_flag(p, pit=False)
    u0 = p["in_universe"] & p["mcap"].notna() & (p["date"] >= START) & (p["date"] <= END)
    print(f"dropped {int((u0 & bad).sum())} rows ({(u0 & bad).sum() / u0.sum():.2%}) whose market cap rests on a mis-scaled "
          "share count (12_share_scale_check.py)")
    u = p[u0 & ~bad].copy()
    print(f"universe rows with fundamentals {len(u):,}, {u['date'].nunique()} month-ends "
          f"{u['date'].min().date()}..{u['date'].max().date()}, {u['sec_id'].nunique():,} securities")
    print(f"  next-year numbers available: {u['ni_ttm_f12'].notna().mean():.1%} of rows "
          f"(missing = stopped trading, stopped filing, or no new fiscal year yet)")

    # sanity: the largest and the extreme-P/E rows
    v = u[u["date"] == "2024-12-31"].nlargest(5, "mcap")
    print("\nsanity: largest market caps at 2024-12-31 ($B):",
          ", ".join(f"{s} {m / 1e9:,.0f}" for s, m in zip(v["symbol"], v["mcap"])))
    big = u[u["mcap"] > 4e12]
    print(f"  rows with market cap > $4T (implausible before 2025): {len(big)} "
          + (", ".join(sorted(set(big['symbol'].astype(str)))) if len(big) else ""))

    # ---------------- A: price level
    print("\n== A. How much of the difference in company VALUE do the reported numbers explain? ==")
    u["ln_rev"] = np.log(u["rev_ttm"].where(u["rev_ttm"] > 0))
    u["ln_eq"] = np.log(u["eq"].where(u["eq"] > 0))
    u["ln_ni_pos"] = np.log(u["ni_ttm"].where(u["ni_ttm"] > 0)).fillna(0)
    u["loss"] = (u["ni_ttm"] <= 0).astype(float)
    u["ln_cfo_pos"] = np.log(u["cfo_ttm"].where(u["cfo_ttm"] > 0)).fillna(0)
    u["cfo_neg"] = (u["cfo_ttm"] <= 0).astype(float)
    for name, xc in [("revenue only", ["ln_rev"]),
                     ("revenue + book equity + earnings + cash flow", ["ln_rev", "ln_eq", "ln_ni_pos", "loss",
                                                                       "ln_cfo_pos", "cfo_neg"]),
                     ("... + revenue growth + margin", ["ln_rev", "ln_eq", "ln_ni_pos", "loss", "ln_cfo_pos",
                                                       "cfo_neg", "rev_g", "gmar"])]:
        cols = xc
        w = u.copy()
        for c in ("rev_g", "gmar"):
            if c in cols:
                w[c] = w.groupby("date")[c].transform(lambda s: s.clip(*s.quantile([0.01, 0.99])))
        r2 = per_date_r2(w, cols)
        print(f"  log(market cap) ~ {name:<45} median R^2 {r2.median():.2f} "
              f"(range {r2.min():.2f}-{r2.max():.2f}, {len(r2)} dates)")

    # ---------------- B: known vs ahead
    print("\n== B. Next-12-month excess return vs the numbers: already reported vs reported over the window ==")
    m = u["mcap"]
    u["dni_past"] = (u["ni_ttm"] - u["ni_ttm_b12"]) / m
    u["dni_next"] = (u["ni_ttm_f12"] - u["ni_ttm"]) / m                     # LOOK-AHEAD (illustration only)
    u["revg_past"] = u["rev_ttm"] / u["rev_ttm_b12"].where(u["rev_ttm_b12"] > 0) - 1
    u["revg_next"] = u["rev_ttm_f12"] / u["rev_ttm"].where(u["rev_ttm"] > 0) - 1   # LOOK-AHEAD
    for lab, c in [("KNOWN: earnings change over the past year / mcap", "dni_past"),
                   ("KNOWN: revenue growth over the past year", "revg_past"),
                   ("AHEAD: earnings change over the next year / mcap", "dni_next"),
                   ("AHEAD: revenue growth over the next year", "revg_next")]:
        ic = block_stats(ic_per_date(u, c, "xs_12m"), "12m")
        sp = block_stats(spread_per_date(u, c, "xs_12m"), "12m")
        print(f"  {fmt(lab, ic, 52)}   top-bottom fifth {sp['mean']:+.1%} [{sp['lo']:+.1%}, {sp['hi']:+.1%}]")

    # ---------------- C: the 50%-grower question
    print("\n== C. Names whose net income grew >= 50% over the past year (positive base), by what came next ==")
    base = u[(u["ni_ttm_b12"] > 0) & (u["ni_ttm"] > 0)].copy()
    base["g_past"] = base["ni_ttm"] / base["ni_ttm_b12"] - 1
    base["g_next"] = base["ni_ttm_f12"] / base["ni_ttm"] - 1                  # LOOK-AHEAD
    nd = u["date"].nunique()

    def line(lab: str, g: pd.DataFrame) -> None:
        st = block_stats(g.groupby("date")["xs_12m"].mean(), "12m")
        print(f"  {lab:<58} {len(g) / nd:6.1f}/month  mean {st['mean']:+.1%} [{st['lo']:+.1%}, {st['hi']:+.1%}]"
              f"  median {g['xs_12m'].median():+.1%}  hit {(g['xs_12m'] > 0).mean():.0%}")

    line("all positive-earnings names (reference)", base)
    hi = base[base["g_past"] >= 0.5]
    line("KNOWN: grew >= 50% last year", hi)
    line("KNOWN: grew 0-50% last year", base[base["g_past"].between(0, 0.5, inclusive="left")])
    line("KNOWN: earnings fell last year", base[base["g_past"] < 0])
    hk = hi.dropna(subset=["g_next"])
    print("  ...the past-50% growers, split by next year (AHEAD, look-ahead):")
    line("    grew >= 50% AGAIN", hk[hk["g_next"] >= 0.5])
    line("    grew 0-50%", hk[hk["g_next"].between(0, 0.5, inclusive="left")])
    line("    earnings fell", hk[hk["g_next"] < 0])
    bk = base.dropna(subset=["g_next"])
    line("AHEAD: any name that WILL grow >= 50% next year", bk[bk["g_next"] >= 0.5])
    line("AHEAD: any name whose earnings WILL fall next year", bk[bk["g_next"] < 0])

    # ---------------- D: the P/E question
    print("\n== D. Trailing P/E bucket: next-12-month excess return and what the earnings did next ==")
    pe = 1 / u["ep"].where(u["ni_ttm"] > 0)
    order = ["loss-making", "P/E < 5", "5-10", "10-15", "15-20", "20-30", "30-50", "50-100", "P/E >= 100"]
    b = pd.cut(pe, [0, 5, 10, 15, 20, 30, 50, 100, np.inf], right=False, labels=order[1:]).astype(object)
    b = b.where(u["ni_ttm"] > 0, "loss-making")
    t = bucket_table(u, b, order)
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        print(t.to_string())
    lowpe = u[(pe < 3)].sort_values("date")
    print(f"\n  P/E < 3 rows: {len(lowpe)} ({len(lowpe) / nd:.1f}/month). Examples (P/E, next-year NI change, next-12m "
          "excess):")
    for _, r in lowpe.drop_duplicates("symbol").head(12).iterrows():
        nxt = r["ni_ttm_f12"] / r["ni_ttm"] - 1 if pd.notna(r["ni_ttm_f12"]) else np.nan
        print(f"    {r['date'].date()} {str(r['symbol']):6s} P/E {1 / r['ep']:4.1f}  NI {r['ni_ttm'] / 1e9:6.2f}B "
              f"-> next yr {nxt:+.0%}  xs12 {r['xs_12m']:+.0%}")
    hipe = u[pe >= 300].sort_values("date")
    print(f"  P/E >= 300 rows: {len(hipe)} ({len(hipe) / nd:.1f}/month). Examples:")
    for _, r in hipe.drop_duplicates("symbol").head(12).iterrows():
        nxt = r["ni_ttm_f12"] / r["ni_ttm"] - 1 if pd.notna(r["ni_ttm_f12"]) else np.nan
        print(f"    {r['date'].date()} {str(r['symbol']):6s} P/E {1 / r['ep']:6.0f}  NI {r['ni_ttm'] / 1e9:6.3f}B "
              f"-> next yr {nxt:+.0%}  xs12 {r['xs_12m']:+.0%}")


if __name__ == "__main__":
    main()
