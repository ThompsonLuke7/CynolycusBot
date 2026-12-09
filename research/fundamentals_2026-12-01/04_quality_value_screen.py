"""Experiment 03: single-ratio screen + the "Buffett's Alpha" ingredients (value, quality, low beta).

    .venv/bin/python research/fundamentals_2026-12-01/04_quality_value_screen.py > research/fundamentals_2026-12-01/04_results.txt

Background: Frazzini, Kabiller & Pedersen (2018) decompose Berkshire's 1976-2017 returns. Its loadings
on value, quality-minus-junk (QMJ: profitable, growing, safe, high-payout firms) and betting-against-beta
(low-beta stocks), plus ~1.7x cheap leverage, explain most of its alpha. This experiment asks whether the
stock-selection part of that recipe predicts returns in OUR universe (top 1000 liquid US stocks, 2017-2024,
delisted names included). Leverage and insurance float are not stock signals and are not tested.

Pre-registered (written 2026-12-01 before panel_monthly_v1 existed):
  Universe   in_universe & market cap known; VALIDATION decisions = month-ends 2017-01..2024-12.
             Decisions 2025-01..2025-08 are the screen's held-out test set and are NOT read here.
  Target     forward excess return vs the date median, delisted names held at last close as cash.
  Primary    1-month horizon (non-overlapping, the most independent observations); 3m and 12m secondary.
  Hurdle     |t| >= 3 on the primary horizon, with the sign below. Every null reports its MDE.
  Controls   each feature's IC is also reported after neutralizing (per-date rank regression) on
             size (ln mcap) and 12-1 momentum; non-risk features also on 1y volatility, because a
             low-volatility tilt can fake a quality signal (repo lesson: noise-trained control).
  Features and expected sign (literature in README section 1):
    value (+): ep, ep_norm, bm, sp, cfp, fcfp, ebit_ev, shy; industry-relative (rank within SIC 2-digit,
               >= 5 names) ebit_ev_ind, bm_ind, fcfp_ind; vs own 5-year history (+) ebit_ev_vs_own,
               sp_vs_own, fcfp_vs_own
    profitability (+): gpa, roe, roa, cfoa, roic, gmar, fcf_margin; accruals (-)
    growth (+): g_gp3y, rev_g, sue_ni
    safety: beta (-), vol_1y (-), lev (-), evol (-), altman_z (+)
    payout/investment: issuance (-), asset_g (-)
    composites (+): fscore; QMJ = mean of profitability, growth, safety, payout sub-scores (each the
               mean signed per-date percentile rank of its components, >= half present); value = mean
               rank of bm, ep, fcfp, ebit_ev; BUFFETT = mean(QMJ, value, low beta)
    baseline (+): mom_12_1
  Setup test (the pasted "quantitative Buffett" recipe, translated before looking):
    B1 quality+value: roic top tercile, fcf_ttm > 0, evol below median, lev below median,
       ebit_ev top tercile, ebit_ev_vs_own > 0
    B2 = B1 + mispricing: gap_12m bottom tercile (price fell more than TTM revenue)
    B3 = B2 + momentum confirmation: 3-month return above the date median
    Outcome: per-date mean excess return of the set at 3m and 12m (dates with >= 5 names).
  Robustness (reported): survivors-only universe; pessimistic delisting bound.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date, neutralize

REPO = Path(__file__).resolve().parents[2]
PANEL = REPO / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2024-12-31")

SIGN = {
    "ep": 1, "ep_norm": 1, "bm": 1, "sp": 1, "cfp": 1, "fcfp": 1, "ebit_ev": 1, "shy": 1,
    "ebit_ev_ind": 1, "bm_ind": 1, "fcfp_ind": 1, "ebit_ev_vs_own": 1, "sp_vs_own": 1, "fcfp_vs_own": 1,
    "gpa": 1, "roe": 1, "roa": 1, "cfoa": 1, "roic": 1, "gmar": 1, "fcf_margin": 1, "accruals": -1,
    "g_gp3y": 1, "rev_g": 1, "sue_ni": 1,
    "beta": -1, "vol_1y": -1, "lev": -1, "evol": -1, "altman_z": 1,
    "issuance": -1, "asset_g": -1,
    "fscore": 1, "qmj": 1, "value": 1, "buffett": 1, "mom_12_1": 1,
}
FAMILY = {
    "profitability": ["gpa", "roe", "roa", "cfoa", "roic", "gmar", "fcf_margin", "accruals"],
    "growth": ["g_gp3y", "rev_g", "sue_ni"],
    "safety": ["beta", "vol_1y", "lev", "evol", "altman_z"],
    "payout": ["issuance", "shy"],
}
RISK = {"beta", "vol_1y", "evol", "lev", "altman_z"}


def prank(u: pd.DataFrame, col: str) -> pd.Series:
    return u.groupby("date")[col].rank(pct=True)


def add_composites(u: pd.DataFrame) -> pd.DataFrame:
    for c in ("ebit_ev", "bm", "fcfp"):
        g = u.groupby(["date", "sic2"])[c]
        u[f"{c}_ind"] = g.rank(pct=True).where(g.transform("count") >= 5)
    signed = {c: (prank(u, c) if SIGN[c] > 0 else 1 - prank(u, c)) for f in FAMILY.values() for c in f}
    subs = {}
    for fam, cols in FAMILY.items():
        m = pd.concat([signed[c] for c in cols], axis=1)
        subs[fam] = m.mean(axis=1).where(m.notna().sum(axis=1) >= (len(cols) + 1) // 2)
    s = pd.DataFrame(subs)
    u["qmj"] = s.mean(axis=1).where(s.notna().sum(axis=1) >= 3)
    v = pd.concat([prank(u, c) for c in ("bm", "ep", "fcfp", "ebit_ev")], axis=1)
    u["value"] = v.mean(axis=1).where(v.notna().sum(axis=1) >= 3)
    parts = pd.concat([prank(u, "qmj"), prank(u, "value"), 1 - prank(u, "beta")], axis=1)
    u["buffett"] = parts.mean(axis=1).where(parts.notna().all(axis=1))
    return u


def screen(u: pd.DataFrame, horizons=("1m", "3m", "12m"), suffix: str = "", neutral: bool = True) -> pd.DataFrame:
    rows = []
    for f, sgn in SIGN.items():
        r = {"feature": f, "sign": "+" if sgn > 0 else "-", "cover": u[f].notna().mean()}
        for h in horizons:
            st = block_stats(ic_per_date(u, f, f"xs_{h}{suffix}"), h)
            r[f"ic_{h}"], r[f"t_{h}"], r[f"mde_{h}"] = st["mean"], st["t"], st["mde"]
        if neutral:
            ctrl = ["ln_mcap", "mom_12_1"] + ([] if f in RISK or f in ("mom_12_1", "buffett") else ["vol_1y"])
            ctrl = [c for c in ctrl if c != f]
            u["_n"] = neutralize(u, f, ctrl)
            st = block_stats(ic_per_date(u, "_n", f"xs_1m{suffix}"), "1m")
            r["ic_1m_neutral"], r["t_1m_neutral"] = st["mean"], st["t"]
        r["pass"] = (sgn * r["t_1m"] >= 3)
        rows.append(r)
    return pd.DataFrame(rows)


def setup_sets(u: pd.DataFrame) -> dict[str, pd.Series]:
    t3 = lambda c: prank(u, c) > 2 / 3  # noqa: E731
    med = lambda c: prank(u, c) < 0.5   # noqa: E731
    b1 = t3("roic") & (u["fcf_ttm"] > 0) & med("evol") & med("lev") & t3("ebit_ev") & (u["ebit_ev_vs_own"] > 0)
    b2 = b1 & (prank(u, "gap_12m") < 1 / 3)
    b3 = b2 & (prank(u, "ret_3m") > 0.5)
    quality_only = t3("roic") & (u["fcf_ttm"] > 0) & med("evol") & med("lev")
    return {"quality only": quality_only, "B1 quality+value": b1, "B2 +mispricing": b2,
            "B3 +momentum confirm": b3}


def main() -> None:
    p = pd.read_parquet(PANEL)
    u = p[p["in_universe"] & (p["date"] >= FIRST) & (p["date"] <= LAST)].copy()
    u = u[u["mcap"].notna()].copy()
    u = add_composites(u)
    print(f"Validation universe: {len(u):,} rows, {u['date'].nunique()} month-ends "
          f"{u['date'].min().date()}..{u['date'].max().date()}, {u['sec_id'].nunique():,} securities; "
          f"rows from securities that later stopped trading {(~u['alive'].astype(bool)).mean():.1%}")

    pd.set_option("display.width", 220)
    res = screen(u)
    cols = ["feature", "sign", "cover", "ic_1m", "t_1m", "mde_1m", "ic_1m_neutral", "t_1m_neutral",
            "ic_3m", "t_3m", "ic_12m", "t_12m", "mde_12m", "pass"]
    print("\n=== Screen: rank IC with forward excess return (validation 2017-2024) ===")
    print("    pass = expected sign with |t| >= 3 at 1m.  neutral = after size + momentum (+ vol for non-risk)")
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\n=== Robustness: survivors only (the biased view) and pessimistic delisting, 1m and 12m ===")
    alive = screen(u[u["alive"].astype(bool)].copy(), horizons=("1m", "12m"), neutral=False)
    d0 = screen(u, horizons=("1m", "12m"), suffix="_d0", neutral=False)
    cmp_ = res[["feature", "ic_1m", "ic_12m"]].merge(
        alive[["feature", "ic_1m", "ic_12m"]], on="feature", suffixes=("", "_alive")).merge(
        d0[["feature", "ic_1m", "ic_12m"]].rename(columns={"ic_1m": "ic_1m_d0", "ic_12m": "ic_12m_d0"}), on="feature")
    print(cmp_.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\n=== Setup test: per-date mean excess return of the set ===")
    sets = setup_sets(u)
    for name, mask in sets.items():
        s = u[mask]
        n = s.groupby("date").size()
        good = n[n >= 5].index
        line = f"{name:<24} names/date median {n.median():4.0f} (dates >= 5 names: {len(good)})"
        print(line)
        for h in ("3m", "12m"):
            per = s[s["date"].isin(good)].groupby("date")[f"xs_{h}"].mean()
            print(fmt(f"    excess {h}", block_stats(per, h), width=58))
        if name.startswith("B3"):
            last = s[s["date"] == s["date"].max()]
            print("    latest validation members:", ", ".join(sorted(last["symbol"].astype(str))[:30]))

    # Descriptive: Berkshire Hathaway vs SPY inside our window (the pasted claim about 2015-2024).
    bars = REPO / "Data" / "research" / "bars_1d_sip_adj_pit"
    px = {}
    for t in ("BRK.B", "SPY"):
        if (bars / f"{t}.parquet").exists():
            b_ = pd.read_parquet(bars / f"{t}.parquet", columns=["timestamp", "close"])
            px[t] = pd.Series(b_["close"].values, index=pd.to_datetime(b_["timestamp"]).dt.tz_localize(None).dt.normalize())
    if len(px) == 2:
        a_ = pd.DataFrame(px).loc["2016-01-04":"2024-12-31"].dropna()
        yrs = (a_.index[-1] - a_.index[0]).days / 365.25
        cagr = (a_.iloc[-1] / a_.iloc[0]) ** (1 / yrs) - 1
        print(f"\nDescriptive: total-return CAGR {a_.index[0].date()}..{a_.index[-1].date()}: "
              f"BRK.B {cagr['BRK.B']:+.1%}, SPY {cagr['SPY']:+.1%} (adjusted closes, dividends reinvested)")


if __name__ == "__main__":
    main()
