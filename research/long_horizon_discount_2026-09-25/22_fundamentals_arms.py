"""Part 11: do point-in-time fundamentals improve the long-term momentum sleeve? (2026-12-02)

    .venv/bin/python research/long_horizon_discount_2026-09-25/22_fundamentals_arms.py > research/long_horizon_discount_2026-09-25/22_results.txt

Why now: the fundamentals study (research/fundamentals_2026-12-01, sections 10-12) found, at the same
1-12 month horizons this sleeve trades, that (a) quality (QMJ, ROE, FCF margin) ranks next-month returns
and fell less in all four 2018-2022 corrections, and (b) in cyclical industries a cheap P/E with margins above
their 5-year mean predicts worse returns. Part 8 (19_quality_and_timing) could only test fundamentals on
today's tickers; the new PIT layer covers delisted names (signals/fundamentals/pit_features.py, leakage
rules there: filings usable only on dates after the filed date, as first reported, no stale rows).

Pre-registered (written 2026-12-02 before the first run). Harness, costs, liquid-300, top 20 by 12-1
momentum, weekly decision dates in 4 monthly offsets, entry at the next open: exactly 19's.
  Sleeve arms (a dropped name is replaced by the next one down the momentum ranking; a name with no
  fundamentals on record is KEPT, because missing data partly means "later delisted"):
    F1 junk_out       drop names in the bottom third of QMJ quality within that date's liquid-300
    F2 cyc_peak_out   drop cyclical-industry names (fundamentals CYCLICAL_SIC) whose operating margin is above
                      its 5-year mean AND whose E/P is in the cheapest fifth of the liquid-300's cyclical names
    F3 lossy_pump_pit 19's no_lossy_pump with PIT fundamentals: pump (more than doubled in 3 months or above 2x
                      its 200-day average) AND TTM net income < 0. IN-SAMPLE: prompted by 18 on this history.
  Blend arms: each sleeve arm at 30% with 70% SPY, reset monthly, against the fixed 70/30.
  Windows: VALIDATION = daily returns 2019-01..2024-12 (the verdict). TEST = 2025-01-01..2026-04-30, read
  once and reported. No price after 2026-04-30 is used (momentum/HTF's sealed test starts 2026-05-15).
  Decision rule for the forward shadow (validation only): the arm's paired active return vs its own baseline
  is positive with the 95% CI clear of zero; OR the point estimate is >= 0 and the worst-offset max drawdown
  is at least 5 points smaller. Otherwise the arm is not added.
"""
from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research" / "fundamentals_2026-12-01"))
from signals.fundamentals.pit_features import (  # noqa: E402
    CIK_MAP, anchor_market_cap, asof_join, industry_flags, quarterly_all, valuation_ratios,
)

DATA_END = pd.Timestamp("2026-04-30")
VALID = (pd.Timestamp("2019-01-01"), pd.Timestamp("2024-12-31"))
TEST = (pd.Timestamp("2025-01-01"), DATA_END)
FD = REPO / "Data" / "research" / "fundamentals"


def _load(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = _load("an", HERE / "18_sleeve_anatomy.py")
ro = _load("ro", HERE / "16_risk_overlays.py")
scr = _load("scr", REPO / "research" / "fundamentals_2026-12-01" / "04_quality_value_screen.py")
bp = _load("bp", REPO / "research" / "fundamentals_2026-12-01" / "02_build_panel.py")
rb = an.rb
N_TOP, STEP, BLEND = 20, 4, 0.30
SLEEVE_ARMS = ["base", "F1_junk_out", "F2_cyc_peak_out", "F3_lossy_pump_pit"]


def fundamentals_for(p: pd.DataFrame) -> pd.DataFrame:
    """PIT fundamentals + QMJ composite for every liquid-300 row (date, ticker = PIT sec_id)."""
    m = pd.read_parquet(CIK_MAP, columns=["sec_id", "cik", "method", "valid", "sic"])
    m.loc[(m["method"] == "fulltext") & ~m["valid"].fillna(False).astype(bool), "cik"] = None
    rows = p[["date", "ticker"]].rename(columns={"ticker": "sec_id"}).merge(m[["sec_id", "cik", "sic"]],
                                                                             on="sec_id", how="left")
    q = quarterly_all(ciks=set(rows["cik"].dropna()))
    rows = asof_join(rows, q)
    adj = pd.read_parquet(FD / "px_adj.parquet").loc[:DATA_END]
    raw = pd.read_parquet(FD / "px_raw.parquet").loc[:DATA_END]
    dv = pd.read_parquet(FD / "px_dv.parquet").loc[:DATA_END]
    dates = pd.DatetimeIndex(sorted(rows["date"].unique()))
    adj5 = adj.ffill(limit=5)
    r_i, c_i = adj.index.get_indexer(rows["date"]), adj.columns.get_indexer(rows["sec_id"])
    ok = (r_i >= 0) & (c_i >= 0)
    rows["adj_d"] = np.where(ok, adj5.values[np.maximum(r_i, 0), np.maximum(c_i, 0)], np.nan)
    rows["mcap"] = anchor_market_cap(rows, adj, raw)
    rows = valuation_ratios(rows).join(industry_flags(rows["sic"]))
    cols = [c for c in adj.columns if c in set(rows["sec_id"])] + ["SPY"]
    pf = bp.price_features(adj[cols], dv.reindex(columns=cols), adj["SPY"].dropna(), dates)
    for k in ("beta", "vol_1y"):
        s = pf[k].stack()
        s.index.names = ["date", "sec_id"]
        rows = rows.merge(s.rename(k).reset_index(), on=["date", "sec_id"], how="left")
    rows = scr.add_composites(rows)
    return rows.rename(columns={"sec_id": "ticker"})


def window_stats(r: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> tuple[float, float, float]:
    x = r.loc[lo:hi].dropna()
    eq = (1 + x).cumprod()
    yrs = len(x) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    sharpe = x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
    return cagr, sharpe, (eq / eq.cummax() - 1).min()


def main() -> None:
    ctx = an.build_context()
    cal, col, O, C = ctx["cal"], ctx["col"], ctx["O"], ctx["C"]
    end = int(cal.searchsorted(DATA_END, side="right")) - 1
    p = ctx["p"]
    p = p[p["date"] <= DATA_END].copy()
    f = fundamentals_for(p)
    keep = ["date", "ticker", "qmj", "ep", "opm_vs_mid", "cyclical_sic", "ni_ttm", "mcap"]
    p = p.merge(f[keep], on=["date", "ticker"], how="left")
    p["pump"] = (p["ret_63"] > 1.0) | (p["dist_sma200"] > 1.0)
    g = p.groupby("date")
    p["qmj_pct"] = g["qmj"].rank(pct=True)
    cyc = p[(p["cyclical_sic"] == 1) & (p["ep"] > 0)]
    p["ep_pct_cyc"] = cyc.groupby("date")["ep"].rank(pct=True).reindex(p.index)
    p["drop_F1"] = p["qmj_pct"] <= 1 / 3
    p["drop_F2"] = (p["cyclical_sic"] == 1) & (p["opm_vs_mid"] > 0) & (p["ep_pct_cyc"] >= 0.8)
    p["drop_F3"] = p["pump"] & (p["ni_ttm"] < 0)
    by_date = {d: x.sort_values("mom_12_1", ascending=False) for d, x in p.groupby("date")}
    dates = pd.DatetimeIndex(sorted(by_date))
    dates = dates[[int(cal.searchsorted(d, side="right")) <= end for d in dates]]

    def pick(arm: str, d) -> list[str]:
        x = by_date[d]
        if arm != "base":
            x = x[~x[f"drop_{arm[:2]}"].fillna(False).astype(bool)]
        return x["ticker"].head(N_TOP).tolist()

    ew = {a: {d: {t: 1 / N_TOP for t in pick(a, d)} for d in dates} for a in SLEEVE_ARMS}
    changed = {a: np.mean([len(set(ew[a][d]) - set(ew["base"][d])) for d in dates]) for a in SLEEVE_ARMS}
    top = pd.concat([by_date[d].head(N_TOP) for d in dates])
    print(f"=== Part 11: fundamentals arms on the top-{N_TOP} momentum sleeve (liquid-300, PIT, 4 offsets) ===")
    print(f"decisions {dates.min().date()}..{dates.max().date()}, prices to {cal[end].date()}; plain top-20 picks with "
          f"QMJ known {top['qmj'].notna().mean():.0%}, cyclical flag known {top['cyclical_sic'].notna().mean():.0%}")
    print("names changed per rebalance vs the plain top 20: " + ", ".join(f"{a} {changed[a]:.1f}" for a in SLEEVE_ARMS[1:]))
    for a in SLEEVE_ARMS[1:]:
        flagged = top[top[f"drop_{a[:2]}"].fillna(False).astype(bool)]
        print(f"  {a}: plain top-20 picks it drops {len(flagged) / len(top):.1%}; most frequent: "
              + ", ".join(f"{k}({v})" for k, v in flagged["ticker"].value_counts().head(12).items()))

    def blend(w: dict) -> dict:
        return {"SPY": 1 - BLEND, **{t: x * BLEND for t, x in w.items()}}

    rets: dict[str, list[pd.Series]] = {}
    for ph in range(STEP):
        ds = dates[ph::STEP]
        entries = [int(cal.searchsorted(d, side="right")) for d in ds]
        idx = cal[entries[0]:end + 1]
        b, _ = rb.simulate([{"SPY": 1.0}], entries[:1], O, C, col, end)
        plans = {a: [ew[a][d] for d in ds] for a in SLEEVE_ARMS}
        plans |= {f"b_{a}": [blend(ew[a][d]) for d in ds] for a in SLEEVE_ARMS}
        for a, ws in plans.items():
            v, _ = ro.simulate(ws, entries, O, C, col, end)
            rets.setdefault(a, []).append(pd.Series(np.diff(np.r_[1.0, v]) / np.r_[1.0, v][:-1], index=idx))
        rets.setdefault("spy", []).append(pd.Series(np.diff(np.r_[1.0, b]) / np.r_[1.0, b][:-1], index=idx))

    # 126-session blocks give ~12 blocks over validation; the 16-month test window would get only 2, so it uses
    # 21-session (monthly) blocks
    for label, (lo, hi), blk in (("VALIDATION 2019-2024 (verdict)", VALID, 126),
                                 ("TEST 2025-01..2026-04 (read once; 21-session blocks)", TEST, 21)):
        print(f"\n--- {label} ---")
        print(f"{'arm':22s} {'CAGR med':>9s} {'Sharpe med':>10s} {'MDD med / worst':>16s} {'vs own baseline /yr [95% CI]':>32s}")
        for group, baseline in ((SLEEVE_ARMS, "base"), ([f"b_{a}" for a in SLEEVE_ARMS], "b_base")):
            base_r = pd.concat(rets[baseline], axis=1).loc[lo:hi]
            for a in group:
                st = [window_stats(r, lo, hi) for r in rets[a]]
                cagr, sh, mdd = (np.array(x) for x in zip(*st))
                r = pd.concat(rets[a], axis=1).loc[lo:hi]
                pair = (r - base_r).dropna().mean(axis=1)
                ci = rb.block_ci(pair, block=blk) if a != baseline else (0.0, 0.0)
                print(f"{a:22s} {np.median(cagr):+9.1%} {np.median(sh):10.2f} {np.median(mdd):+7.1%} / {mdd.min():+6.1%} "
                      f"{pair.mean() * 252:+12.1%} [{ci[0]:+6.1%}, {ci[1]:+6.1%}]")
            print()
        s = [window_stats(r, lo, hi) for r in rets["spy"]]
        print(f"{'SPY':22s} {np.median([x[0] for x in s]):+9.1%} {np.median([x[1] for x in s]):10.2f} "
              f"{np.median([x[2] for x in s]):+7.1%}")


if __name__ == "__main__":
    main()
