"""Does P/E matter? Pre-registered tests on the daily point-in-time panel (2026-12-17).

    .venv/bin/python research/pe_study_2026-12-17/02_pe_tests.py > research/pe_study_2026-12-17/02_results.txt

Everything below this header (hypotheses, signals, windows, verdict rules) was written BEFORE the first run.

Question (user, 2026-12-17): people quote P/E constantly; does it actually help? Overall, across sectors, against
peers, against the stock's own history? Does it line up with other fundamentals? Does a CHANGE in P/E mean
anything? At next-day, next-week, next-month and next-quarter horizons.

Panel: Data/research/pe_study/daily_panel_v1.parquet (01_build_daily_panel.py): every session, the top 1,000
US stocks by liquidity at the prior month-end, delisted names included and held at their last close.
Signal: earnings yield E/P = trailing-12-month net income / market cap, i.e. 1 / (P/E). High E/P = LOW P/E =
"cheap". Loss-makers have negative E/P and rank as the most expensive (the "all names" version); the
"P/E defined" version keeps E/P > 0 only. Every IC is reported so that POSITIVE = cheap (low P/E) stocks did
better. Forward excess return = the stock's return minus the same day's median universe return.

Windows
  DISCOVERY  decisions 2017-01-03.., forward window ending by 2024-12-31 (fundamentals validation era).
  LATE       decisions 2025-01-02.., forward window ending by 2026-04-30 (fundamentals data stop). Partly seen:
             experiment 01 looked at E/P x cyclicality through 2025-08 and the one-shot cyclical check used
             2025-09..2026-03, so the late window is a replication check, not a clean test. Oct-Nov 2026 stays
             sealed and is never loaded.
Rows whose market cap rests on a mis-scaled share count (fstats.share_scale_flag, point-in-time) are dropped;
a robustness line keeps them.
Amendment before the first run (2026-12-17, after the panel build log, no returns looked at): rows with
E/P > 1 (P/E below 1) or E/P < -3 are also dropped as data errors. They are share counts tagged in thousands
(COP, MCD, KO, GRMN, FLIR...), which the point-in-time flag catches only 42% of the time (share dropped is
printed at the top of the results).

Pre-registered hypotheses (H0 = no relation in each case)
  H1  Overall: rank IC(E/P, forward excess return) at 1, 5, 21, 63 sessions.
      H1p "P/E-specific": E/P residualised on the past 1/5/21-session returns and 12-1 momentum. E/P has the
          price in the denominator, so at short horizons raw E/P partly measures "the price just fell", which
          short-term reversal rewards. The residual removes that channel. H1p is the primary P/E verdict.
      H1s one session of delay (enter at the next close).
  H2  Peer-relative: E/P ranked within its group, compared with returns within the same group (pure peer
      comparison): identity sector (11), SIC 2-digit industry (>= 10 names), SIC 3-digit peers (>= 6 names).
      Also each group-relative rank against the whole-market return. Asness, Porter & Stevens (2000) predict
      within-industry > raw; tested as the paired per-date difference (within - raw).
  H3  Across sectors: sector median E/P vs the sector's mean forward excess return (sectors with >= 15 names,
      dates with >= 8 sectors).
  H4  Own history: E/P minus the stock's median E/P over the prior 60 month-ends (>= 36; available 2019+).
  H5  Change in P/E over k = 1, 5, 21, 63 sessions, tested against the matching horizon (k = h), E > 0 at both
      ends: (a) P/E contraction, -dlog(P/E); (b) its price part -dlog(market cap); (c) its earnings part
      dlog(TTM earnings), nonzero only when a new quarter arrived; (d) -dlog(P/E) residualised on the same
      window's return (the part of a P/E change that is not just the price move). Also the all-names E/P change
      split exactly into an earnings part and a price part.
  H6  Incremental: E/P IC after residualising on (C1) size, beta, 63-day vol, 12-1 momentum, 1-month return;
      (C2) C1 + book/price, sales/price, FCF/price; (C3) C2 + ROE, gross profit/assets, FCF margin;
      (C4) C3 + revenue growth. All on the same rows as the raw IC.
Exploratory grid (labelled as such): E/P IC within each of the 11 sectors; size terciles; profitable only;
cyclical / defensive / other industries (pit_features SIC lists, fixed 2026-12-01); revenue-growth terciles;
ROE terciles; SPY above / below its 200-session average (known at the decision); each calendar year; trailing
P/E buckets; cheapest-minus-dearest quintile returns with turnover and costs (10 bp per side assumed).

Verdict rules (plain words, fixed before the run)
  * WORKS: |t| >= 3 in DISCOVERY (multiple-testing bar, Harvey-Liu-Zhu style); the late window's sign is shown.
  * HINT: 2 <= |t| < 3. Not proven.
  * DOESN'T WORK: |t| < 2 AND the test could reliably see (MDE <=) a realistic edge: IC 0.03 at 21 sessions
    (the size of the quality signal that passed the fundamentals screen), scaled by sqrt(h / 21) for other
    horizons (1d 0.0065, 5d 0.015, 21d 0.030, 63d 0.052).
  * CAN'T TELL YET: |t| < 2 and the MDE is larger than that edge; reported with how much more data it needs.
  The exploratory grid also reports Benjamini-Hochberg q-values; only |t| >= 3 cells are called "works".

Changes after the first full run (2026-12-17; hypotheses and verdict rules unchanged):
  * H5x (post-hoc diagnostic) added. H5d's rank residualisation leaves the price move in: on rows with no new
    quarter the P/E change IS the price change, and the residual keeps a linear slope on the return rank, which
    rank IC turns into the full short-term-reversal signal. H5d is kept in the output and marked as flawed; H5x
    gives the clean "beyond the price" test (the earnings part, net of the window's return, on rows where a
    new quarter arrived).
  * P/E bucket returns are shown relative to the average stock on the same date (the first run showed them vs
    the median stock, which makes every bucket look positive because returns are right-skewed).
  * Year-by-year cells use 1-month bootstrap blocks (6-month blocks leave two blocks per year).
  * groupby(observed=True) to silence pandas warnings (no number changes).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from pestats import (  # noqa: E402
    COST_ONE_WAY, bstats, fmt, ic_by, pooled_within, ref_ic, resid_rank, spread, verdict,
)

PANEL = REPO / "Data" / "research" / "pe_study" / "daily_panel_v1.parquet"
OUT = HERE / "outputs"
H = (1, 5, 21, 63)
HNAME = {1: "1d (next day)", 5: "5d (next week)", 21: "21d (next month)", 63: "63d (next quarter)"}
DISC_START, DISC_END = pd.Timestamp("2017-01-03"), pd.Timestamp("2024-12-31")
LATE_START, LATE_END = pd.Timestamp("2025-01-02"), pd.Timestamp("2026-04-30")
SECTOR_NAMES = {"XLK": "Technology", "XLV": "Health care", "XLF": "Financials", "XLY": "Consumer discretionary",
                "XLI": "Industrials", "XLC": "Communication", "XLP": "Consumer staples", "XLE": "Energy",
                "XLB": "Materials", "XLRE": "Real estate", "XLU": "Utilities"}
ROWS: list[dict] = []          # every test line, for outputs/ic_summary.csv


def record(section: str, name: str, h: int, win: str, st: dict, extra: dict | None = None) -> None:
    ROWS.append({"section": section, "test": name, "h": h, "window": win, **st, **(extra or {})})


def load() -> tuple[pd.DataFrame, np.ndarray]:
    p = pd.read_parquet(PANEL)
    p = p[p["date"] >= DISC_START].reset_index(drop=True)
    if os.environ.get("PE_SMOKE"):           # code check only: every 15th session
        keep = np.sort(p["date"].unique())[::15]
        p = p[p["date"].isin(keep)].reset_index(drop=True)
    sess = np.sort(p["date"].unique())
    pos = pd.Series(np.arange(len(sess)), index=sess)
    p["pi"] = p["date"].map(pos).values
    # forward-window end dates on the panel's own session calendar (which runs to the data stop)
    for h in H:
        e = p["pi"].values + h + 1        # +1 covers the one-session-delay variant too
        p[f"end_{h}"] = np.where(e < len(sess), sess[np.minimum(e, len(sess) - 1)], np.datetime64("NaT"))
    return p, sess


def window(p: pd.DataFrame, h: int, win: str) -> pd.DataFrame:
    if win == "disc":
        return p[(p["date"] >= DISC_START) & (p[f"end_{h}"] <= DISC_END)]
    return p[(p["date"] >= LATE_START) & (p[f"end_{h}"] <= LATE_END)]


def bm(win: str) -> int:
    return 6 if win == "disc" else 3


def test_line(section: str, name: str, per_date_disc: pd.Series, per_date_late: pd.Series | None, h: int,
              extra: dict | None = None, show_verdict: bool = True) -> dict:
    sd = bstats(per_date_disc, 6)
    record(section, name, h, "disc", sd, extra)
    sl = None
    if per_date_late is not None:
        sl = bstats(per_date_late, 3)
        record(section, name, h, "late", sl, extra)
    v = verdict(sd, h, sl) if show_verdict else ""
    line = fmt(f"  {name}", sd)
    if sl is not None and np.isfinite(sl["mean"]):
        line += f"\n  {'':<58} late {sl['mean']:+.4f} [{sl['lo']:+.4f}, {sl['hi']:+.4f}] t {sl['t']:+.1f} n {sl['n']}"
    if v:
        line += f"\n  {'':<58} -> {v}"
    print(line)
    return sd


def bh(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = np.isfinite(p).sum()
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    q = np.full(len(p), np.nan)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def main() -> None:
    from scipy.stats import norm
    OUT.mkdir(exist_ok=True)
    p, sess = load()
    flagged = p["scale_flag"].fillna(False).astype(bool) | (p["ep"] > 1) | (p["ep"] < -3)
    print(f"panel: {len(p):,} rows, {p['date'].nunique()} sessions {p['date'].min().date()}..{p['date'].max().date()}, "
          f"{p['sec_id'].nunique():,} securities; share-scale flagged or implausible-E/P rows dropped: {flagged.mean():.2%}")
    ok = ~flagged
    ident = (p.loc[ok, "dep_21"] - p.loc[ok, "dep_earn_21"] - p.loc[ok, "dep_px_21"]).abs()
    print(f"change split identity on kept rows: max |dep - earn - px| {ident.max():.1e} (float32 rounding)")
    p_all = p
    p = p[~flagged].reset_index(drop=True)
    p["ep_pos"] = p["ep"].where(p["ep"] > 0)
    p["ep_norm_pos"] = p["ep_norm"]
    print(f"E/P known on {p['ep'].notna().mean():.1%} of rows, positive on {(p['ep'] > 0).mean():.1%}; "
          f"median names with E/P per session {p.dropna(subset=['ep']).groupby('date').size().median():.0f}")
    print("Convention: POSITIVE IC = cheap (high E/P, low P/E) stocks beat expensive ones over the horizon.\n")

    # ---------------------------------------------------------------- H1 overall
    print("=" * 110)
    print("H1. OVERALL: does a low P/E predict beating the market?  (rank IC, block bootstrap)")
    print("=" * 110)
    p["ep_resid"] = resid_rank(p, "ep", ["ret_1", "ret_5", "ret_21", "mom_12_1"])
    p["ep_pos_resid"] = resid_rank(p, "ep_pos", ["ret_1", "ret_5", "ret_21", "mom_12_1"])
    pa = p_all.copy()
    for h in H:
        print(f"\n-- horizon {HNAME[h]}   (realistic edge for this horizon: IC {ref_ic(h):.4f})")
        d, l = window(p, h, "disc"), window(p, h, "late")
        y = f"xfwd_{h}"
        test_line("H1", "H1 E/P, all names (losses = most expensive)", ic_by(d, "ep", y)[0], ic_by(l, "ep", y)[0], h)
        test_line("H1", "H1p E/P minus the recent-price channel [PRIMARY]", ic_by(d, "ep_resid", y)[0],
                  ic_by(l, "ep_resid", y)[0], h)
        test_line("H1", "H1s E/P, enter one session later", ic_by(d, "ep", f"xfwdskip_{h}")[0],
                  ic_by(l, "ep", f"xfwdskip_{h}")[0], h)
        test_line("H1", "H1+ E/P > 0 only (P/E defined)", ic_by(d, "ep_pos", y)[0], ic_by(l, "ep_pos", y)[0], h)
        test_line("H1", "H1+p E/P > 0 only, minus the recent-price channel", ic_by(d, "ep_pos_resid", y)[0],
                  ic_by(l, "ep_pos_resid", y)[0], h)
        test_line("H1", "H1n normalised E/P (5-year average earnings)", ic_by(d, "ep_norm", y)[0],
                  ic_by(l, "ep_norm", y)[0], h)
        da = window(pa, h, "disc")
        test_line("H1", "H1r robustness: keep flagged / implausible rows", ic_by(da, "ep", y)[0], None, h,
                  show_verdict=False)

    # ---------------------------------------------------------------- P/E buckets
    print("\n" + "=" * 110)
    print("BUCKETS. Forward return by trailing P/E, relative to the AVERAGE stock on the same date (DISCOVERY; per-date bucket means, averaged)")
    print("=" * 110)
    edges = [0, 10, 15, 20, 30, 50, 100, np.inf]
    labels = ["0-10", "10-15", "15-20", "20-30", "30-50", "50-100", ">=100"]
    pe = 1 / p["ep"]
    p["pe_bucket"] = pd.cut(pe.where(p["ep"] > 0), edges, labels=labels, right=False).astype(object)
    p.loc[p["ep"] <= 0, "pe_bucket"] = "loss"
    order = ["loss", *labels]
    brows = []
    for h in H:
        d = window(p, h, "disc").dropna(subset=[f"xfwd_{h}"])
        d = d.assign(rel=d[f"xfwd_{h}"] - d.groupby("date")[f"xfwd_{h}"].transform("mean")).dropna(subset=["pe_bucket"])
        bmean = d.groupby(["date", "pe_bucket"])["rel"].agg(["mean", "size"]).reset_index()
        bmean = bmean[bmean["size"] >= 5]
        share = d["pe_bucket"].value_counts(normalize=True)
        line = f"  {HNAME[h]:<20}"
        for b in order:
            s = bmean[bmean["pe_bucket"] == b].set_index("date")["mean"]
            st = bstats(s, 6)
            brows.append({"h": h, "bucket": b, "share": share.get(b, np.nan), **st})
            line += f" {b:>6} {100 * st['mean']:+.2f}%"
        print(line)
    bt = pd.DataFrame(brows)
    bt.to_csv(OUT / "pe_buckets.csv", index=False)
    print("  share of rows: " + ", ".join(f"{b} {bt[(bt.h == 21) & (bt.bucket == b)]['share'].iloc[0]:.1%}" for b in order))
    print("  95% CI of each bucket's mean, 63d: " + ", ".join(
        f"{r.bucket} [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]" for r in bt[bt.h == 63].itertuples()))

    # ---------------------------------------------------------------- spreads and costs
    print("\n" + "=" * 110)
    print(f"SPREAD. Cheapest fifth minus dearest fifth by E/P (equal weight), with turnover and costs "
          f"({COST_ONE_WAY * 1e4:.0f} bp per side assumed)")
    print("=" * 110)
    srows = []
    for sig, lab in (("ep", "all names"), ("ep_pos", "E/P > 0 only")):
        for h in H:
            for win in ("disc", "late"):
                d = window(p, h, win)
                sp = spread(d, sig, f"xfwd_{h}", h)
                st = bstats(sp["per_date"], bm(win))
                per_yr = 252 / h
                net = st["mean"] - sp["cost"]
                srows.append({"signal": lab, "h": h, "window": win, "gross": st["mean"], "lo": st["lo"], "hi": st["hi"],
                              "t": st["t"], "turnover": sp["turnover"], "cost": sp["cost"], "net": net,
                              "gross_yr": st["mean"] * per_yr, "net_yr": net * per_yr})
                if win == "disc" and sig == "ep":
                    sp["per_date"].rename("spread").to_frame().to_csv(OUT / f"spread_ep_h{h}_disc.csv")
                if win == "late" and sig == "ep":
                    sp["per_date"].rename("spread").to_frame().to_csv(OUT / f"spread_ep_h{h}_late.csv")
    sdf = pd.DataFrame(srows)
    sdf.to_csv(OUT / "spreads.csv", index=False)
    for r in sdf.itertuples():
        print(f"  {r.signal:<13} {r.h:>2}d {r.window:<4} gross {100 * r.gross:+.3f}% per period "
              f"[{100 * r.lo:+.3f}, {100 * r.hi:+.3f}] t {r.t:+.1f} | turnover {r.turnover:.2f} cost {100 * r.cost:.3f}% "
              f"| net {100 * r.net:+.3f}%  = {100 * r.gross_yr:+.1f}%/yr gross, {100 * r.net_yr:+.1f}%/yr net")

    # ---------------------------------------------------------------- H2 peers, H3 sectors, H4 own history
    print("\n" + "=" * 110)
    print("H2/H3/H4. PEERS, SECTORS, OWN HISTORY")
    print("=" * 110)
    groups = [("sector_etf", "identity sector (11)", 15), ("sic2", "SIC 2-digit industry", 10),
              ("sic3", "SIC 3-digit peers", 6)]
    for g, _, mn in groups:
        p[f"ep_in_{g}"] = p.groupby(["date", g])["ep"].rank(pct=True)
        p.loc[p.groupby(["date", g])["ep"].transform("count") < mn, f"ep_in_{g}"] = np.nan
    diff_rows = []
    for h in H:
        print(f"\n-- horizon {HNAME[h]}   (realistic edge: IC {ref_ic(h):.4f})")
        y = f"xfwd_{h}"
        d, l = window(p, h, "disc"), window(p, h, "late")
        raw_d = ic_by(d, "ep", y)[0]
        for g, lab, mn in groups:
            wd, wl = pooled_within(d, "ep", y, g, mn), pooled_within(l, "ep", y, g, mn)
            test_line("H2", f"H2 within {lab}: cheap vs peers, return vs peers", wd, wl, h)
            sig = f"ep_in_{g}"
            test_line("H2", f"H2m {lab}-relative cheapness vs market return", ic_by(d, sig, y)[0],
                      ic_by(l, sig, y)[0], h, show_verdict=False)
            dd = (wd - raw_d).dropna()
            st = test_line("H2", f"H2d within {lab} minus raw IC (paired)", dd, None, h, show_verdict=False)
            diff_rows.append({"h": h, "group": lab, **st})
        # H3 sector rotation
        def sector_table(x: pd.DataFrame) -> pd.DataFrame:
            s = x.dropna(subset=["sector_etf", "ep", y]).groupby(["date", "sector_etf"]).agg(
                ep_med=("ep", "median"), r=(y, "mean"), n=("ep", "size")).reset_index()
            return s[s["n"] >= 15]
        sd_, sl_ = sector_table(d), sector_table(l)
        test_line("H3", "H3 across sectors: cheap sector vs dear sector", ic_by(sd_, "ep_med", "r", min_n=8)[0],
                  ic_by(sl_, "ep_med", "r", min_n=8)[0], h)
        # H4 own history
        test_line("H4", "H4 cheap vs its own 5-year history", ic_by(d, "ep_vs_own", y)[0],
                  ic_by(l, "ep_vs_own", y)[0], h)
        test_line("H4", "H4w own history, ranked within sector", pooled_within(d, "ep_vs_own", y, "sector_etf", 15),
                  pooled_within(l, "ep_vs_own", y, "sector_etf", 15), h, show_verdict=False)

    # ---------------------------------------------------------------- exploratory: per sector and subgroups
    print("\n" + "=" * 110)
    print("EXPLORATORY. E/P IC inside each sector and subgroup (ranks within the subgroup; DISCOVERY; "
          "late window shown for |t| >= 3 cells)")
    print("=" * 110)
    p["size_t"] = p.groupby("date")["ln_mcap"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=["small", "mid", "large"]))
    p["growth_t"] = p.groupby("date")["rev_g"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low growth", "mid growth", "high growth"]) if s.notna().sum() >= 30 else s)
    p["roe_t"] = p.groupby("date")["roe"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low ROE", "mid ROE", "high ROE"]) if s.notna().sum() >= 30 else s)
    p["cyc"] = np.select([p["cyclical_sic"] == 1, p["defensive_sic"] == 1, p["sic"].notna()],
                         ["cyclical", "defensive", "other industries"], default=None)
    p["regime"] = np.where(p["spy_up"] == 1, "SPY above 200d", np.where(p["spy_up"] == 0, "SPY below 200d", None))
    p["profitable"] = np.where(p["ep"] > 0, "profitable (P/E defined)", np.where(p["ep"] <= 0, "loss-making", None))
    p["sector_name"] = p["sector_etf"].map(SECTOR_NAMES)
    p["year"] = p["date"].dt.year.astype(str)
    grid = []
    for col, mn in (("sector_name", 15), ("size_t", 30), ("profitable", 30), ("cyc", 15), ("growth_t", 30),
                    ("roe_t", 30), ("regime", 30), ("year", 30)):
        for h in H:
            y = f"xfwd_{h}"
            d, l = window(p, h, "disc"), window(p, h, "late")
            ic_d, _ = ic_by(d, "ep", y, ("date", col), mn)
            ic_l, _ = ic_by(l, "ep", y, ("date", col), mn)
            for gval in sorted(ic_d.index.get_level_values(1).unique()):
                s = ic_d.xs(gval, level=1)
                st = bstats(s, 1 if col == "year" else 6)
                sl = bstats(ic_l.xs(gval, level=1), 3) if isinstance(ic_l.index, pd.MultiIndex) and gval in ic_l.index.get_level_values(1) else {"mean": np.nan, "t": np.nan}
                grid.append({"family": col, "group": gval, "h": h, **st, "late_mean": sl["mean"], "late_t": sl["t"]})
    G = pd.DataFrame(grid)
    G["p"] = 2 * norm.sf(G["t"].abs())
    nonyear = G["family"] != "year"
    G.loc[nonyear, "q_bh"] = bh(G.loc[nonyear, "p"].values)
    G["verdict"] = [verdict({"mean": m, "t": t, "mde": e}, hh) for m, t, e, hh in zip(G["mean"], G["t"], G["mde"], G["h"])]
    G.to_csv(OUT / "subgroups.csv", index=False)
    for fam, gg in G.groupby("family", sort=False):
        print(f"\n  [{fam}]  IC per horizon: mean (t)   * = |t| >= 3, late window in braces")
        piv = gg.pivot(index="group", columns="h", values="mean")
        tv = gg.pivot(index="group", columns="h", values="t")
        lt = gg.pivot(index="group", columns="h", values="late_mean")
        for gval in piv.index:
            cells = []
            for h in H:
                star = "*" if abs(tv.loc[gval, h]) >= 3 else " "
                late = f" {{{lt.loc[gval, h]:+.3f}}}" if abs(tv.loc[gval, h]) >= 3 and fam != "year" else ""
                cells.append(f"{h:>2}d {piv.loc[gval, h]:+.4f} ({tv.loc[gval, h]:+.1f}){star}{late}")
            print(f"    {str(gval):<26} " + "   ".join(cells))
    ng = int(nonyear.sum())
    print(f"\n  exploratory cells (excluding years): {ng}; with |t| >= 3: {int((G.loc[nonyear, 't'].abs() >= 3).sum())}; "
          f"BH q <= 0.05: {int((G['q_bh'] <= 0.05).sum())}; expected false |t| >= 3 by chance: {ng * 0.0027:.1f}")

    # ---------------------------------------------------------------- H5 change in P/E
    print("\n" + "=" * 110)
    print("H5. CHANGE IN P/E over the same window as the horizon (k = h). POSITIVE = P/E falling (getting cheaper) "
          "was followed by beating the market")
    print("=" * 110)
    crow = []
    for k in H:
        p[f"pe_contr_{k}"] = -p[f"dlogpe_{k}"]
        p[f"px_part_{k}"] = -p[f"dlogm_{k}"]
        p[f"pe_contr_resid_{k}"] = resid_rank(p, f"pe_contr_{k}", [f"ret_{k}"])
    for h in H:
        print(f"\n-- window and horizon {HNAME[h]}   (realistic edge: IC {ref_ic(h):.4f})")
        y = f"xfwd_{h}"
        d, l = window(p, h, "disc"), window(p, h, "late")
        for sig, lab in ((f"pe_contr_{h}", f"H5a P/E fell over the last {h} sessions"),
                         (f"px_part_{h}", "H5b ...its price part (price fell)"),
                         (f"dlogni_{h}", "H5c ...its earnings part (earnings rose)"),
                         (f"pe_contr_resid_{h}", "H5d P/E change beyond the price move [PRIMARY; FLAWED, see H5x]"),
                         (f"dep_{h}", "H5e E/P change, all names"),
                         (f"dep_earn_{h}", "H5f ...earnings part, all names"),
                         (f"dep_px_{h}", "H5g ...price part, all names")):
            dd = d
            st = test_line("H5", lab, ic_by(dd, sig, y)[0], ic_by(l, sig, y)[0], h)
            crow.append({"h": h, "signal": lab, **st})
        # how often does the earnings part move at all inside the window?
        nz = (d[f"dlogni_{h}"].abs() > 1e-9).mean()
        print(f"  {'':<58} earnings part nonzero on {nz:.0%} of rows (a new quarter arrived inside the window)")
        # among rows where a new quarter arrived, does the earnings part predict?
        dn = d[d[f"dlogni_{h}"].abs() > 1e-9]
        ln = l[l[f"dlogni_{h}"].abs() > 1e-9]
        test_line("H5", "H5c' earnings part, only rows with a new quarter", ic_by(dn, f"dlogni_{h}", y)[0],
                  ic_by(ln, f"dlogni_{h}", y)[0], h)
    print("\n  H5x (post-hoc diagnostic): where does H5d come from, and the clean beyond-the-price test")
    for h in H:
        y = f"xfwd_{h}"
        d, l = window(p, h, "disc"), window(p, h, "late")
        nf = d[f"dlogni_{h}"].abs() <= 1e-9
        test_line("H5x", f"H5x-a H5d on rows with NO new quarter ({h}d; P/E change = price change)",
                  ic_by(d[nf], f"pe_contr_resid_{h}", y)[0], None, h, show_verdict=False)
        fd, fl = d[~nf].copy(), l[l[f"dlogni_{h}"].abs() > 1e-9].copy()
        fd["eres"] = resid_rank(fd, f"dlogni_{h}", [f"ret_{h}"])
        fl["eres"] = resid_rank(fl, f"dlogni_{h}", [f"ret_{h}"]) if len(fl) else np.nan
        st = test_line("H5x", f"H5x earnings part net of the window's return, rows with a new quarter ({h}d)",
                       ic_by(fd, "eres", y, min_n=10)[0], ic_by(fl, "eres", y, min_n=10)[0], h)
        crow.append({"h": h, "signal": "H5x earnings part net of return (new-quarter rows)", **st})
    pd.DataFrame(crow).to_csv(OUT / "change_ic.csv", index=False)
    # full window x horizon grid for the P/E-contraction signal (appendix)
    print("\n  Appendix: H5d (FLAWED residual, keeps the reversal) over window k (rows) vs horizon h (columns), DISCOVERY IC (t)")
    for k in H:
        cells = []
        for h in H:
            d = window(p, h, "disc")
            st = bstats(ic_by(d, f"pe_contr_resid_{k}", f"xfwd_{h}")[0], 6)
            cells.append(f"{h:>2}d {st['mean']:+.4f} ({st['t']:+.1f})")
        print(f"    k={k:>2} beyond-price part  " + "   ".join(cells))

    # ---------------------------------------------------------------- H6 incremental
    print("\n" + "=" * 110)
    print("H6. Does E/P add anything once other well-known characteristics are accounted for? (same rows for raw)")
    print("=" * 110)
    C1 = ["ln_mcap", "beta", "vol_63", "mom_12_1", "ret_21"]
    C2 = C1 + ["bm", "sp", "fcfp"]
    C3 = C2 + ["roe", "gpa", "fcf_margin"]
    C4 = C3 + ["rev_g"]
    for lab, cs in (("C1 style (size, beta, vol, momentum, 1m return)", C1), ("C2 C1 + other value ratios", C2),
                    ("C3 C2 + quality (ROE, GP/A, FCF margin)", C3), ("C4 C3 + revenue growth", C4)):
        p[f"ep_{lab[:2]}"] = resid_rank(p, "ep", cs)
    for h in H:
        print(f"\n-- horizon {HNAME[h]}   (realistic edge: IC {ref_ic(h):.4f})")
        y = f"xfwd_{h}"
        d, l = window(p, h, "disc"), window(p, h, "late")
        for lab, cs in (("C1 style (size, beta, vol, momentum, 1m return)", C1), ("C2 C1 + other value ratios", C2),
                        ("C3 C2 + quality (ROE, GP/A, FCF margin)", C3), ("C4 C3 + revenue growth", C4)):
            same = d.dropna(subset=["ep", *cs])
            same_l = l.dropna(subset=["ep", *cs])
            test_line("H6", f"H6 raw E/P on the {lab[:2]} rows", ic_by(same, "ep", y)[0], None, h, show_verdict=False)
            test_line("H6", f"H6 E/P after {lab}", ic_by(same, f"ep_{lab[:2]}", y)[0],
                      ic_by(same_l, f"ep_{lab[:2]}", y)[0], h)

    # ---------------------------------------------------------------- representative names
    print("\n" + "=" * 110)
    print("EXAMPLES. Cheapest and dearest profitable names on three dates, and what happened next (63d excess)")
    print("=" * 110)
    for dt in ("2018-06-29", "2021-06-30", "2024-06-28"):
        x = p[(p["date"] == pd.Timestamp(dt)) & (p["ep"] > 0)].dropna(subset=["xfwd_63"])
        x = x.assign(pe=1 / x["ep"]).sort_values("pe")
        lo, hi = x.head(8), x.tail(8)
        print(f"  {dt}: cheapest fifth mean 63d excess {100 * x.head(len(x) // 5)['xfwd_63'].mean():+.1f}%, "
              f"dearest fifth {100 * x.tail(len(x) // 5)['xfwd_63'].mean():+.1f}%")
        print("    lowest P/E:  " + ", ".join(f"{r.sec_id} {r.pe:.1f} ({100 * r.xfwd_63:+.0f}%)" for r in lo.itertuples()))
        print("    highest P/E: " + ", ".join(f"{r.sec_id} {r.pe:.0f} ({100 * r.xfwd_63:+.0f}%)" for r in hi.itertuples()))

    S = pd.DataFrame(ROWS)
    S.to_csv(OUT / "ic_summary.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT / "peer_minus_raw.csv", index=False)
    print(f"\nwrote {OUT}/ic_summary.csv ({len(S)} lines), subgroups.csv, pe_buckets.csv, spreads.csv, change_ic.csv")


if __name__ == "__main__":
    main()
