"""Forward P/E, PEG, "does the company hit its numbers", and does P/E matter at earnings time? (2026-12-18)

    .venv/bin/python research/pe_forward_history_2026-12-18/03_forward_tests.py > research/pe_forward_history_2026-12-18/03_results.txt

Everything below this header (hypotheses, signals, windows, verdict rules) was written BEFORE the first run.

Questions (user, 2026-12-18)
  * Rerun with FORWARD P/E (built on what analysts expect the company to earn) and PEG (P/E divided by growth).
  * For forward P/E, account for whether the company actually meets its targets, and whether the market prices
    that accordingly.
  * Hypothesis: these numbers matter quarter to quarter, as earnings reports come out, and much less day to day.

Data: Data/research/pe_study/events_v1.parquet (02_build_events.py): one row per earnings release of a top-1,000
stock, 2017-01..2026-04, with every signal measured at the close of the session BEFORE the release date, and
Data/research/pe_study/daily_panel_v1.parquet (the 2026-12-17 P/E study panel) for daily tests.

Signals (positive = cheap, so a positive IC means cheap stocks did better)
  ep        trailing GAAP E/P (SEC filings): TTM net income / market cap
  ep_st     trailing STREET E/P: the last four reported (Yahoo, analyst-basis) EPS / price
  ep_fwd    FORWARD E/P: three reported quarters + the consensus estimate for the quarter about to be reported.
            This is the only point-in-time consensus available for free; the usual "next-12-months" consensus
            history is paid (I/B/E/S, FactSet). It is one quarter more forward than trailing, no more.
  ep_fwd4   4 x the pending quarter's consensus / price (purely forward, but seasonal)
  ipeg_fwd  1 / forward PEG = 100 x consensus growth of the pending quarter vs the same quarter a year ago x
            ep_fwd; defined when growth > 0 and forward earnings > 0. High = cheap for its growth.
  ipeg_gaap 1 / trailing PEG = 100 x (TTM GAAP net income growth vs a year earlier) x ep; growth > 0, ep > 0
  ep_oracle IMPOSSIBLE (look-ahead by design, a ceiling): the realised street EPS of this and the next three
            quarters / price. "What if you knew next year's earnings exactly?"
  P/E-defined versions keep positive earnings only (what people quote); "all names" ranks losses as dearest.
Outcomes (excess = minus the equal-weighted universe over the same sessions)
  x_ann   announcement window: pre-release close -> close one session after the first reaction (2-3 sessions)
  x_post  post-report quarter: that close -> 60 sessions later (decision AFTER the release)
  x_q     the full quarter: pre-release close -> 63 sessions later (announcement included)

Method: rank IC within the cohort of companies reporting in the same calendar week (>= 20 events), mean over
weeks; block bootstrap over weeks (3-month blocks for x_ann, 6-month for the 60/63-session windows; 2,000 draws,
seed 7; pestats.bstats). Paired differences (forward minus trailing) use identical events.
Windows: DISCOVERY = releases 2017-01..2024 with the outcome window ending by 2024-12-31. LATE = releases 2025-01..
whose window ends by 2026-04-30 (a replication check; not clean, the P/E study saw 2025-26 trailing results).
GAAP E/P rows with a flagged share scale or E/P outside [-3, 1] are set to missing (2026-12-17 amendment rule).

Pre-registered hypotheses (H0 = no relation)
  F1  forward E/P (P/E-defined) vs x_ann, x_post, x_q. PRIMARY forward-P/E verdict. Also all-names, ep_fwd4.
  F2  trailing GAAP and street E/P on the same events, and the paired difference forward - trailing street
      ("does looking forward help?").
  F3  PEG: ipeg_fwd and ipeg_gaap vs the same outcomes; on the daily panel, ipeg_gaap vs 1/5/21/63-session
      excess returns (the P/E study's horizons), compared with E/P on the same rows.
  F4  "Does it hit its numbers" (point-in-time): forward E/P IC among companies that met or beat consensus in all
      four previous quarters vs those that missed at least once; the difference.
  F5  "Priced accordingly" (descriptive, uses the outcome of the report): announcement-window excess return by
      forward-P/E tercile (within the week) x beat / meet / miss. Contrasts: the miss penalty of expensive vs
      cheap stocks, and the beat reward (Skinner & Sloan 2002 report an asymmetric punishment of growth stocks
      on misses). Also how often each tercile meets consensus, and expected vs realised growth.
  F6  The ceiling (look-ahead): ep_oracle vs x_q and x_post, and how well consensus forward E/P anticipates it.
  F7  After the release (decision at the close after the reaction): street E/P including the new quarter, and
      the surprise (reported - consensus) / price, vs x_post. The surprise is the known post-earnings drift
      (Bernard & Thomas 1989), a positive control.
  T1  The user's timing hypothesis, on the daily panel (DISCOVERY): GAAP E/P's next-day cheapest-minus-dearest
      quintile return and IC on report days (the next-day return contains the release) vs all other days,
      per day. If P/E information is released at earnings, report days should carry a larger, positive spread.
Exploratory (labelled): year-by-year F1/F2 ICs; survivorship check (trailing GAAP IC on all releases vs only
those with a consensus); short-term-reversal check (ep_fwd residualised on 1-month and 12-1 momentum).

Verdict rules (as in the 2026-12-17 study)
  WORKS |t| >= 3; HINT 2..3; DOESN'T WORK |t| < 2 and the detectable effect (2.8 x SE) <= a realistic edge;
  else CAN'T TELL YET with how much more data it needs. Realistic edge: IC 0.03 for x_ann (a month's worth of a
  quality-sized signal arriving at the report, the user's hypothesis), 0.03 x sqrt(60/21) = 0.051 for x_post
  and 0.052 for x_q; daily tests use the P/E study's sqrt-horizon scale. For F5 contrasts and T1 spreads the
  bootstrap t is reported with the same t thresholds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "pe_study_2026-12-17"))
from pestats import HURDLE_T, bstats, ic_by, ref_ic, resid_rank  # noqa: E402

PE = REPO / "Data" / "research" / "pe_study"
OUT = HERE / "outputs"
DISC_END, LATE_START, DATA_END = pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-02"), pd.Timestamp("2026-04-30")
OUTCOMES = {"x_ann": ("ann_end_session", 3, 0.03), "x_post": ("post_end_session", 6, 0.03 * np.sqrt(60 / 21)),
            "x_q": ("q_end_session", 6, ref_ic(63))}
ROWS: list[dict] = []


def verdict(st: dict, ref: float) -> str:
    t, mde = st["t"], st["mde"]
    if not np.isfinite(t):
        return "n/a"
    if abs(t) >= HURDLE_T:
        return "WORKS (cheap better)" if st["mean"] > 0 else "WORKS, REVERSED (cheap worse)"
    if abs(t) >= 2:
        return "HINT, not proven" + (" (cheap worse)" if st["mean"] < 0 else " (cheap better)")
    if mde <= ref:
        return "DOESN'T WORK (test could see a realistic edge)"
    return f"CAN'T TELL YET (needs ~{(mde / ref) ** 2:.1f}x the data)"


def window(ev: pd.DataFrame, y: str, which: str) -> pd.DataFrame:
    end_col = OUTCOMES[y][0]
    if which == "disc":
        m = (ev["pre_session"] < LATE_START) & (ev[end_col] <= DISC_END)
    else:
        m = (ev["pre_session"] >= LATE_START) & (ev[end_col] <= DATA_END)
    return ev[m & ev[y].notna()]


def weekly_ic(d: pd.DataFrame, x: str, y: str) -> pd.Series:
    ic, _ = ic_by(d, x, y, ("wk",), min_n=20)
    return ic


def line(name: str, st: dict, extra: str = "") -> str:
    return (f"  {name:<46} {st['mean']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}]  t {st['t']:+5.1f}  "
            f"MDE {st['mde']:.4f}  pos {st['pos']:.0%}  weeks {st['n']}{extra}")


def test(ev: pd.DataFrame, x: str, y: str, label: str, fam: str, rows_mask=None, show_late=True) -> dict:
    blk, ref = OUTCOMES[y][1], OUTCOMES[y][2]
    out = {}
    for which in ("disc", "late"):
        d = window(ev, y, which)
        if rows_mask is not None:
            d = d[rows_mask.reindex(d.index).fillna(False).astype(bool)]
        d = d.dropna(subset=[x])
        st = bstats(weekly_ic(d, x, y), blk if which == "disc" else 3)
        st["events"] = len(d)
        out[which] = st
    v = verdict(out["disc"], ref)
    late = out["late"]
    lt = f"  | LATE {late['mean']:+.4f} (t {late['t']:+.1f}, {late['events']} ev)" if show_late and np.isfinite(late["mean"]) else ""
    print(line(f"{label} -> {y}", out["disc"], f"  ev {out['disc']['events']}") + lt)
    print(f"  {'':<46} -> {v}")
    ROWS.append({"family": fam, "signal": label, "outcome": y, **{f"disc_{k}": v_ for k, v_ in out["disc"].items()},
                 **{f"late_{k}": v_ for k, v_ in late.items()}, "verdict": v})
    return out


def paired(ev: pd.DataFrame, a: str, b: str, y: str, label: str, mask=None) -> None:
    d = window(ev, y, "disc").dropna(subset=[a, b])
    if mask is not None:
        d = d[mask.reindex(d.index).fillna(False).astype(bool)]
    diff = (weekly_ic(d, a, y) - weekly_ic(d, b, y)).dropna()
    st = bstats(diff, OUTCOMES[y][1])
    word = ("forward BETTER" if st["mean"] > 0 else "forward WORSE") if abs(st["t"]) >= HURDLE_T else (
        "hint" if abs(st["t"]) >= 2 else "no reliable difference")
    print(line(f"{label} [{y}]", st, f"  ev {len(d)}") + f"  -> {word}")
    ROWS.append({"family": "F2 paired", "signal": label, "outcome": y, **{f"disc_{k}": v for k, v in st.items()},
                 "verdict": word})


def prep_events() -> pd.DataFrame:
    ev = pd.read_parquet(PE / "events_v1.parquet")
    bad = ev["scale_flag"].fillna(False).astype(bool) | (ev["ep"] > 1) | (ev["ep"] < -3)
    print(f"events {len(ev):,}; GAAP E/P set missing on {bad.mean():.2%} (share-scale flag or outside [-3, 1])")
    ev.loc[bad, "ep"] = np.nan
    ev["wk"] = ev["pre_session"].dt.to_period("W-SUN").dt.start_time
    ev["date"] = ev["wk"]                                       # resid_rank groups by "date"
    pos = lambda c: ev[c].where(ev[c] > 0)                       # noqa: E731
    ev["ep_pos"], ev["ep_st_pos"], ev["ep_fwd_pos"], ev["ep_fwd4_pos"] = pos("ep"), pos("ep_st"), pos("ep_fwd"), pos("ep_fwd4")
    ev["ipeg_gaap"] = (100 * ev["g_gaap"] * ev["ep"]).where((ev["g_gaap"] > 0) & (ev["ep"] > 0))
    ev["g_real"] = (ev["reported_eps"] / ev["A4"] - 1).where((ev["A4"] > 0) & ev["reported_eps"].notna())
    return ev.sort_values(["wk", "sec_id"], kind="mergesort").reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = prep_events()
    d0 = window(ev, "x_ann", "disc")
    wk = d0.groupby("wk").size()
    print(f"size check (DISCOVERY, x_ann): {len(d0):,} events in {len(wk)} weeks, {int((wk >= 20).sum())} weeks with >= 20 "
          f"reports ({(d0['wk'].map(wk) >= 20).mean():.0%} of events); forward E/P known on {d0['ep_fwd'].notna().mean():.0%}, "
          f"positive on {(d0['ep_fwd'] > 0).mean():.0%}")
    print(f"  rank corr within week (mean): street vs GAAP trailing {weekly_ic(d0.dropna(subset=['ep']), 'ep_st', 'ep').mean():.3f}; "
          f"forward vs street trailing {weekly_ic(d0, 'ep_fwd', 'ep_st').mean():.3f}; forward vs oracle "
          f"{weekly_ic(d0, 'ep_fwd', 'ep_oracle').mean():.3f}; trailing street vs oracle {weekly_ic(d0, 'ep_st', 'ep_oracle').mean():.3f}")

    print("\n== F1 Forward P/E (consensus) ==")
    for y in OUTCOMES:
        test(ev, "ep_fwd_pos", y, "F1 forward E/P (P/E-defined) [PRIMARY]", "F1")
    for y in OUTCOMES:
        test(ev, "ep_fwd", y, "F1 forward E/P (all names)", "F1")
        test(ev, "ep_fwd4_pos", y, "F1 4 x next-quarter consensus (defined)", "F1")

    print("\n== F2 Trailing on the same events, and forward minus trailing ==")
    for y in OUTCOMES:
        test(ev, "ep_pos", y, "F2 trailing GAAP E/P (P/E-defined)", "F2")
        test(ev, "ep_st_pos", y, "F2 trailing street E/P (P/E-defined)", "F2")
        test(ev, "ep", y, "F2 trailing GAAP E/P (all names)", "F2")
    for y in OUTCOMES:
        paired(ev, "ep_fwd_pos", "ep_st_pos", y, "F2 forward - trailing street (same events)")
        paired(ev, "ep_fwd_pos", "ep_pos", y, "F2 forward - trailing GAAP (same events)")

    print("\n== F3 PEG ==")
    for y in OUTCOMES:
        test(ev, "ipeg_fwd", y, "F3 1/forward PEG (growth>0, fwd E>0)", "F3")
        test(ev, "ipeg_gaap", y, "F3 1/trailing GAAP PEG (growth>0, E>0)", "F3")
        test(ev, "g_exp", y, "F3 consensus growth alone (exploratory)", "F3 expl")
    for y in OUTCOMES:
        m = ev["ipeg_fwd"].notna()
        paired(ev, "ipeg_fwd", "ep_fwd_pos", y, "F3 1/fwd PEG - fwd E/P (PEG rows)", mask=m)
    daily_peg()

    print("\n== F4 Does it hit its numbers? (track record known before the release) ==")
    rel = ev["meet_beat_prior4"] == 4
    unrel = ev["meet_beat_prior4"] <= 3
    print(f"  met/beat all 4 prior quarters: {rel.mean():.0%} of events; missed >= 1: {unrel.mean():.0%}")
    for y in OUTCOMES:
        a = test(ev, "ep_fwd_pos", y, "F4 forward E/P | met/beat all 4 prior", "F4", rows_mask=rel)
        b = test(ev, "ep_fwd_pos", y, "F4 forward E/P | missed >= 1 of 4 prior", "F4", rows_mask=unrel)
        dd = window(ev, y, "disc").dropna(subset=["ep_fwd_pos"])
        ia = weekly_ic(dd[rel.reindex(dd.index)], "ep_fwd_pos", y)
        ib = weekly_ic(dd[unrel.reindex(dd.index)], "ep_fwd_pos", y)
        st = bstats((ia - ib).dropna(), OUTCOMES[y][1])
        print(line(f"F4 difference reliable - unreliable [{y}]", st))
        ROWS.append({"family": "F4 diff", "signal": "reliable - unreliable", "outcome": y,
                     **{f"disc_{k}": v for k, v in st.items()}})

    priced_accordingly(ev)

    print("\n== F6 The ceiling: perfect knowledge of the next four quarters (LOOK-AHEAD, not tradable) ==")
    for y in ("x_q", "x_post", "x_ann"):
        test(ev, "ep_oracle", y, "F6 oracle E/P (realised next 4 quarters)", "F6")
    test(ev, "ep_fwd_pos", "x_q", "F6 same rows: forward E/P", "F6", rows_mask=ev["ep_oracle"].notna())

    print("\n== F7 After the release (decision at the close after the reaction) ==")
    test(ev, "surprise", "x_post", "F7 surprise / price (positive control)", "F7")
    test(ev, "ep_st_post", "x_post", "F7 street E/P incl. the new quarter", "F7")
    test(ev, "x_ann", "x_post", "F7 the reaction itself (exploratory)", "F7 expl")
    m = ev[["surprise", "ep_st_post", "x_ann"]].notna().all(axis=1)
    e2 = ev[m].copy()
    e2["ep_post_res"] = resid_rank(e2, "ep_st_post", ["surprise", "x_ann"])
    test(e2, "ep_post_res", "x_post", "F7 E/P after surprise + reaction (resid.)", "F7")

    exploratory(ev)
    timing_t1()
    pd.DataFrame(ROWS).to_csv(OUT / "forward_tests.csv", index=False)
    print(f"\nwrote {OUT / 'forward_tests.csv'}")


def priced_accordingly(ev: pd.DataFrame) -> None:
    print("\n== F5 Priced accordingly? Announcement reaction by forward-P/E tercile x beat/meet/miss (DISCOVERY) ==")
    d = window(ev, "x_ann", "disc").dropna(subset=["ep_fwd_pos", "beat"]).copy()
    d = d[d.groupby("wk")["ep_fwd_pos"].transform("size") >= 20]
    pct = d.groupby("wk")["ep_fwd_pos"].rank(pct=True)
    d["terc"] = np.select([pct > 2 / 3, pct > 1 / 3], ["cheap (low P/E)", "middle"], "expensive (high P/E)")
    d["res"] = d["beat"].map({1.0: "beat", 0.0: "meet", -1.0: "miss"})
    tab = []
    for t in ("cheap (low P/E)", "middle", "expensive (high P/E)"):
        g = d[d["terc"] == t]
        share = g["res"].value_counts(normalize=True)
        cells = []
        for r in ("beat", "meet", "miss"):
            s = g[g["res"] == r].groupby("wk")["x_ann"].mean()
            st = bstats(s, 3)
            cells.append(f"{r} {st['mean']:+.2%} (t {st['t']:+.1f}, {share.get(r, 0):.0%})")
            tab.append({"tercile": t, "result": r, "mean_x_ann": st["mean"], "lo": st["lo"], "hi": st["hi"],
                        "t": st["t"], "share": share.get(r, 0), "n": int((g["res"] == r).sum())})
        gx, gr = g["g_exp"].median(), g["g_real"].median()
        print(f"  {t:<22} " + "  ".join(cells) + f"  | median growth expected {gx:+.0%}, realised {gr:+.0%}")
    pd.DataFrame(tab).to_csv(OUT / "priced_accordingly.csv", index=False)
    m = d.groupby(["wk", "terc", "res"])["x_ann"].mean().unstack(["terc", "res"])
    for r in ("miss", "beat"):
        c = (m[("expensive (high P/E)", r)] - m[("cheap (low P/E)", r)]).dropna()
        st = bstats(c, 3)
        print(line(f"F5 {r}: expensive minus cheap reaction", st))
        ROWS.append({"family": "F5", "signal": f"{r}: expensive - cheap", "outcome": "x_ann",
                     **{f"disc_{k}": v for k, v in st.items()}})
    for t in ("cheap (low P/E)", "expensive (high P/E)"):
        c = (m[(t, "beat")] - m[(t, "miss")]).dropna()
        st = bstats(c, 3)
        print(line(f"F5 {t}: beat minus miss", st))
    # what happens next: post-report drift by tercile x result
    dp = window(ev, "x_post", "disc").dropna(subset=["ep_fwd_pos", "beat"]).copy()
    dp = dp[dp.groupby("wk")["ep_fwd_pos"].transform("size") >= 20]
    pct = dp.groupby("wk")["ep_fwd_pos"].rank(pct=True)
    dp["terc"] = np.select([pct > 2 / 3, pct > 1 / 3], ["cheap", "middle"], "expensive")
    dp["res"] = dp["beat"].map({1.0: "beat", 0.0: "meet", -1.0: "miss"})
    print("  next 60 sessions after the reaction (x_post), mean by cell:")
    for t in ("cheap", "middle", "expensive"):
        cells = []
        for r in ("beat", "miss"):
            st = bstats(dp[(dp["terc"] == t) & (dp["res"] == r)].groupby("wk")["x_post"].mean(), 6)
            cells.append(f"{r} {st['mean']:+.2%} (t {st['t']:+.1f})")
        print(f"    {t:<10} " + "  ".join(cells))


def daily_peg() -> None:
    print("\n  -- F3 on the daily panel: 1/trailing GAAP PEG vs E/P on the same rows (DISCOVERY) --")
    p = pd.read_parquet(PE / "daily_panel_v1.parquet",
                        columns=["date", "sec_id", "ep", "scale_flag", "xfwd_1", "xfwd_5", "xfwd_21", "xfwd_63"])
    g = pd.read_parquet(PE / "daily_growth_v1.parquet")
    p = p.merge(g, on=["date", "sec_id"], how="left")
    ok = ~p["scale_flag"].fillna(False).astype(bool) & (p["ep"] > 0) & (p["ep"] <= 1) & (p["g_gaap"] > 0)
    p = p[ok].copy()
    p["ipeg"] = 100 * p["g_gaap"] * p["ep"]
    print(f"  rows with E>0 and growth>0: {len(p):,} ({p.groupby('date').size().median():.0f} names a day)")
    cal = np.sort(p["date"].unique())
    for h in (1, 5, 21, 63):
        last_ok = cal[np.searchsorted(cal, DISC_END.to_datetime64(), side="right") - 1 - h]
        d = p[p["date"] <= last_ok]
        for x, lab in (("ipeg", "1/trailing PEG"), ("ep", "E/P same rows")):
            ic, _ = ic_by(d, x, f"xfwd_{h}", ("date",), 30)
            st = bstats(ic, 6)
            v = verdict(st, ref_ic(h))
            print(line(f"F3d {lab} -> {h}d", st) + f"  -> {v}")
            ROWS.append({"family": "F3 daily", "signal": lab, "outcome": f"xfwd_{h}",
                         **{f"disc_{k}": v_ for k, v_ in st.items()}, "verdict": v})
        a, _ = ic_by(d, "ipeg", f"xfwd_{h}", ("date",), 30)
        b, _ = ic_by(d, "ep", f"xfwd_{h}", ("date",), 30)
        st = bstats((a - b).dropna(), 6)
        print(line(f"F3d PEG minus E/P -> {h}d", st))


def exploratory(ev: pd.DataFrame) -> None:
    print("\n== Exploratory ==")
    print("  year by year, IC vs the announcement window x_ann (1-month blocks) and vs x_q:")
    for x in ("ep_fwd_pos", "ep_st_pos", "ep_pos"):
        cells = []
        for yv in range(2017, 2027):
            for y in ("x_ann", "x_q"):
                end = OUTCOMES[y][0]
                d = ev[(ev["pre_session"].dt.year == yv) & (ev[end] <= DATA_END)].dropna(subset=[x, y])
                if len(d) < 200:
                    continue
                st = bstats(weekly_ic(d, x, y), 1)
                cells.append(f"{yv}{'a' if y == 'x_ann' else 'q'} {st['mean']:+.3f}")
        print(f"    {x:<11} " + "  ".join(cells))
    print("  survivorship: trailing GAAP E/P (P/E-defined) on ALL releases vs only those with a consensus:")
    has = ev["eps_estimate"].notna()
    for y in ("x_ann", "x_q"):
        test(ev, "ep_pos", y, "expl GAAP E/P, all releases", "expl", show_late=False)
        test(ev, "ep_pos", y, "expl GAAP E/P, releases with consensus", "expl", rows_mask=has, show_late=False)
        test(ev, "ep_pos", y, "expl GAAP E/P, releases WITHOUT consensus", "expl", rows_mask=~has, show_late=False)
    print("  short-term reversal check: forward E/P residualised on 1-month return and 12-1 momentum:")
    e = ev.dropna(subset=["ep_fwd_pos", "ret_21", "mom_12_1"]).copy()
    e["ep_fwd_res"] = resid_rank(e, "ep_fwd_pos", ["ret_21", "mom_12_1"])
    for y in OUTCOMES:
        test(e, "ep_fwd_res", y, "expl forward E/P net of momentum", "expl", show_late=False)


def timing_t1() -> None:
    print("\n== T1 Does P/E pay on report days rather than ordinary days? (daily panel, DISCOVERY) ==")
    ev = pd.read_parquet(PE / "events_v1.parquet", columns=["sec_id", "react_i"])
    p = pd.read_parquet(PE / "daily_panel_v1.parquet", columns=["date", "sec_id", "ep", "scale_flag", "xfwd_1"])
    cal = pd.read_parquet(REPO / "Data" / "research" / "fundamentals" / "px_adj.parquet", columns=["SPY"]).loc[:DATA_END]
    cal = cal["SPY"].dropna().index
    ev = ev[(ev["react_i"] >= 1) & (ev["react_i"] < len(cal))]
    rep = pd.DataFrame({"sec_id": ev["sec_id"].values, "date": cal[ev["react_i"].values - 1]}).drop_duplicates()
    rep["report"] = True
    bad = p["scale_flag"].fillna(False).astype(bool) | (p["ep"] > 1) | (p["ep"] < -3)
    p = p[~bad & p["ep"].notna() & p["xfwd_1"].notna()]
    p = p[p["date"] < cal[cal.searchsorted(DISC_END, side="right") - 1]]
    p = p.merge(rep, on=["sec_id", "date"], how="left")
    p["report"] = p["report"].eq(True)
    print(f"  rows {len(p):,}; report-day rows {p['report'].mean():.2%} (next-day return contains a release)")
    for lab, sig in (("all names", "ep"), ("P/E-defined", "ep_pos")):
        q = p.copy()
        if sig == "ep_pos":
            q = q[q["ep"] > 0]
        pct = q.groupby("date")["ep"].rank(pct=True)          # rank among ALL names that day
        q["pct"] = pct
        q["wk"] = q["date"].dt.to_period("W-SUN").dt.start_time
        q["qq"] = np.clip(np.ceil(pct * 5) - 1, 0, 4)
        res = {}
        for kind, sub in (("report days", q[q["report"]]), ("other days", q[~q["report"]])):
            m = sub.groupby(["wk", "qq"])["xfwd_1"].mean().unstack()
            spread = (m[4.0] - m[0.0]).dropna()
            st = bstats(spread, 3)
            ic, _ = ic_by(sub.assign(date=sub["wk"]), "pct", "xfwd_1", ("date",), 20)
            sti = bstats(ic, 3)
            res[kind] = (st, sti, spread)
            print(f"  {lab:<12} {kind:<12} cheapest-minus-dearest next-day {st['mean']:+.3%} (t {st['t']:+.1f}, MDE "
                  f"{st['mde']:.3%})  pooled weekly IC {sti['mean']:+.4f} (t {sti['t']:+.1f}, MDE {sti['mde']:.4f})")
            ROWS.append({"family": "T1", "signal": f"{lab} {kind}", "outcome": "xfwd_1 spread",
                         **{f"disc_{k}": v for k, v in st.items()}})
        dd = (res["report days"][2] - res["other days"][2]).dropna()
        st = bstats(dd, 3)
        print(f"  {lab:<12} report minus other days: {st['mean']:+.3%} per day (t {st['t']:+.1f}, MDE {st['mde']:.3%})")


if __name__ == "__main__":
    main()
