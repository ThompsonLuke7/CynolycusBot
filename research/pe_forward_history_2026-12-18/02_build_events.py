"""Earnings-event table for the forward-P/E and PEG tests (2026-12-18).

    .venv/bin/python research/pe_forward_history_2026-12-18/02_build_events.py > research/pe_forward_history_2026-12-18/02_build_log.txt

One row per (earnings release, security in the top-1,000 universe on the session before the release),
2016-06..2026-04. Plus a daily file with the trailing GAAP earnings growth (for PEG on the daily panel).

Inputs (all read-only)
  Data/research/pe_study/daily_panel_v1.parquet   universe, GAAP E/P, 1-day returns (P/E study 2026-12-17)
  Data/research/fundamentals/px_{adj,raw}.parquet  session x sec_id closes
  Data/research/fundamentals/pit_security_cik_map.parquet  security -> SEC filer, symbol, life span
  Data/raw/sec_submissions/ + Data/raw/sec_submissions_files/  EDGAR filing lists (8-K item 2.02 = results of
      operations, i.e. the earnings release; acceptance time to the second). Survivor-free: delisted filers are in.
  signals/news/data/processed/yahoo_earnings_events.parquet  Yahoo calendar: stated report time, consensus EPS
      estimate and reported (street) EPS per quarter. Survivor-shaped (delisted names partly missing).
  SEC facts via signals.fundamentals.pit_features.quarterly_all (trailing GAAP net income, first reported)
Outputs
  Data/research/pe_study/events_v1.parquet
  Data/research/pe_study/daily_growth_v1.parquet   (date, sec_id, g_gaap): TTM net income vs the TTM a year
      earlier, both as visible strictly before the session

Time rules
  * Release time = the EARLIEST of the 8-K acceptance time and Yahoo's stated report time (BMO/AMC/TAS); a
    Yahoo row with no stated time (TNS) counts as midnight of its report date. Earliest = never too late.
  * pre_session = the last session whose DATE is before the release date: always the prior day's close, even for
    an after-close release, so no decision ever sees the reaction. Every signal is measured at its close.
  * reaction session = the first session whose 16:00 close is after the release; ann_end = the session after it.
    Announcement return: pre_session close -> ann_end close (2-3 sessions). Post-report return: ann_end close ->
    60 sessions later. Quarter return: pre_session close -> 63 sessions later. Delisted names are held at their
    last close. Excess = minus the equal-weighted universe return over the same sessions (from the panel's
    1-day returns). A window that would end after DATA_END is left empty.
  * Street EPS (Yahoo): A1..A4 = reported EPS of the four previous reports (each 50..140 days apart, the oldest
    within 400 days); EST = consensus for the quarter about to be reported. Yahoo stores the FINAL consensus
    (just before the release), which is what a trader knew at pre_session up to same-day revisions. The NEXT
    quarter's consensus is never used: its stored value is only final ~90 days later (revisions = look-ahead).
  * Yahoo EPS is on today's share basis (split-adjusted to the fetch, 2026-12-02), so the price it is divided by
    is the raw close divided by every later split detected in the price files (raw vs adjusted ratio jump > 25%).
    Splits after DATA_END are invisible here. Such a split makes Yahoo EPS too SMALL for the price, so a security
    whose median street/GAAP E/P ratio is below 0.6 is flagged and its street measures set to NaN (this also
    catches a few GAAP errors, e.g. IBKR, where street was right). High ratios are kept: they are real non-GAAP
    adjustments (stock compensation, amortisation) or GAAP profits near zero. Listed in the log.
  * Oracle (impossible, look-ahead by design, a ceiling only): realised street EPS of this and the next three
    reports.
  * Nothing after DATA_END is loaded.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from signals.fundamentals.pit_features import asof_join, quarterly_all  # noqa: E402

PE = REPO / "Data" / "research" / "pe_study"
FDIR = REPO / "Data" / "research" / "fundamentals"
SUB, SUBF = REPO / "Data" / "raw" / "sec_submissions", REPO / "Data" / "raw" / "sec_submissions_files"
YAHOO = REPO / "signals" / "news" / "data" / "processed" / "yahoo_earnings_events.parquet"
OUT, OUT_G = PE / "events_v1.parquet", PE / "daily_growth_v1.parquet"
DATA_END = pd.Timestamp("2026-04-30")
FIRST = pd.Timestamp("2016-01-01")
NY = ZoneInfo("America/New_York")
POST_H, Q_H = 60, 63
PANEL_COLS = ["date", "sec_id", "ep", "ln_mcap", "scale_flag", "sector_etf", "sic", "beta", "vol_63", "ret_21",
              "mom_12_1", "roe", "gpa", "bm", "sp", "fcfp", "fwd_1"]


def cik_map(secs) -> pd.DataFrame:
    cm = pd.read_parquet(FDIR / "pit_security_cik_map.parquet")
    cm = cm[cm["sec_id"].isin(secs)].copy()
    cm.loc[(cm["method"] == "fulltext") & ~cm["valid"].fillna(False).astype(bool), "cik"] = None
    for c in ("first_bar", "last_bar"):
        cm[c] = pd.to_datetime(cm[c], utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    return cm[["sec_id", "symbol", "cik", "first_bar", "last_bar"]]


def filings_8k_202(cik: int) -> pd.DataFrame:
    d = json.load(gzip.open(SUB / f"CIK{cik:010d}.json.gz"))
    parts = [x for x in [pd.DataFrame(d["filings"]["recent"])] if len(x)]
    for f in d["filings"].get("files", []):
        p = SUBF / f"{f['name']}.gz"
        if p.exists():
            x = pd.DataFrame(json.loads(gzip.decompress(p.read_bytes())))
            if len(x):
                parts.append(x)
    if not parts:
        return pd.DataFrame(columns=["cik", "t_8k"])
    cols = ["form", "items", "acceptanceDateTime"]
    r = pd.concat([x.reindex(columns=cols).astype(object) for x in parts], ignore_index=True)
    r = r[(r["form"] == "8-K") & r["items"].fillna("").str.contains(r"\b2\.02\b")]
    if r.empty:
        return r
    acc = pd.to_datetime(r["acceptanceDateTime"], utc=True, format="ISO8601").dt.tz_convert(NY).dt.tz_localize(None)
    out = pd.DataFrame({"cik": cik, "t_8k": acc.values}).drop_duplicates()
    out = out[(out["t_8k"] >= FIRST) & (out["t_8k"] < DATA_END + pd.Timedelta(days=1))].sort_values("t_8k")
    keep, last = [], None                    # one release per 20 days (later 2.02s are follow-ups)
    for t in out["t_8k"]:
        if last is None or (t - last).days >= 20:
            keep.append(t)
            last = t
    return pd.DataFrame({"cik": cik, "t_8k": keep})


def map_by_life(df: pd.DataFrame, cm: pd.DataFrame, key: str, tcol: str) -> pd.DataFrame:
    m = df.merge(cm, on=key, how="inner")
    d = m[tcol].dt.normalize()
    return m[(d >= m["first_bar"] - pd.Timedelta(days=5)) & (d <= m["last_bar"] + pd.Timedelta(days=5))]


def split_factor_after(adj: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Product of the split ratios on days strictly after each session (raw / that = today's share basis)."""
    a, r = adj.ffill(), raw.ffill()
    rr = (r / r.shift(1)) / (a / a.shift(1))
    is_split = (rr < 0.8) | (rr > 1.25)
    ls = np.log(1 / rr).where(is_split, 0.0).fillna(0.0)
    after = ls.sum() - ls.cumsum()
    return np.exp(after), is_split


def street_block(y: pd.DataFrame) -> pd.DataFrame:
    """Per Yahoo row (sorted by security, date): the four previous actuals, spacing checks, the next three."""
    y = y.sort_values(["sec_id", "report_date"], kind="mergesort").reset_index(drop=True)
    g = y.groupby("sec_id", sort=False)
    for k in range(1, 5):
        y[f"A{k}"] = g["reported_eps"].shift(k)
        y[f"E{k}"] = g["eps_estimate"].shift(k)
        y[f"D{k}"] = g["report_date"].shift(k)
    for k in range(1, 4):
        y[f"N{k}"] = g["reported_eps"].shift(-k)
        y[f"ND{k}"] = g["report_date"].shift(-k)
    gaps = [(y["report_date"] - y["D1"]).dt.days] + [(y[f"D{k}"] - y[f"D{k + 1}"]).dt.days for k in range(1, 4)]
    ok = np.logical_and.reduce([(x >= 50) & (x <= 140) for x in gaps]) & ((y["report_date"] - y["D4"]).dt.days <= 400)
    y["hist_ok"] = ok
    ngaps = [(y["ND1"] - y["report_date"]).dt.days] + [(y[f"ND{k + 1}"] - y[f"ND{k}"]).dt.days for k in range(1, 3)]
    y["next_ok"] = np.logical_and.reduce([(x >= 50) & (x <= 140) for x in ngaps]) & (y["ND3"] <= DATA_END)
    return y


def main() -> None:
    t0 = time.time()
    panel = pd.read_parquet(PE / "daily_panel_v1.parquet", columns=PANEL_COLS)
    secs = panel["sec_id"].unique()
    cm = cik_map(secs)
    adj = pd.read_parquet(FDIR / "px_adj.parquet").loc[:DATA_END]
    raw = pd.read_parquet(FDIR / "px_raw.parquet").loc[:DATA_END]
    cal = adj["SPY"].dropna().index
    adj = adj.reindex(index=cal, columns=secs).astype("float64")
    raw = raw.reindex(index=cal, columns=secs).astype("float64")
    adj_ff = adj.ffill()
    csf, is_split = split_factor_after(adj, raw)
    print(f"prices: {len(secs)} securities, {len(cal)} sessions {cal[0].date()}..{cal[-1].date()}; "
          f"split days detected {int(is_split.values.sum())} on {int(is_split.any().sum())} securities")
    for s in ("NVDA", "AAPL", "TSLA", "AMZN", "GOOGL", "WMT", "AVGO", "CMG"):
        if s in is_split:
            days = is_split.index[is_split[s].values]
            print(f"  {s}: " + ", ".join(f"{d.date()} x{float(np.exp(-np.log((raw[s].ffill() / raw[s].ffill().shift(1) / (adj[s].ffill() / adj[s].ffill().shift(1))).loc[d]))):.2f}" for d in days))

    # ---- 1. 8-K item 2.02 releases (survivor-free)
    ciks = sorted(cm["cik"].dropna().astype(int).unique())
    k8 = pd.concat([x for x in (filings_8k_202(c) for c in ciks) if len(x)], ignore_index=True)
    k8["cik"] = k8["cik"].astype(int)
    cm_c = cm.dropna(subset=["cik"]).assign(cik=lambda d: d["cik"].astype(int))
    k8 = map_by_life(k8, cm_c, "cik", "t_8k")[["sec_id", "t_8k"]]
    print(f"8-K 2.02 releases: {len(k8):,} on {k8['sec_id'].nunique():,} securities ({time.time() - t0:.0f}s)")

    # ---- 2. Yahoo rows, mapped by symbol within the security's life
    y = pd.read_parquet(YAHOO)
    y = y[(y["report_date"] >= FIRST - pd.Timedelta(days=450)) & (y["report_date"] <= DATA_END)]
    ts = y["report_ts"].dt.tz_convert(NY).dt.tz_localize(None)
    y["t_y"] = ts.where(y["timing_code"] != "TNS", y["report_date"])
    y = map_by_life(y.rename(columns={"ticker": "symbol"}), cm, "symbol", "report_date")
    y = y.drop_duplicates(["sec_id", "report_date"], keep="last")
    y = street_block(y[["sec_id", "report_date", "t_y", "timing_code", "eps_estimate", "reported_eps"]])
    print(f"Yahoo reports mapped: {len(y):,} on {y['sec_id'].nunique():,} securities")

    # ---- 3. match 8-K and Yahoo (same security, dates within 3 days), union
    k8["d8"] = k8["t_8k"].dt.normalize()
    k8 = k8.sort_values("d8")
    yy = y.sort_values("report_date")
    m = pd.merge_asof(k8, yy, left_on="d8", right_on="report_date", by="sec_id", direction="nearest",
                      tolerance=pd.Timedelta(days=3))
    m["source"] = np.where(m["report_date"].notna(), "8k+yahoo", "8k_only")
    used = m.dropna(subset=["report_date"])[["sec_id", "report_date"]].drop_duplicates()
    yo = yy.merge(used.assign(u=1), on=["sec_id", "report_date"], how="left")
    yo = yo[yo["u"].isna()].drop(columns="u").assign(source="yahoo_only")
    ev = pd.concat([m, yo], ignore_index=True)
    ev["t_rel"] = ev[["t_8k", "t_y"]].min(axis=1)
    ev = ev[(ev["t_rel"] >= FIRST) & (ev["t_rel"] < DATA_END + pd.Timedelta(days=1))]
    gap = (ev["t_y"] - ev["t_8k"]).dt.total_seconds() / 3600
    print(f"events: {len(ev):,}  by source {ev['source'].value_counts().to_dict()}; 8-K vs Yahoo time "
          f"(both, hours): median {gap.median():+.2f}, |gap| <= 1h {(gap.abs() <= 1).mean():.0%}, Yahoo later by > 12h "
          f"{(gap > 12).mean():.1%}, earlier by > 12h {(gap < -12).mean():.1%}")

    # ---- 4. sessions
    rel_day = ev["t_rel"].dt.normalize().values.astype("datetime64[ns]")
    pre_i = np.searchsorted(cal.values, rel_day, side="left") - 1                  # last session dated before
    same_day_open = np.isin(rel_day, cal.values) & (ev["t_rel"].dt.hour.values < 16)
    react_i = np.where(same_day_open, np.searchsorted(cal.values, rel_day, side="left"),
                       np.searchsorted(cal.values, rel_day, side="right"))
    ev["pre_i"], ev["react_i"] = pre_i, react_i
    ev["ann_i"] = react_i + 1
    ev = ev[(ev["pre_i"] >= 0)]
    n = len(cal)
    ev["pre_session"] = cal[ev["pre_i"].clip(0, n - 1)]
    span = ev["react_i"] - ev["pre_i"]
    print(f"  pre_session -> reaction session: {span.value_counts().sort_index().head(6).to_dict()} sessions")

    # ---- 5. universe + GAAP E/P at pre_session (panel row)
    ev = ev.merge(panel.drop(columns=["fwd_1"]), left_on=["pre_session", "sec_id"], right_on=["date", "sec_id"],
                  how="inner").drop(columns=["date"])
    print(f"events with the security in the universe at pre_session: {len(ev):,}")

    # ---- 6. returns and excess returns (equal-weighted universe index from the panel's 1-day returns)
    ew = panel.groupby("date")["fwd_1"].mean().reindex(cal)
    idx = pd.Series(np.r_[1.0, np.cumprod(1 + ew.fillna(0).values[:-1])], index=cal)   # value at each close
    ci = adj.columns.get_indexer(ev["sec_id"])
    A, I = adj_ff.values, idx.values

    def window(a_i: np.ndarray, b_i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok = (b_i < n) & (a_i >= 0)
        r = np.full(len(a_i), np.nan)
        x = np.full(len(a_i), np.nan)
        r[ok] = A[b_i[ok], ci[ok]] / A[a_i[ok], ci[ok]] - 1
        x[ok] = r[ok] - (I[b_i[ok]] / I[a_i[ok]] - 1)
        return r, x

    p, a_end = ev["pre_i"].to_numpy(), ev["ann_i"].to_numpy()
    ev["r_ann"], ev["x_ann"] = window(p, a_end)
    ev["r_post"], ev["x_post"] = window(a_end, a_end + POST_H)
    ev["r_q"], ev["x_q"] = window(p, p + Q_H)
    ev["ann_end_session"] = cal[np.clip(a_end, 0, n - 1)]
    ev.loc[a_end >= n, "ann_end_session"] = pd.NaT
    ev["q_end_session"] = cal[np.clip(p + Q_H, 0, n - 1)]
    ev.loc[p + Q_H >= n, "q_end_session"] = pd.NaT
    ev["post_end_session"] = cal[np.clip(a_end + POST_H, 0, n - 1)]
    ev.loc[a_end + POST_H >= n, "post_end_session"] = pd.NaT

    # ---- 7. street (Yahoo) measures at pre_session, on today's share basis
    px_pre = raw.values[p, ci] / csf.values[p, ci]
    px_ann = np.full(len(ev), np.nan)
    ok = a_end < n
    px_ann[ok] = raw.ffill().values[a_end[ok], ci[ok]] / csf.values[a_end[ok], ci[ok]]
    ev["px_pre"], ev["px_ann"] = px_pre, px_ann
    hist = ev["hist_ok"].eq(True)
    A1, A2, A3, A4, EST = (ev[c] for c in ("A1", "A2", "A3", "A4", "eps_estimate"))
    T = (A1 + A2 + A3 + A4).where(hist)
    F = (A1 + A2 + A3 + EST).where(hist)
    ev["ep_st"] = T / px_pre                                      # street trailing E/P
    ev["ep_fwd"] = F / px_pre                                     # rolled forward one quarter (consensus)
    ev["ep_fwd4"] = (4 * EST / px_pre).where(EST.notna())          # next quarter's consensus x 4
    ev["g_exp"] = (EST / A4 - 1).where(hist & (A4 > 0) & (EST > 0))   # consensus YoY growth of the pending quarter
    ev["ipeg_fwd"] = (100 * ev["g_exp"] * ev["ep_fwd"]).where((ev["g_exp"] > 0) & (ev["ep_fwd"] > 0))  # 1 / PEG
    beats = sum((ev[f"A{k}"] >= ev[f"E{k}"]).astype(float) for k in range(1, 5))
    ev["meet_beat_prior4"] = beats.where(hist & ev[[f"E{k}" for k in range(1, 5)]].notna().all(axis=1))
    ev["surprise"] = (ev["reported_eps"] - EST) / px_pre            # known only after the release
    ev["beat"] = np.sign(ev["reported_eps"] - EST)
    T_post = (ev["reported_eps"] + A1 + A2 + A3).where(hist)
    ev["ep_st_post"] = T_post / px_ann                              # street trailing E/P at ann_end (decision B)
    nxt = ev["next_ok"].eq(True) & hist
    ev["ep_oracle"] = ((ev["reported_eps"] + ev["N1"] + ev["N2"] + ev["N3"]) / px_pre).where(nxt)  # LOOK-AHEAD

    # ---- 8. basis check against GAAP E/P (catches splits after DATA_END and mis-mapped tickers)
    both = ev[(ev["ep_st"] > 0) & (ev["ep"] > 0) & ~ev["scale_flag"].fillna(False).astype(bool)]
    ratio = (both["ep_st"] / both["ep"]).groupby(both["sec_id"]).median()
    bad = ratio[ratio < 0.6]
    high = ratio[ratio > 2.0]
    print(f"street/GAAP E/P ratio: median {ratio.median():.2f} over {len(ratio)} securities; flagged (< 0.6, street "
          f"set to NaN) {len(bad)}: " + ", ".join(f"{s} {v:.2f}" for s, v in bad.sort_values().items()))
    print(f"  kept, ratio > 2 (non-GAAP adjustments / GAAP near zero): {len(high)}, e.g. "
          + ", ".join(f"{s} {v:.1f}" for s, v in high.sort_values().head(12).items()))
    street_cols = ["ep_st", "ep_fwd", "ep_fwd4", "g_exp", "ipeg_fwd", "surprise", "ep_st_post", "ep_oracle"]
    ev["basis_flag"] = ev["sec_id"].isin(bad.index)
    ev.loc[ev["basis_flag"], street_cols] = np.nan
    for c in ("ep_st", "ep_fwd", "ep_fwd4", "ep_st_post", "ep_oracle"):
        badv = (ev[c] > 1) | (ev[c] < -3)
        ev.loc[badv, c] = np.nan

    # ---- 9. trailing GAAP growth (daily file + at pre_session)
    q = quarterly_all(ciks={str(c) for c in cm["cik"].dropna()})[["cik", "row_avail", "period_end", "ni_ttm"]].copy()
    q["row_avail"] = q["row_avail"].astype("datetime64[ns]")
    q["period_end"] = q["period_end"].astype("datetime64[ns]")
    q = q.dropna(subset=["period_end"]).sort_values("period_end")
    lag = q[["cik", "period_end", "ni_ttm"]].rename(columns={"ni_ttm": "ni_lag", "period_end": "pe_lag"})
    q["pe_target"] = q["period_end"] - pd.Timedelta(days=365)
    q = pd.merge_asof(q.sort_values("pe_target"), lag.sort_values("pe_lag"), left_on="pe_target", right_on="pe_lag",
                      by="cik", direction="nearest", tolerance=pd.Timedelta(days=20))
    q["g_gaap"] = (q["ni_ttm"] / q["ni_lag"] - 1).where((q["ni_ttm"] > 0) & (q["ni_lag"] > 0))
    rows = panel[["date", "sec_id"]].merge(cm[["sec_id", "cik"]], on="sec_id", how="left")
    has = rows["cik"].notna()
    j = asof_join(rows[has], q[["cik", "row_avail", "period_end", "g_gaap"]])
    gd = j[["date", "sec_id", "g_gaap"]]
    gd.to_parquet(OUT_G, index=False)
    print(f"daily growth: {gd['g_gaap'].notna().mean():.1%} of {len(rows):,} panel rows have g_gaap "
          f"(TTM net income > 0 now and a year earlier) -> {OUT_G.name}")
    ev = ev.merge(gd.rename(columns={"date": "pre_session"}), on=["pre_session", "sec_id"], how="left")

    keep = ["sec_id", "source", "t_8k", "t_y", "t_rel", "timing_code", "pre_session", "ann_end_session",
            "post_end_session", "q_end_session", "react_i", "pre_i", "ep", "ln_mcap", "scale_flag", "sector_etf", "sic",
            "beta", "vol_63", "ret_21", "mom_12_1", "roe", "gpa", "bm", "sp", "fcfp", "g_gaap",
            "eps_estimate", "reported_eps", "A1", "A2", "A3", "A4", "px_pre", "px_ann", "basis_flag",
            "ep_st", "ep_fwd", "ep_fwd4", "g_exp", "ipeg_fwd", "meet_beat_prior4", "surprise", "beat", "ep_st_post",
            "ep_oracle", "r_ann", "x_ann", "r_post", "x_post", "r_q", "x_q"]
    ev = ev[keep].sort_values(["pre_session", "sec_id"], kind="mergesort").reset_index(drop=True)
    ev.to_parquet(OUT, index=False)
    report(ev)
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


def report(ev: pd.DataFrame) -> None:
    print(f"\nevent table: {len(ev):,} rows, {ev['sec_id'].nunique():,} securities, pre_session "
          f"{ev['pre_session'].min().date()}..{ev['pre_session'].max().date()}")
    ev = ev.assign(y=ev["pre_session"].dt.year)
    by = ev.groupby("y").agg(n=("sec_id", "size"), k8=("t_8k", lambda s: s.notna().mean()),
                             est=("eps_estimate", lambda s: s.notna().mean()),
                             fwd=("ep_fwd", lambda s: s.notna().mean()), gaap=("ep", lambda s: s.notna().mean()),
                             ann=("x_ann", lambda s: s.notna().mean()), q=("x_q", lambda s: s.notna().mean()))
    print(by.round(3).to_string())
    alive = ev.groupby("sec_id")["pre_session"].max() >= pd.Timestamp("2026-01-01")
    e2 = ev.merge(alive.rename("alive"), left_on="sec_id", right_index=True)
    print("consensus available, alive vs dead securities: "
          + str(e2.groupby("alive")["eps_estimate"].apply(lambda s: round(s.notna().mean(), 3)).to_dict()))
    print(f"announcement window x_ann: mean {ev['x_ann'].mean():+.4f}, sd {ev['x_ann'].std():.4f}; |x_ann| > 50%: "
          f"{(ev['x_ann'].abs() > 0.5).sum()}")
    b = ev["beat"].dropna()
    print(f"reported vs consensus: beat {(b > 0).mean():.1%}, meet {(b == 0).mean():.1%}, miss {(b < 0).mean():.1%} "
          f"of {len(b):,} releases with both")
    print(f"corr(rank) street vs GAAP trailing E/P: {ev[['ep_st', 'ep']].corr('spearman').iloc[0, 1]:.3f}; "
          f"street trailing vs forward: {ev[['ep_st', 'ep_fwd']].corr('spearman').iloc[0, 1]:.3f}; "
          f"forward vs forward x4: {ev[['ep_fwd', 'ep_fwd4']].corr('spearman').iloc[0, 1]:.3f}")
    print("sanity (P/E at pre_session: GAAP, street trailing, forward):")
    for s, d in [("AAPL", "2020-10-29"), ("NVDA", "2024-05-22"), ("MSFT", "2023-10-24"), ("JPM", "2024-10-11"),
                 ("NVDA", "2020-11-18"), ("TSLA", "2022-07-20"), ("COST", "2024-09-26"), ("GOOGL", "2023-10-24")]:
        x = ev[(ev["sec_id"] == s) & (ev["pre_session"] <= pd.Timestamp(d))].tail(1)
        if len(x):
            x = x.iloc[0]
            print(f"  {s:5s} pre {x['pre_session'].date()} rel {x['t_rel']}  GAAP {1 / x['ep']:6.1f}  street "
                  f"{1 / x['ep_st']:6.1f}  fwd {1 / x['ep_fwd']:6.1f}  est {x['eps_estimate']} act {x['reported_eps']}  "
                  f"x_ann {x['x_ann']:+.3f}  {x['source']}")


if __name__ == "__main__":
    main()
