"""Daily point-in-time P/E panel for the P/E study (2026-12-17).

    .venv/bin/python research/pe_study_2026-12-17/01_build_daily_panel.py > research/pe_study_2026-12-17/01_build_log.txt

One row per (session, security in the universe). The universe, fundamentals and market-cap rules are the
fundamentals study's (research/fundamentals_2026-12-01, fundamentals-block@1), extended from month-ends to
every session so that next-day, next-week, next-month and next-quarter returns can be tested.

Inputs (all read-only)
  Data/research/fundamentals/px_{adj,raw,dv}.parquet      session x sec_id closes (02_build_panel.py cache)
  Data/research/fundamentals/panel_monthly_v2.parquet     month-end universe flags + monthly price features
  Data/research/fundamentals/sec_pit_facts.parquet         via signals.fundamentals.pit_features.quarterly_all
  Data/research/fundamentals/pit_security_cik_map.parquet  security -> SEC filer
  Data/research/sector_identity/sector_identity_pit.parquet  PIT SIC + 11 SPDR sectors (identity-sectors@1)
Output
  Data/research/pe_study/daily_panel_v1.parquet

Time rules (each one is what a trader could have known at the session's close)
  * Universe on session d = the top 1,000 (02_build_panel.py rule) at the last month-end STRICTLY BEFORE d.
  * Fundamentals: the latest quarter whose filing date is strictly before d (pit_features.asof_join), <= 400 days
    old. Market cap = filing-date anchor carried by adjusted closes to d's close (pit_features rule 5).
  * E/P on d uses d's close. Forward returns run from d's close to the close h sessions later (`fwd_h`), or
    from the NEXT close (`fwdskip_h`, one session of delay). A security whose bars stop is held at its last
    close (cash), as in the fundamentals study.
  * Changes over k sessions compare d with d-k for the same security, whether or not it was in the universe
    at d-k (it only has to have traded).
  * Monthly-only inputs (beta, 1-year volatility, ROE, revenue growth, own-history E/P median, share-scale flag)
    are carried from the month-end strictly before d. Sector = identity sector of d's month (SIC of the latest
    filing before the month starts).
  * Nothing after DATA_END is loaded: fundamentals research stops before momentum/HTF's sealed test (2026-05-15)
    and the project-wide sealed Oct-Nov 2026 window.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research" / "fundamentals_2026-12-01"))
from fstats import share_scale_flag  # noqa: E402
from signals.fundamentals.pit_features import (  # noqa: E402
    VERSION, anchor_market_cap, asof_join, industry_flags, quarterly_all,
)

FDIR = REPO / "Data" / "research" / "fundamentals"
SECTORS = REPO / "Data" / "research" / "sector_identity" / "sector_identity_pit.parquet"
OUT_DIR = REPO / "Data" / "research" / "pe_study"
OUT = OUT_DIR / "daily_panel_v1.parquet"
FIRST, DATA_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-04-30")
HORIZONS = (1, 5, 21, 63)          # next day, week, month, quarter (sessions)
CHANGE_WINDOWS = (1, 5, 21, 63)    # daily, weekly, monthly, quarter-over-quarter change in P/E
QCOLS = ["cik", "row_avail", "period_end", "ni_ttm", "ni_norm", "shares", "eq", "rev_ttm", "oi_ttm",
         "fcf_ttm", "cfo_ttm", "div_ttm", "bb_ttm", "iss_ttm", "debt", "cash"]
MONTHLY_CARRY = ["beta", "vol_1y", "roe", "roa", "gpa", "gmar", "fcf_margin", "rev_g", "lev", "accruals",
                 "asset_g", "issuance", "fscore", "altman_z", "dd_52w"]


def wide(long: pd.DataFrame, col: str, cal: pd.DatetimeIndex, cols: pd.Index) -> pd.DataFrame:
    w = long.pivot(index="date", columns="sec_id", values=col)
    return w.reindex(index=cal, columns=cols)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mon = pd.read_parquet(FDIR / "panel_monthly_v2.parquet")
    mon["scale_flag"] = share_scale_flag(mon, pit=True)
    mon["ep_own_med"] = mon["ep"] - mon["ep_vs_own"]           # median E/P of the prior 60 month-ends (>= 36)
    secs = pd.Index(sorted(mon.loc[mon["in_universe"], "sec_id"].unique()))

    adj = pd.read_parquet(FDIR / "px_adj.parquet").loc[:DATA_END]
    raw = pd.read_parquet(FDIR / "px_raw.parquet").loc[:DATA_END]
    spy = adj["SPY"].dropna()
    cal = spy.index
    adj = adj.reindex(index=cal, columns=secs).astype("float64")
    raw = raw.reindex(index=cal, columns=secs).astype("float64")
    adj_ff = adj.ffill()                      # past the last bar = held as cash at the last close
    traded = adj.ffill(limit=5).notna()       # a real bar within 5 sessions
    print(f"prices: {len(secs)} securities ever in the universe, {len(cal)} sessions "
          f"{cal[0].date()}..{cal[-1].date()}  ({time.time() - t0:.0f}s)")

    # ---- fundamentals as of every traded session (strictly before the session)
    cmap = pd.read_parquet(FDIR / "pit_security_cik_map.parquet")
    cmap = cmap[cmap["sec_id"].isin(secs)].copy()
    cmap.loc[(cmap["method"] == "fulltext") & ~cmap["valid"].fillna(False).astype(bool), "cik"] = None
    st = traded.stack()
    st = st[st]
    long = pd.DataFrame({"date": st.index.get_level_values(0), "sec_id": st.index.get_level_values(1)})
    long = long.merge(cmap[["sec_id", "cik"]], on="sec_id", how="left")
    q = quarterly_all(ciks=set(cmap["cik"].dropna()))[QCOLS]
    q["row_avail"] = q["row_avail"].astype("datetime64[ns]")
    has_cik = long["cik"].notna()
    j = asof_join(long[has_cik], q)
    long = pd.concat([j, long[~has_cik]], ignore_index=True)
    ci, ri = adj.columns.get_indexer(long["sec_id"]), cal.get_indexer(long["date"])
    long["adj_d"] = adj_ff.values[ri, ci]
    long["mcap"] = anchor_market_cap(long, adj, raw, price_col="adj_d")
    print(f"fundamentals joined: {len(long):,} traded security-sessions, market cap on {long['mcap'].notna().mean():.1%}"
          f"  ({time.time() - t0:.0f}s)")

    W = {c: wide(long, c, cal, secs) for c in ("mcap", "ni_ttm", "ni_norm", "eq", "rev_ttm", "fcf_ttm", "oi_ttm",
                                               "cfo_ttm", "div_ttm", "bb_ttm", "iss_ttm", "debt", "cash")}
    del long, j
    m = W["mcap"]
    ep = W["ni_ttm"] / m
    feats = {
        "ep": ep, "ep_norm": W["ni_norm"] / m, "bm": W["eq"] / m, "sp": W["rev_ttm"] / m,
        "fcfp": W["fcf_ttm"] / m, "cfp": W["cfo_ttm"] / m, "dy": W["div_ttm"].fillna(0) / m,
        "shy": (W["div_ttm"].fillna(0) + W["bb_ttm"].fillna(0) - W["iss_ttm"].fillna(0)) / m,
        "ln_mcap": np.log(m),
    }
    ev = m + W["debt"].fillna(0) - W["cash"].fillna(0)
    feats["ebit_ev"] = W["oi_ttm"] / ev.where(ev > 0)
    feats["opm"] = W["oi_ttm"] / W["rev_ttm"].where(W["rev_ttm"] > 0)
    # ---- returns
    for h in HORIZONS:
        feats[f"fwd_{h}"] = adj_ff.shift(-h) / adj_ff - 1
        feats[f"fwdskip_{h}"] = adj_ff.shift(-(h + 1)) / adj_ff.shift(-1) - 1
    for k in (1, 5, 21, 63, 252):
        feats[f"ret_{k}"] = adj_ff / adj_ff.shift(k) - 1
    feats["mom_12_1"] = adj_ff.shift(21) / adj_ff.shift(252) - 1
    lr = np.log(adj / adj.shift(1))
    feats["vol_63"] = lr.rolling(63, min_periods=40).std() * np.sqrt(252)
    # ---- change in P/E over k sessions, split exactly into an earnings part and a price part:
    #   ep_t - ep_{t-k} = (ni_t - ni_{t-k}) / mcap_t  +  ni_{t-k} * (1/mcap_t - 1/mcap_{t-k})
    ni = W["ni_ttm"]
    for k in CHANGE_WINDOWS:
        ni_l, m_l = ni.shift(k), m.shift(k)
        feats[f"dep_{k}"] = ep - ep.shift(k)
        feats[f"dep_earn_{k}"] = (ni - ni_l) / m
        feats[f"dep_px_{k}"] = ni_l / m - ni_l / m_l
        pos = (ni > 0) & (ni_l > 0)
        dlogm = np.log(m / m_l)
        dlogni = np.log(ni.where(pos) / ni_l.where(pos))
        feats[f"dlogpe_{k}"] = dlogm - dlogni          # log change in P/E (E > 0 at both ends)
        feats[f"dlogm_{k}"] = dlogm.where(pos)         # its price (market-cap) part
        feats[f"dlogni_{k}"] = dlogni                  # its earnings part (P/E change = dlogm - dlogni)
    feats["new_filing_5"] = (ni.ne(ni.shift(5)) & ni.notna() & ni.shift(5).notna()).astype("float32")
    sma200 = spy.rolling(200).mean()
    spy_up = (spy > sma200).where(sma200.notna())

    # ---- universe rows: month-end membership strictly before the session
    me = np.sort(mon["date"].unique())
    sess = cal[(cal >= FIRST) & (cal <= DATA_END)]
    prev_me = pd.Series(me[np.searchsorted(me, sess.values, side="left") - 1], index=sess)
    uni = mon.loc[mon["in_universe"], ["sec_id", "date", "scale_flag", "ep_own_med", *MONTHLY_CARRY]]
    uni = uni.rename(columns={"date": "prev_me"})
    rows = pd.DataFrame({"date": sess, "prev_me": prev_me.values}).merge(uni, on="prev_me", how="inner")
    ri, ci = cal.get_indexer(rows["date"]), secs.get_indexer(rows["sec_id"])
    for name, w in feats.items():
        rows[name] = (w.values if isinstance(w, pd.DataFrame) else w)[ri, ci].astype("float32")
    rows["traded"] = traded.values[ri, ci]
    del feats
    rows["spy_up"] = spy_up.reindex(rows["date"]).values
    # sector / industry (PIT SIC)
    sec = pd.read_parquet(SECTORS, columns=["sec_id", "snapshot_month", "sic", "sector_etf"])
    rows["snapshot_month"] = rows["date"].dt.to_period("M").dt.to_timestamp()
    rows = rows.merge(sec, on=["sec_id", "snapshot_month"], how="left")
    rows = rows.join(industry_flags(rows["sic"]))
    rows["sic3"] = pd.to_numeric(rows["sic"], errors="coerce") // 10
    rows["ep_vs_own"] = rows["ep"] - rows["ep_own_med"]
    n0 = len(rows)
    rows = rows[rows["traded"]].drop(columns=["traded", "snapshot_month"])
    print(f"universe rows: {n0:,}; {n0 - len(rows):,} dropped (no bar within 5 sessions)")
    for h in HORIZONS:
        for pre in ("fwd", "fwdskip"):
            c = f"{pre}_{h}"
            rows[f"x{c}"] = (rows[c] - rows.groupby("date")[c].transform("median")).astype("float32")
    rows = rows.sort_values(["date", "sec_id"], kind="mergesort").reset_index(drop=True)
    rows.attrs["version"] = f"pe-daily-panel@1 ({VERSION})"
    rows.to_parquet(OUT, index=False)
    report(rows)
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


def report(r: pd.DataFrame) -> None:
    print(f"\npanel {len(r):,} rows, {r['sec_id'].nunique():,} securities, {r['date'].nunique()} sessions "
          f"{r['date'].min().date()}..{r['date'].max().date()}")
    print(f"  names per session: median {r.groupby('date').size().median():.0f}")
    print(f"  E/P known {r['ep'].notna().mean():.1%}; E/P > 0 {(r['ep'] > 0).mean():.1%}; "
          f"share-scale flag {r['scale_flag'].mean():.2%}; sector known {r['sector_etf'].notna().mean():.1%}")
    by = r.assign(y=r["date"].dt.year).groupby("y")["ep"].apply(lambda s: s.notna().mean())
    print("  E/P coverage by year: " + ", ".join(f"{y} {v:.0%}" for y, v in by.items()))
    for h in HORIZONS:
        print(f"  fwd_{h}: known {r[f'fwd_{h}'].notna().mean():.1%}")
    print("  sanity (P/E at the close, market cap $B):")
    for sym, d in [("AAPL", "2020-12-31"), ("MSFT", "2020-12-31"), ("NVDA", "2024-12-31"), ("JPM", "2024-12-31"),
                   ("MU", "2018-12-31"), ("XOM", "2022-06-30"), ("AMZN", "2019-06-28"), ("TSLA", "2021-12-31")]:
        x = r[(r["sec_id"] == sym) & (r["date"] == pd.Timestamp(d))]
        if len(x):
            x = x.iloc[0]
            print(f"    {sym:5s} {d}  mcap {np.exp(x['ln_mcap']) / 1e9:7.0f}  P/E {1 / x['ep']:6.1f}  sector {x['sector_etf']}  "
                  f"sic {x['sic']:.0f}")
        else:
            print(f"    {sym:5s} {d}  (absent)")
    # identity check of the change decomposition
    k = 21
    d = (r[f"dep_{k}"] - r[f"dep_earn_{k}"] - r[f"dep_px_{k}"]).abs()
    print(f"  decomposition identity |dep - earn - px| max {d.max():.2e} (k={k})")
    print(f"  sessions where a new quarter arrived within 5 sessions: {r['new_filing_5'].mean():.1%} of rows")


if __name__ == "__main__":
    main()
