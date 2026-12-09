"""Monthly point-in-time fundamentals panel, delisted names included (infrastructure for experiments 02-04).

    .venv/bin/python research/fundamentals_2026-12-01/02_build_panel.py [--rebuild-prices]

Inputs
  Data/research/fundamentals/sec_pit_facts.parquet   signals.events.sec_fundamentals --extract-pit
  Data/research/fundamentals/pit_security_cik_map.parquet   signals.events.sec_ticker_history
  Data/research/bars_1d_sip_adj_pit/<sec_id>.parquet  adjusted SIP daily bars, every PIT security
  Data/research/bars_1m_ext_sip_adj/daily_raw         unadjusted SIP daily bars (by symbol)
Output
  Data/research/fundamentals/panel_monthly_v2.parquet  one row per (month-end, security that traded); v1 is
                                                       the frozen input of experiments 02-04 (decisions to 2025-08)
  Data/research/fundamentals/px_{adj,raw,dv}.parquet   cached wide price matrices (session x sec_id)

Time rules
  * A quarter's fundamentals become visible at `row_avail`: the filing date that first carries its core
    numbers (revenue, net income, assets, equity, CFO), cumulative max over quarters. A value first
    reported more than 7 days after that filing (a comparative in a later filing) is dropped, not
    allowed to delay the quarter. Decisions see rows filed STRICTLY BEFORE the decision date, and
    no row older than 400 days (a filer that went quiet has no fundamentals, not stale ones).
  * Market cap = diluted weighted-average shares x raw close on the first session on/after row_avail x
    (adjusted close at the decision / adjusted close at that session). Filings restate share counts for
    earlier splits; the adjusted ratio carries later splits (method verified within 1-3% in 01).
  * Forward returns run month-end to month-end on adjusted closes. A security whose bars stop inside
    the window is held at its last close as cash (05_rotation_backtest convention); `delist_<h>` flags it.
    `fwd_<h>_d0` is the pessimistic bound: a distressed stop (last raw close < $2, < 20% of its 252-session
    high, or down > 50% in its last 5 sessions) is worth zero. Buyouts keep their last price.
  * Bars with zero volume are treated as missing (no trade).
  * Price features use data up to and including the decision close.
Universe flags (computed among ALL PIT stocks, with or without fundamentals): traded within 5 sessions,
raw close >= $3, top 1000 by 63-session median raw dollar volume. Share classes of one filer (GOOG/GOOGL)
are collapsed to the most liquid one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
FDIR = REPO / "Data" / "research" / "fundamentals"
FACTS = FDIR / "sec_pit_facts.parquet"
MAP = FDIR / "pit_security_cik_map.parquet"
SECURITIES = REPO / "Data" / "research" / "pit_universe" / "securities.parquet"
PIT_BARS = REPO / "Data" / "research" / "bars_1d_sip_adj_pit"
RAW_DAILY = REPO / "Data" / "research" / "bars_1m_ext_sip_adj" / "daily_raw"
PX = {k: FDIR / f"px_{k}.parquet" for k in ("adj", "raw", "dv")}
OUT = FDIR / "panel_monthly_v2.parquet"   # v1 (LAST 2025-08, no data end) is frozen: experiments 02-04 read it

FIRST, LAST = pd.Timestamp("2016-01-01"), pd.Timestamp("2026-03-31")
# No price after DATA_END is loaded: momentum/HTF's Stage 3 final test is sealed from 2026-05-15 and the
# fundamentals block may become a momentum arm, so fundamentals research stops at the last full month before it.
DATA_END = pd.Timestamp("2026-04-30")
HORIZONS = {"1m": 1, "3m": 3, "6m": 6, "12m": 12}
TOP_N, MIN_PX = 1000, 3.0
# Quarterly features, the as-of join, the market-cap anchor and the industry lists live in the shared,
# tested module so research and any later live path compute the same numbers.
from signals.fundamentals.pit_features import (  # noqa: E402
    anchor_market_cap, asof_join, industry_flags, quarterly_all, valuation_ratios,
)


# ---------------------------------------------------------------- prices
def _et_date(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)


def build_prices(sec: pd.DataFrame) -> None:
    adj = {}
    for sid in sec["sec_id"]:
        p = PIT_BARS / f"{sid}.parquet"
        if not p.exists():
            continue
        b = pd.read_parquet(p, columns=["timestamp", "close", "volume"])
        b = b[b["volume"] > 0]
        s = pd.Series(b["close"].values.astype("float32"), index=_et_date(b["timestamp"]).values)
        adj[sid] = s[~s.index.duplicated(keep="last")]
    adj = pd.DataFrame(adj).sort_index()
    idx, cols = adj.index, pd.Index(adj.columns.astype(str))
    # Raw closes by symbol, assigned to each security's life window (reused tickers have several lives).
    t = ds.dataset(RAW_DAILY, format="parquet").to_table(columns=["symbol", "timestamp", "close", "volume"])
    t = t.filter(pa.compute.is_in(t["symbol"], pa.array(sec["symbol"].unique().tolist())))
    raw = t.to_pandas(strings_to_categorical=True)
    del t
    raw = raw[raw["volume"] > 0]
    raw["date"] = _et_date(raw["timestamp"]).values
    cats = raw["symbol"].cat.categories
    raw["code"] = raw["symbol"].cat.codes.astype("int32")
    lives = sec[["sec_id", "symbol", "first_bar", "last_bar"]].copy()
    lives = lives[lives["symbol"].isin(cats) & lives["sec_id"].isin(cols) & lives["first_bar"].notna()]
    lives["code"] = cats.get_indexer(lives["symbol"]).astype("int32")
    lives["first_bar"] = _et_date(lives["first_bar"]).values
    lives["last_bar"] = _et_date(lives["last_bar"]).values
    raw = pd.merge_asof(raw[["date", "code", "close", "volume"]].sort_values("date"),
                        lives[["first_bar", "last_bar", "code", "sec_id"]].sort_values("first_bar"),
                        left_on="date", right_on="first_bar", by="code", direction="backward")
    raw = raw[raw["sec_id"].notna() & (raw["date"] <= raw["last_bar"])]
    r_i = idx.get_indexer(raw["date"])
    c_i = cols.get_indexer(raw["sec_id"])
    keep = (r_i >= 0) & (c_i >= 0)
    rc = np.full((len(idx), len(cols)), np.nan, dtype="float32")
    dv = np.full((len(idx), len(cols)), np.nan, dtype="float32")
    rc[r_i[keep], c_i[keep]] = raw["close"].values[keep]
    dv[r_i[keep], c_i[keep]] = (raw["close"].values * raw["volume"].values)[keep]
    adj.columns = cols
    adj.to_parquet(PX["adj"])
    pd.DataFrame(rc, index=idx, columns=cols).to_parquet(PX["raw"])
    pd.DataFrame(dv, index=idx, columns=cols).to_parquet(PX["dv"])
    print(f"prices: {len(cols)} adjusted series, {int((~np.isnan(rc)).any(0).sum())} with raw closes, "
          f"{len(idx)} sessions {idx[0].date()}..{idx[-1].date()}")


# ---------------------------------------------------------------- panel
def month_ends(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby(cal.to_period("M")).max().values)


def window_sum(cs: np.ndarray, cnt: np.ndarray, rows: np.ndarray, w: int, minp: int) -> np.ndarray:
    lo = np.maximum(rows - w, -1)
    has = (lo >= 0)[:, None]
    s = cs[rows] - np.where(has, cs[np.maximum(lo, 0)], 0)
    n = cnt[rows] - np.where(has, cnt[np.maximum(lo, 0)], 0)
    return np.where(n >= minp, s, np.nan), n


def price_features(adj: pd.DataFrame, dv: pd.DataFrame, spy: pd.Series, me: pd.DatetimeIndex,
                   chunk: int = 800) -> dict:
    """Per month-end x security: vol_1y, beta (Frazzini-Pedersen style), dd_52w, dv63 (column chunks)."""
    parts = [_price_features(adj.iloc[:, i:i + chunk], dv.iloc[:, i:i + chunk], spy, me)
             for i in range(0, adj.shape[1], chunk)]
    return {k: pd.concat([pt[k] for pt in parts], axis=1) for k in parts[0]}


def _price_features(adj: pd.DataFrame, dv: pd.DataFrame, spy: pd.Series, me: pd.DatetimeIndex) -> dict:
    rows = adj.index.get_indexer(me)
    lr = np.log(adj / adj.shift(1)).astype("float64")
    m = np.log(spy / spy.shift(1)).reindex(adj.index).values[:, None]
    x = lr.values
    ok = ~np.isnan(x) & ~np.isnan(m)
    xz, mz = np.where(ok, x, 0.0), np.where(ok, m, 0.0)
    cnt = ok.cumsum(axis=0)
    out = {}
    # volatility: 252 sessions, >= 126
    s1, n1 = window_sum(xz.cumsum(0), cnt, rows, 252, 126)
    s2, _ = window_sum((xz ** 2).cumsum(0), cnt, rows, 252, 126)
    var = (s2 - s1 ** 2 / n1) / (n1 - 1)
    out["vol_1y"] = np.sqrt(var * 252)
    ms1, _ = window_sum(mz.cumsum(0), cnt, rows, 252, 126)
    ms2, _ = window_sum((mz ** 2).cumsum(0), cnt, rows, 252, 126)
    mvar = (ms2 - ms1 ** 2 / n1) / (n1 - 1)
    # correlation of overlapping 3-day log returns over 504 sessions (>= 252); FP use 5 years, our
    # prices start 2016 so 2 years is the longest window available for 2017-2018 decisions.
    x3 = pd.DataFrame(xz).rolling(3).sum().values
    m3 = pd.DataFrame(mz).rolling(3).sum().values
    ok3 = ok & np.roll(ok, 1, 0) & np.roll(ok, 2, 0)
    x3, m3 = np.where(ok3, x3, 0.0), np.where(ok3, m3, 0.0)
    c3 = ok3.cumsum(0)
    a, n3 = window_sum(x3.cumsum(0), c3, rows, 504, 252)
    b, _ = window_sum(m3.cumsum(0), c3, rows, 504, 252)
    ab, _ = window_sum((x3 * m3).cumsum(0), c3, rows, 504, 252)
    aa, _ = window_sum((x3 ** 2).cumsum(0), c3, rows, 504, 252)
    bb, _ = window_sum((m3 ** 2).cumsum(0), c3, rows, 504, 252)
    cov = ab / n3 - (a / n3) * (b / n3)
    corr = cov / np.sqrt((aa / n3 - (a / n3) ** 2) * (bb / n3 - (b / n3) ** 2))
    out["beta"] = corr * np.sqrt(var) / np.sqrt(mvar)
    hi = adj.rolling(252, min_periods=126).max().values[rows]
    out["dd_52w"] = adj.values[rows] / hi - 1
    out["dv63"] = dv.rolling(63, min_periods=40).median().values[rows]
    return {k: pd.DataFrame(v, index=me, columns=adj.columns) for k, v in out.items()}


def build_panel() -> pd.DataFrame:
    adj, rc, dv = (pd.read_parquet(PX[k]).loc[:DATA_END] for k in ("adj", "raw", "dv"))
    spy = adj["SPY"].dropna()
    cal = spy.index
    me_all = month_ends(cal)
    me = me_all[(me_all >= FIRST) & (me_all <= LAST)]
    stocks = pd.read_parquet(MAP)
    stocks = stocks[stocks["sec_id"].isin(adj.columns)]
    cols = [c for c in stocks["sec_id"] if c in adj.columns]
    adj, rc, dv = adj[cols], rc.reindex(columns=cols), dv.reindex(columns=cols)

    pf = price_features(adj, dv, spy, me)
    last_bar = adj.apply(pd.Series.last_valid_index)
    adj_ff = adj.ffill()                    # past the last bar = held as cash at the last close
    traded = adj.ffill(limit=5)            # a real bar within 5 sessions
    raw_ff5 = rc.ffill(limit=5)

    # distressed stops (05_rotation_backtest rule) on raw closes
    distressed = {}
    for sid, d in last_bar.items():
        if d is None or d >= cal[-10]:
            continue
        s = rc[sid].dropna()
        if s.empty:
            continue
        hi = s.iloc[-252:].max()
        distressed[sid] = bool(s.iloc[-1] < 2 or s.iloc[-1] < 0.2 * hi or (len(s) > 5 and s.iloc[-1] / s.iloc[-6] < 0.5))

    pos = me_all.get_indexer(me)
    frames = []
    for i, d in enumerate(me):
        live = traded.loc[d].notna()
        ids = live[live].index
        f = pd.DataFrame({"sec_id": ids, "date": d})
        f["adj_d"] = adj_ff.loc[d, ids].values
        f["raw_d"] = raw_ff5.loc[d, ids].values
        for k in ("vol_1y", "beta", "dd_52w", "dv63"):
            f[k] = pf[k].loc[d, ids].values
        for lag, name in ((1, "p_1m"), (3, "p_3m"), (12, "p_12m")):
            j = pos[i] - lag
            f[name] = adj_ff.loc[me_all[j], ids].values if j >= 0 else np.nan
        for name, h in HORIZONS.items():
            j = pos[i] + h
            if j < len(me_all):
                e = me_all[j]
                f[f"fwd_{name}"] = adj_ff.loc[e, ids].values / f["adj_d"].values - 1
                f[f"delist_{name}"] = (last_bar[ids] < e).values
            else:
                f[f"fwd_{name}"], f[f"delist_{name}"] = np.nan, False
        frames.append(f)
    p = pd.concat(frames, ignore_index=True)
    p["distressed_stop"] = p["sec_id"].map(distressed).fillna(False).astype(bool)
    for name in HORIZONS:
        p[f"fwd_{name}_d0"] = np.where(p[f"delist_{name}"] & p["distressed_stop"], -1.0, p[f"fwd_{name}"])
    p["mom_12_1"] = p["p_1m"] / p["p_12m"] - 1
    p["ret_1m"] = p["adj_d"] / p["p_1m"] - 1
    p["ret_3m"] = p["adj_d"] / p["p_3m"] - 1
    p["ret_12m"] = p["adj_d"] / p["p_12m"] - 1

    # fundamentals (strictly before the decision date), then market cap from the filing anchor
    p = p.merge(stocks[["sec_id", "symbol", "cik", "alive", "sic", "valid", "method"]], on="sec_id", how="left")
    p.loc[(p["method"] == "fulltext") & ~p["valid"].fillna(False).astype(bool), "cik"] = None
    q = quarterly_all()
    q["row_avail"] = q["row_avail"].astype("datetime64[ns]")
    p = asof_join(p, q)
    p["mcap"] = anchor_market_cap(p, adj, rc)
    p = valuation_ratios(p)
    # Mispricing gap: 12m price change minus 12m change in TTM revenue (negative = price fell more).
    q4 = (q[["cik", "row_avail", "period_end", "rev_ttm"]]
          .rename(columns={"rev_ttm": "rev_ttm_lag", "row_avail": "ra_lag", "period_end": "pe_lag"})
          .sort_values(["ra_lag", "pe_lag"], kind="mergesort"))   # latest period wins ties (see asof_join)
    p["date_lag"] = (p["date"] - pd.DateOffset(months=12)).astype("datetime64[ns]")
    p = pd.merge_asof(p.sort_values("date_lag", kind="mergesort"), q4, left_on="date_lag",
                      right_on="ra_lag", by="cik", allow_exact_matches=False, direction="backward",
                      tolerance=pd.Timedelta(days=400)).drop(columns="pe_lag")
    p["gap_12m"] = (np.log(p["adj_d"] / p["p_12m"])
                    - np.log(p["rev_ttm"].where(p["rev_ttm"] > 0) / p["rev_ttm_lag"].where(p["rev_ttm_lag"] > 0)))

    # industry labels
    p = p.join(industry_flags(p["sic"]))

    # universe: all PIT stocks; collapse share classes of one filer to the most liquid line
    p["eligible"] = p["raw_d"].ge(MIN_PX) & p["dv63"].notna()
    dup = p["cik"].notna() & p.duplicated(["date", "cik"], keep=False)
    if dup.any():
        best = p[dup].sort_values("dv63", ascending=False).drop_duplicates(["date", "cik"]).index
        p.loc[dup & ~p.index.isin(best), "eligible"] = False
    rank = p[p["eligible"]].groupby("date")["dv63"].rank(ascending=False, method="first")
    p["in_universe"] = False
    p.loc[rank.index, "in_universe"] = rank <= TOP_N

    # own-history valuation: today's yield minus the security's median over the prior 60 month-ends (>= 36)
    p = p.sort_values(["sec_id", "date"])
    for c in ("ebit_ev", "sp", "fcfp", "ep"):
        med = p.groupby("sec_id")[c].transform(lambda s: s.shift(1).rolling(60, min_periods=36).median())
        p[f"{c}_vs_own"] = p[c] - med
    for name in HORIZONS:
        for suffix in ("", "_d0"):
            col = f"fwd_{name}{suffix}"
            u = p["in_universe"]
            p.loc[u, f"xs_{name}{suffix}"] = p.loc[u, col] - p[u].groupby("date")[col].transform("median")
    return p.drop(columns=["date_lag", "ra_lag", "rev_ttm_lag", "p_1m", "p_3m", "p_12m"])


def report(p: pd.DataFrame) -> None:
    u = p[p["in_universe"]]
    print(f"panel {len(p):,} rows; universe {len(u):,} rows, {u['sec_id'].nunique():,} securities, "
          f"{u['date'].nunique()} month-ends {u['date'].min().date()}..{u['date'].max().date()}")
    ever_dead = ~u["alive"].fillna(False).astype(bool)
    print(f"  universe rows from securities that later stopped trading: {ever_dead.mean():.1%}")
    cov = u.assign(y=u["date"].dt.year, dead=ever_dead).groupby(["y", "dead"])["mcap"].apply(
        lambda s: s.notna().mean()).unstack()
    cov.columns = ["alive_today", "stopped"]
    print("  share of universe rows with a market cap (fundamentals joined), by year:")
    print((100 * cov).round(0).to_string())
    for h in HORIZONS:
        print(f"  fwd_{h}: missing {u[f'fwd_{h}'].isna().mean():.1%}, stops inside window "
              f"{u[f'delist_{h}'].mean():.1%} (distressed {(u[f'delist_{h}'] & u['distressed_stop']).mean():.2%})")
    print("  sanity market caps ($B):")
    for sym, d in [("AAPL", "2020-12-31"), ("MSFT", "2020-12-31"), ("NVDA", "2024-12-31"), ("JPM", "2024-12-31"),
                   ("TWTR", "2021-12-31"), ("CELG", "2018-12-31"), ("ATVI", "2022-12-30"), ("FB", "2021-12-31")]:
        r = p[(p["symbol"] == sym) & (p["date"] == pd.Timestamp(d))]
        if len(r):
            r = r.iloc[0]
            print(f"    {sym:5s} {d}  mcap {r['mcap'] / 1e9:8.0f}  P/E {1 / r['ep'] if r['ep'] else np.nan:6.1f}  "
                  f"beta {r['beta']:.2f}  cik {r['cik']}  sic {r['sic']}")
        else:
            print(f"    {sym:5s} {d}  (absent)")
    nn = u[["ep", "bm", "fcfp", "ebit_ev", "gpa", "roe", "cfoa", "accruals", "fscore", "altman_z", "beta",
            "issuance", "g_gp3y", "ebit_ev_vs_own", "gap_12m", "cyclical_sic"]].notna().mean()
    print("  feature coverage in universe:", ", ".join(f"{k} {v:.0%}" for k, v in nn.items()))


def main() -> None:
    global LAST, DATA_END
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-prices", action="store_true")
    ap.add_argument("--last", default=str(LAST.date()), help="last decision month-end")
    ap.add_argument("--data-end", default=str(DATA_END.date()), help="no price after this date; 'none' = all")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    LAST = pd.Timestamp(args.last)
    DATA_END = pd.Timestamp("2100-01-01") if args.data_end == "none" else pd.Timestamp(args.data_end)
    if args.rebuild_prices or not all(p.exists() for p in PX.values()):
        sec = pd.read_parquet(SECURITIES)
        sec = sec[(sec["kind"] == "stock") | (sec["sec_id"] == "SPY")]
        build_prices(sec)
    p = build_panel()
    p.to_parquet(args.out, index=False)
    report(p)


if __name__ == "__main__":
    main()
