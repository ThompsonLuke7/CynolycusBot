"""01: Does a low P/E mean something different for cyclical companies? Exploratory, pre-registered 2026-12-01.

Question (user, 2026-12-01): "the cyclical memory stocks having a low P/E isn't a good thing". Practitioner lore
(Lynch): a cyclical's trailing P/E is lowest at the earnings peak, because the market prices mid-cycle
earnings, not peak earnings. No peer-reviewed backtest of this was found (README section 2), so it is tested here.

Decision dates: last session of each month, 2017-01 .. 2025-08. The 12-month forward window therefore ends by
2026-08, before the sealed Oct-Nov 2026 test period. Features use only facts whose available_at (SEC filed
date) is strictly before the decision date. Outcome: forward 3/6/12-month total return from the close of the
decision date, minus that date's cross-sectional median.

Universe per date: companies in sec_quarterly_facts with a market cap and a TTM net income, raw close >= $3,
top 1,000 by 63-session median dollar volume (raw close x SIP volume). Today's tickers only, so it is
survivor-shaped. Cyclicals that peaked on a low P/E and then died are missing, which makes cheap cyclicals look
BETTER than they were, i.e. the bias works against H1.

Definitions (fixed before the run):
  mcap       = diluted weighted-average shares from the latest filing before d (basic if diluted is absent)
               x raw close on the filing date x adjusted-close ratio (filing date -> d). Filings restate share
               counts for splits made before the filing date, so the raw close on that date is on the same
               basis; the adjusted ratio carries the value through any later split.
  ep         = TTM net income / mcap (4 consecutive as-first-reported quarters). P/E = 1 / ep.
  ep_norm    = 4 x mean quarterly net income over the trailing 20 quarters (>= 16 present) / mcap.
  opm_vs_mid = mean operating margin of the last 4 quarters minus the trailing 20-quarter mean (>= 16):
               how far above its own "mid-cycle" margin the company is running.
  cyc        = std of quarterly operating margin (clipped to [-1, 1]) over the trailing 12 quarters (>= 10).
  cyc_rev    = std of quarterly YoY revenue growth (clipped to [-1, 3]) over the trailing 12 quarters (>= 10).
  Terciles are formed per date among universe names with ep > 0 and the cyclicality measure present.

Hypotheses (signs fixed in advance):
  P1 (primary) 12m: mean over dates of [IC(ep) in the top cyc tercile - IC(ep) in the bottom tercile] < 0.
               IC = Spearman rank correlation with forward excess return, ep > 0 names, >= 30 names per cell.
  S1           12m, top tercile: IC(ep_norm) - IC(ep) > 0 (normalised earnings beat trailing for cyclicals).
  S2           12m, top tercile: IC(opm_vs_mid) < 0 (running above mid-cycle margins -> lower forward return).
  S3           P1 at 3m and 6m.
  R1           P1 with cyc_rev terciles.

POST-HOC, added after run 1 (2026-12-01). Run 1 showed `cyc` measures SEASONALITY, not the business cycle: its
top tercile was INTU (tax season), utilities (weather), MTN (ski season), insurance brokers. E1 repeats P1, S1,
S2 with a seasonality-free measure. It was chosen after seeing run 1, so it is exploratory and cannot confirm.
  cyc_ttm    = std over the trailing 20 quarters (>= 16) of the trailing-4-quarter mean operating margin.
  E1         P1/S1/S2/S3 with cyc_ttm terciles, same signs.
CIs: block bootstrap over decision dates, 2,000 draws, seed 7. Blocks are calendar years for 12m (block length
>= horizon) and half-years for 3m/6m (project convention). MDE = 2.8 x bootstrap SE (80% power, 5% two-sided).

    .venv/bin/python research/fundamentals_2026-12-01/01_cyclical_pe.py
"""
from __future__ import annotations

import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[2]
FACTS = REPO / "Data" / "research" / "fundamentals" / "sec_quarterly_facts.parquet"
RAW_CF = REPO / "Data" / "raw" / "sec_companyfacts"
ADJ = REPO / "Data" / "research" / "bars_1d_sip_adj"
RAW_DAILY = REPO / "Data" / "research" / "bars_1m_ext_sip_adj" / "daily_raw"
OUT_DIR = Path(__file__).resolve().parent
PANEL_OUT = REPO / "Data" / "research" / "fundamentals" / "exp01_cyclical_pe_panel.parquet"
FIRST, LAST = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-08-31")
HORIZONS = {"3m": 3, "6m": 6, "12m": 12}
TOP_N, MIN_PX, MIN_CELL, SEED, N_BOOT = 1000, 3.0, 30, 7, 2000
SHARE_TAGS = ("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic")
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
SLOT_DAYS = 91.31


# ---------------------------------------------------------------- fundamentals (quarterly, PIT)
def _ticker_quarterly(g: pd.DataFrame) -> pd.DataFrame:
    """Rolling per-filing features on a regular quarter grid; missing quarters stay missing."""
    g = g.sort_values("period_end").copy()
    # A row's features use earlier rows, so it is usable only once every earlier row has been filed.
    g["avail"] = g["available_at"].cummax()
    g["slot"] = np.round((g["period_end"] - g["period_end"].iloc[0]).dt.days / SLOT_DAYS).astype(int)
    g = g.drop_duplicates("slot", keep="last").set_index("slot").reindex(range(int(g["slot"].max()) + 1))
    rev, oi, ni = g["revenue"], g["operating_income"], g["net_income"]
    opm = (oi / rev.where(rev > 0)).clip(-1, 1)
    prev_rev = rev.shift(4)
    rev_yoy = (rev / prev_rev.where(prev_rev > 0) - 1).clip(-1, 3)
    out = pd.DataFrame({
        "period_end": g["period_end"], "avail": g["avail"],
        "ni_ttm": ni.rolling(4, min_periods=4).sum(),
        "ni_norm": ni.rolling(20, min_periods=16).mean() * 4,
        "opm_vs_mid": opm.rolling(4, min_periods=4).mean() - opm.rolling(20, min_periods=16).mean(),
        "cyc": opm.rolling(12, min_periods=10).std(),
        "cyc_rev": rev_yoy.rolling(12, min_periods=10).std(),
        "cyc_ttm": opm.rolling(4, min_periods=4).mean().rolling(20, min_periods=16).std(),
    })
    return out.dropna(subset=["avail"])


def quarterly_features() -> pd.DataFrame:
    fa = pd.read_parquet(FACTS, columns=["ticker", "cik", "metric", "period_end", "value", "available_at"])
    fa = fa[fa["metric"].isin(["revenue", "operating_income", "net_income"])]
    wide = fa.pivot_table(index=["ticker", "period_end"], columns="metric", values="value", aggfunc="first")
    avail = fa.groupby(["ticker", "period_end"])["available_at"].max()
    q = wide.join(avail).reset_index()
    frames = [_ticker_quarterly(g).assign(ticker=t) for t, g in q.groupby("ticker", sort=False)]
    return pd.concat(frames, ignore_index=True)


def _shares_one(args: tuple[str, str]) -> pd.DataFrame | None:
    ticker, cik = args
    p = RAW_CF / f"CIK{cik}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        gaap = json.load(fh).get("facts", {}).get("us-gaap", {})
    rows = []
    for rank, tag in enumerate(SHARE_TAGS):
        for v in gaap.get(tag, {}).get("units", {}).get("shares", []):
            if v.get("form") in FORMS and v.get("start") and v.get("filed"):
                rows.append((rank, v["start"], v["end"], v["filed"], float(v["val"])))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["rank", "start", "end", "filed", "val"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna()
    df["days"] = (df["end"] - df["start"]).dt.days
    df = df[(df["days"].between(80, 100) | df["days"].between(350, 380)) & (df["val"] > 0)]
    # As first reported: each period's count from the earliest filing carrying it.
    df = df.sort_values(["filed", "rank"]).drop_duplicates(["start", "end"], keep="first")
    # What a reader of each filing knows: its most recent period, the shortest duration on ties.
    df = df.sort_values(["filed", "end", "days"], ascending=[True, True, False]).drop_duplicates("filed", keep="last")
    return df.assign(ticker=ticker)[["ticker", "filed", "end", "val"]].rename(columns={"val": "shares"})


def shares_table(ticker_cik: pd.DataFrame) -> pd.DataFrame:
    with Pool(8) as pool:
        frames = pool.map(_shares_one, list(ticker_cik.itertuples(index=False, name=None)), chunksize=16)
    return pd.concat([f for f in frames if f is not None], ignore_index=True)


# ---------------------------------------------------------------- prices
def _et_date(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)


def price_matrices(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Adjusted close, raw close, raw dollar volume; index = ET session date, columns = ticker."""
    adj = {}
    for t in tickers:
        p = ADJ / f"{t}.parquet"
        if p.exists():
            b = pd.read_parquet(p, columns=["timestamp", "close"])
            adj[t] = pd.Series(b["close"].values, index=_et_date(b["timestamp"]))
    adj = pd.DataFrame(adj).sort_index()
    raw = ds.dataset(RAW_DAILY, format="parquet").to_table(
        filter=ds.field("symbol").isin(tickers), columns=["symbol", "timestamp", "close", "volume"]).to_pandas()
    raw["date"] = _et_date(raw["timestamp"])
    raw = raw.drop_duplicates(["symbol", "date"], keep="last")
    rc = raw.pivot(index="date", columns="symbol", values="close").sort_index()
    dv = (raw.assign(dv=raw["close"] * raw["volume"])
             .pivot(index="date", columns="symbol", values="dv").sort_index())
    return adj, rc, dv


# ---------------------------------------------------------------- panel
def build_panel() -> pd.DataFrame:
    qf = quarterly_features()
    tc = pd.read_parquet(FACTS, columns=["ticker", "cik"]).drop_duplicates("ticker")
    sh = shares_table(tc)
    tickers = sorted(set(qf["ticker"]) & set(sh["ticker"]))
    adj, rc, dv = price_matrices(tickers + ["SPY"])
    cal = adj["SPY"].dropna().index
    month_ends = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()
    decisions = month_ends[(month_ends >= FIRST) & (month_ends <= LAST)].values
    adj_s, rc_s = adj.stack(), rc.stack()
    dv63_s = dv.rolling(63, min_periods=40).median().stack()

    # anchor each share filing to the first session on/after its filed date
    sh = sh[sh["ticker"].isin(tickers)].copy()
    sh["filed"] = sh["filed"].astype("datetime64[ns]")
    pos = cal.searchsorted(sh["filed"].values)
    sh = sh[pos < len(cal)].copy()
    sh["anchor"] = cal[pos[pos < len(cal)]]
    a_idx = pd.MultiIndex.from_arrays([sh["anchor"], sh["ticker"]])
    sh["raw_a"] = rc_s.reindex(a_idx).values
    sh["adj_a"] = adj_s.reindex(a_idx).values
    sh = sh.dropna(subset=["raw_a", "adj_a"])
    qf["avail"] = qf["avail"].astype("datetime64[ns]")

    rows = []
    for d in pd.to_datetime(decisions):
        base = pd.DataFrame({"ticker": tickers})
        base["date"] = d
        rows.append(base)
    panel = pd.concat(rows, ignore_index=True).sort_values("date")
    panel["date"] = panel["date"].astype("datetime64[ns]")
    panel = pd.merge_asof(panel, qf.sort_values("avail"), left_on="date", right_on="avail", by="ticker",
                          allow_exact_matches=False, direction="backward")
    panel = pd.merge_asof(panel.sort_values("date"), sh.sort_values("filed")[["ticker", "filed", "shares", "raw_a", "adj_a"]],
                          left_on="date", right_on="filed", by="ticker", allow_exact_matches=False, direction="backward")
    idx = pd.MultiIndex.from_arrays([panel["date"], panel["ticker"]])
    panel["adj_d"] = adj_s.reindex(idx).values
    panel["raw_d"] = rc_s.reindex(idx).values
    panel["dv63"] = dv63_s.reindex(idx).values
    panel["mcap"] = panel["shares"] * panel["raw_a"] * panel["adj_d"] / panel["adj_a"]
    panel["ep"] = panel["ni_ttm"] / panel["mcap"]
    panel["ep_norm"] = panel["ni_norm"] / panel["mcap"]

    # forward returns month-end to month-end
    me = pd.DatetimeIndex(month_ends.values)
    for name, h in HORIZONS.items():
        fwd_date = pd.Series(me[np.minimum(me.searchsorted(panel["date"]) + h, len(me) - 1)], index=panel.index)
        ok = me.searchsorted(panel["date"]) + h < len(me)
        fidx = pd.MultiIndex.from_arrays([fwd_date, panel["ticker"]])
        panel[f"fwd_{name}"] = np.where(ok, adj_s.reindex(fidx).values / panel["adj_d"] - 1, np.nan)

    uni = panel.dropna(subset=["mcap", "ni_ttm", "dv63", "raw_d"])
    uni = uni[(uni["raw_d"] >= MIN_PX) & (uni["mcap"] > 0)]
    uni = uni[uni.groupby("date")["dv63"].rank(ascending=False, method="first") <= TOP_N].copy()
    for name in HORIZONS:
        uni[f"xs_{name}"] = uni[f"fwd_{name}"] - uni.groupby("date")[f"fwd_{name}"].transform("median")
    return uni


# ---------------------------------------------------------------- statistics
def _block_key(dates: pd.Series, horizon: str) -> pd.Series:
    return dates.dt.year if horizon == "12m" else dates.dt.year * 2 + (dates.dt.month > 6)


def block_stats(per_date: pd.Series, horizon: str) -> tuple[float, float, float, float]:
    """mean, 2.5%, 97.5%, SE of the mean of a per-date statistic, block-bootstrapped over dates."""
    s = per_date.dropna()
    keys = _block_key(pd.Series(s.index, index=s.index), horizon)
    grp = s.groupby(keys.values)
    sums, cnts = grp.sum().values, grp.count().values
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        k = rng.integers(0, len(sums), len(sums))
        boots[i] = sums[k].sum() / cnts[k].sum()
    return float(s.mean()), *np.percentile(boots, [2.5, 97.5]), float(boots.std())


def ic_by_tercile(uni: pd.DataFrame, feat: str, cyc_col: str, horizon: str) -> pd.DataFrame:
    # Terciles are formed BEFORE filtering on `feat`, so every feature is compared on the same members.
    d = uni[(uni["ep"] > 0) & uni[cyc_col].notna() & uni[f"xs_{horizon}"].notna()].copy()
    d["terc"] = d.groupby("date")[cyc_col].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    d = d[d[feat].notna()]
    out = {}
    for (date, t), g in d.groupby(["date", "terc"]):
        if len(g) >= MIN_CELL:
            out[(date, int(t))] = g[feat].corr(g[f"xs_{horizon}"], method="spearman")
    return pd.Series(out).unstack()


def quintile_spread(uni: pd.DataFrame, feat: str, cyc_col: str, horizon: str) -> pd.DataFrame:
    """Mean excess return of the top-fifth minus the bottom-fifth by `feat`, within each cyclicality tercile."""
    d = uni[(uni["ep"] > 0) & uni[cyc_col].notna() & uni[f"xs_{horizon}"].notna()].copy()
    d["terc"] = d.groupby("date")[cyc_col].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    d["q"] = d.groupby(["date", "terc"])[feat].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    m = d.groupby(["date", "terc", "q"])[f"xs_{horizon}"].mean().unstack("q")
    return (m[4] - m[0]).unstack("terc")


def fmt(name: str, st: tuple[float, float, float, float]) -> str:
    m, lo, hi, se = st
    return f"{name:<58} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  MDE {2.8 * se:.3f}"


def main() -> None:
    uni = build_panel()
    uni.to_parquet(PANEL_OUT, index=False)
    lines = []
    p = lines.append
    p(f"Panel: {len(uni):,} rows, {uni['ticker'].nunique():,} tickers, {uni['date'].nunique()} month-ends "
      f"{uni['date'].min().date()}..{uni['date'].max().date()}")
    p(f"  ep>0 share {100 * (uni['ep'] > 0).mean():.0f}%; cyc present {100 * uni['cyc'].notna().mean():.0f}%; "
      f"cyc_rev present {100 * uni['cyc_rev'].notna().mean():.0f}%; ep_norm present {100 * uni['ep_norm'].notna().mean():.0f}%")
    for h in HORIZONS:
        p(f"  fwd_{h} missing (bars end before horizon: acquired/delisted/ticker change): "
          f"{100 * uni[f'fwd_{h}'].isna().mean():.1f}%")
    p("\nSanity: market cap ($B) vs public figures")
    for t, d in [("AAPL", "2020-12-31"), ("MSFT", "2020-12-31"), ("NVDA", "2024-12-31"), ("MU", "2024-12-31"),
                 ("META", "2024-12-31"), ("GOOGL", "2024-12-31"), ("JPM", "2024-12-31"), ("XOM", "2024-12-31")]:
        r = uni[(uni["ticker"] == t) & (uni["date"] == pd.Timestamp(d))]
        if len(r):
            r = r.iloc[0]
            p(f"  {t:<6}{d}  mcap {r['mcap'] / 1e9:8.0f}  TTM P/E {1 / r['ep'] if r['ep'] > 0 else float('nan'):6.1f}"
              f"  cyc {r['cyc']:.3f}")
    measures = {"cyc": "pre-registered, std of quarterly margin",
                "cyc_rev": "R1, std of YoY revenue growth",
                "cyc_ttm": "E1 POST-HOC, std of trailing-12m margin over 5y"}
    for cyc_col, desc in measures.items():
        d0 = uni[(uni["ep"] > 0) & uni[cyc_col].notna()]
        rk = d0.groupby("date")[cyc_col].rank(pct=True)
        p(f"\nTerciles by {cyc_col} ({desc}); names most often in each:")
        p("  most cyclical:  " + ", ".join(f"{t}({n})" for t, n in d0[rk > 2 / 3]["ticker"].value_counts().head(25).items()))
        p("  least cyclical: " + ", ".join(f"{t}({n})" for t, n in d0[rk <= 1 / 3]["ticker"].value_counts().head(25).items()))

    p("\n=== Rank IC with forward excess return, ep > 0 names (T0 = least cyclical, T2 = most cyclical) ===")
    for cyc_col in measures:
        for h in HORIZONS:
            ic = ic_by_tercile(uni, "ep", cyc_col, h)
            if ic.shape[1] < 3:
                continue
            tag = {"cyc": "", "cyc_rev": " [R1 cyc_rev]", "cyc_ttm": " [E1 cyc_ttm, post-hoc]"}[cyc_col]
            p(f"\n-- {h}{tag}: {len(ic)} dates")
            for t in (0, 1, 2):
                p(fmt(f"IC(ep) in T{t}", block_stats(ic[t], h)))
            label = {"cyc": "P1" if h == "12m" else "S3", "cyc_rev": "R1", "cyc_ttm": "E1"}[cyc_col]
            p(fmt(f"{label}: IC(ep) T2 - T0   (H: < 0)", block_stats(ic[2] - ic[0], h)))
            qs = quintile_spread(uni, "ep", cyc_col, h)
            for t in (0, 2):
                p(fmt(f"  cheapest-fifth minus dearest-fifth excess return, T{t}", block_stats(qs[t], h)))

    for cyc_col, label in (("cyc", "S1/S2"), ("cyc_ttm", "E1 S1/S2, post-hoc")):
        p(f"\n=== {label} (12m, most cyclical tercile T2 by {cyc_col}) ===")
        ic_ep = ic_by_tercile(uni, "ep", cyc_col, "12m")
        ic_norm = ic_by_tercile(uni, "ep_norm", cyc_col, "12m")
        ic_mid = ic_by_tercile(uni, "opm_vs_mid", cyc_col, "12m")
        p(fmt("IC(ep_norm) in T2", block_stats(ic_norm[2], "12m")))
        p(fmt("S1: IC(ep_norm) - IC(ep) in T2   (H: > 0)", block_stats((ic_norm[2] - ic_ep[2]).dropna(), "12m")))
        p(fmt("S2: IC(opm_vs_mid) in T2   (H: < 0)", block_stats(ic_mid[2], "12m")))
        p(fmt("    IC(opm_vs_mid) in T0 (reference)", block_stats(ic_mid[0], "12m")))

    p("\n=== Illustration only (one company, ~3 cycles): MU ===")
    mu = uni[(uni["ticker"] == "MU") & (uni["date"].dt.month.isin([2, 5, 8, 11]))]
    p(f"  {'date':<11}{'TTM P/E':>8}{'norm P/E':>9}{'margin vs mid':>14}{'fwd 12m':>9}{'excess':>8}")
    for _, r in mu.iterrows():
        pe = 1 / r["ep"] if r["ep"] > 0 else float("nan")
        npe = 1 / r["ep_norm"] if r["ep_norm"] and r["ep_norm"] > 0 else float("nan")
        p(f"  {str(r['date'].date()):<11}{pe:8.1f}{npe:9.1f}{r['opm_vs_mid']:+14.2f}{r['fwd_12m']:+9.0%}{r['xs_12m']:+8.0%}")
    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "01_results.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
