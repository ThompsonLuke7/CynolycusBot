"""Weekly shadow log for the runner rule (runner@1). Research only: no orders, no account access.

Main group ("story"), confirmed on 2017-2023 data the study had never used: the latest report beat estimates and
quarterly sales are up 20% or more on the year. Buy the 0.35-delta monthly call. The narrower "three" group (also a price
leader among strong lookalikes) failed that test and is logged only for comparison. Study:
research/big_win_runners_2026-12-30. Runs after run.py, on the bars that run saved.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from signals.events.forward_guidance.data.sec_client import SecClient
from signals.events.sec_fundamentals import METRIC_TAGS, extract_quarterly_facts
from strategies.big_win_shadow import run as weekly

STUDY = weekly.REPO / "research" / "big_win_runners_2026-12-30"
DATA = weekly.REPO / "Data" / "research" / "big_win_runners"
LEDGER = DATA / "forward"
EARNINGS = weekly.REPO / "signals/news/data/processed/yahoo_earnings_events.parquet"
CIK_LIST = weekly.REPO / "Data/raw/sec_companyfacts/_meta/company_tickers.json"
VERSION, MAX_REPORT_AGE = "runner@2", 100
PRIMARY_DELTA = 0.35


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, STUDY / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def latest_reports(d: pd.Timestamp, symbols: list[str]) -> pd.DataFrame:
    """Latest report per stock usable at the close of `d`: beat or miss, no older than 100 days."""
    e = pd.read_parquet(EARNINGS)
    newest = e[e.reported_eps.notna()].available_date.max()
    if (d - newest).days > 10:
        raise RuntimeError(f"earnings table stops at {newest.date()}; refusing to judge stories on stale data")
    e = e[e.ticker.isin(symbols) & e.reported_eps.notna() & (e.available_date <= d)]
    e = e.sort_values("available_date").drop_duplicates("ticker", keep="last")
    e = e[(d - e.available_date).dt.days <= MAX_REPORT_AGE]
    e["surp"] = np.where(e.eps_estimate.notna(), np.sign(e.reported_eps - e.eps_estimate), np.nan)
    return e.set_index("ticker")[["available_date", "surp"]]


def sales_only(facts: dict) -> dict:
    """The same SEC document with every line but sales dropped, because parsing all of them takes minutes."""
    return {"facts": {ns: {k: v for k, v in tags.items() if k in METRIC_TAGS["revenue"]}
                      for ns, tags in facts.get("facts", {}).items()}}


def sales_growth(d: pd.Timestamp, beats: list[str]) -> tuple[pd.DataFrame, int]:
    """Latest quarterly sales versus a year earlier, from filings public before `d`. Uses data.sec.gov only."""
    ctx, facts, failed = _load("rn_ctx", "02_context.py"), [], 0
    ids = pd.DataFrame(json.loads(CIK_LIST.read_text()).values())
    ids = ids[ids.ticker.isin(beats)].drop_duplicates("ticker")

    def read(part: pd.DataFrame) -> tuple[list[pd.DataFrame], int]:
        client, got, bad = SecClient(user_agent="research-client/1.0", min_interval_s=.5), [], 0
        for t, cik in zip(part.ticker, part.cik_str):
            try:
                q = extract_quarterly_facts(sales_only(client.companyfacts(cik)), t, str(cik))
            except Exception as exc:  # noqa: BLE001 - counted, and the run is refused when too many fail
                bad += "404" not in str(exc)         # 404 = the company files no machine-readable accounts
                continue
            if len(q):
                got.append(q[pd.to_datetime(q.available_at) < d])
        return got, bad

    with ThreadPoolExecutor(3) as pool:              # at most 6 requests a second; SEC allows 10
        for got, bad in pool.map(read, [ids.iloc[i::3] for i in range(3)]):
            facts, failed = facts + got, failed + bad
    if failed > .1 * len(beats) or not facts:
        raise RuntimeError(f"SEC data failed for {failed} of {len(beats)} stocks; refusing a partial log")
    rev = ctx.revenue(set(beats), pd.concat(facts)).sort_values("at").drop_duplicates("ticker", keep="last")
    rev = rev[(d - rev["at"]).dt.days <= 200]
    return rev.rename(columns=dict(ticker="k"))[["k", "revg"]], len(beats) - len(ids)


def flags(d: pd.Timestamp, names: list[str], work: Path) -> pd.DataFrame:
    """One row per liquid stock with the study's setup flags, computed at the close of `d`."""
    b, ctx = weekly._load("rn_build", "02_build.py"), _load("rn_ctx", "02_context.py")
    b.O = work
    F, _, c, rc, _ = b.stock_feats()
    lr = np.log(c).diff()
    sig = (lr.rolling(20, min_periods=16).std() + lr.rolling(60, min_periods=48).std()) / 2 * 252 ** .5
    x = pd.DataFrame(dict(d=d, symbol=[s for s in names if s in c and 5 <= rc.at[d, s] < 10000]))
    x["S"], x["sig"] = x.symbol.map(rc.loc[d]), x.symbol.map(sig.loc[d])
    x = x[x.sig.between(.05, 4)].reset_index(drop=True)
    x["k"] = x.symbol.str.replace(".", "-", regex=False)
    x = x.join(latest_reports(d, list(x.k)), on="k")
    rev, unmapped = sales_growth(d, sorted(x.k[x.surp > 0]))
    print(f"beats: {(x.surp > 0).sum()}, with sales growth: {len(rev)}, no SEC id: {unmapped}")
    x = x.merge(rev, on="k", how="left")
    x["surpct"] = x["phr"] = np.nan                  # group averages of these are not part of the rule
    x = x.merge(ctx.groups(x, c, lr)[["symbol", "g_r60", "peers"]], on="symbol", how="left")
    for k in ("r60", "hi52", "e50", "e200", "hi20", "volr", "volr5"):
        x[k] = x.symbol.map(F[k].loc[d])
    x["q60"], x["qg"] = x.r60.rank(pct=True), x.g_r60.rank(pct=True)
    x["leader"] = (x.q60 >= .8) & (x.hi52 >= .9) & (x.e50 > 0)
    x["hot"] = x.qg >= .8
    x["story"] = (x.surp > 0) & (x.revg >= .2)
    x["start"] = (x.hi20 > 0) & (x.volr >= 1.5)
    x["three"] = x.leader & x.hot & x.story
    x["all4"] = x.three & x.start
    return x


def contracts(x: pd.DataFrame, d: pd.Timestamp, exp: pd.Timestamp, rpm: int) -> pd.DataFrame:
    """Same contract choice as the study: nearest asked strike per delta with at least 50 traded that day."""
    f, w = weekly._load("rn_fetch", "01_fetch.py"), _load("rn_wide", "01_fetch_wide.py")
    T, want = (exp - d).days / 365, []
    for t in x.itertuples():
        for dl, ks in w.asked(t.S, t.sig, T).items():
            for k in ks:
                z = abs(np.log(k / w.k_of(t.S, t.sig, T, dl))) / (t.sig * T ** .5)
                want.append((t.symbol, dl, k, z, f"{t.symbol.replace('.', '')}{exp:%y%m%d}C{int(round(k * 1000)):08d}"))
    q = pd.DataFrame(want, columns=["symbol", "delta", "K", "z", "option"])
    sy, rows = sorted(q.option.unique()), []
    for i in range(0, len(sy), 100):
        rows += f.get("https://data.alpaca.markets/v1beta1/options/bars",
                      dict(symbols=",".join(sy[i:i + 100]), timeframe="1Day", start=str(d.date()),
                           end=str((d + pd.Timedelta(days=1)).date()), limit=10000), rpm)
    o = pd.DataFrame(rows, columns=f.C)
    o = o[(o.d == str(d.date())) & (o.v >= 50)].set_index("sym")
    q = q[q.option.isin(o.index) & (q.z <= .25)].sort_values("z", kind="stable").drop_duplicates(["symbol", "delta"])
    q["prem0"], q["vol0"] = q.option.map(o.vw), q.option.map(o.v)
    return q.drop(columns="z")


def score(d: pd.Timestamp, ent: pd.Timestamp, rpm: int) -> pd.DataFrame:
    f = weekly._load("rn_fetch", "01_fetch.py")
    work = weekly.DATA / "runs" / str(d.date())
    if not (work / "stock_all.parquet").exists():
        raise RuntimeError(f"no bars saved for {d.date()}; run strategies.big_win_shadow.run first")
    exp = weekly.expiry_for(ent, f)
    x = flags(d, weekly.liquid_symbols(d, f, rpm), work)
    x = x.merge(contracts(x, d, exp, rpm), on="symbol", how="inner")
    if x.symbol.nunique() < 300:
        raise RuntimeError(f"only {x.symbol.nunique()} stocks with options; refusing a partial log")
    x["ent"], x["exp"] = ent, exp
    x["primary"] = x.story & (x.delta == PRIMARY_DELTA)
    return x


def settle_week(x: pd.DataFrame, rpm: int) -> pd.DataFrame:
    """After expiry: hold and trend-exit multiples of the entry cost, with the study's own path and cost code."""
    f, legs, pol = weekly._load("rn_fetch", "01_fetch.py"), _load("rn_legs", "03_legs.py"), _load("rn_pol", "04_policies.py")
    d, exp = x.d.iloc[0], x.exp.iloc[0]
    end, px = str((exp + pd.Timedelta(days=1)).date()), {}
    names, opts = sorted(x.symbol.unique()) + ["SPY"], sorted(x.option.unique())
    for adj in ("raw", "all"):
        rows = []
        for i in range(0, len(names), 100):
            rows += f.get("https://data.alpaca.markets/v2/stocks/bars",
                          dict(symbols=",".join(names[i:i + 100]), timeframe="1Day",
                               start=str((d - pd.Timedelta(days=400)).date()), end=end, adjustment=adj, feed="sip",
                               limit=10000), rpm)
        q = pd.DataFrame(rows, columns=f.C)
        q["d"] = pd.to_datetime(q.d)
        px[adj] = {k: q.pivot_table(index="d", columns="sym", values=k) for k in ("c", "vw")}
    rows = []
    for i in range(0, len(opts), 100):
        rows += f.get("https://data.alpaca.markets/v1beta1/options/bars",
                      dict(symbols=",".join(opts[i:i + 100]), timeframe="1Day", start=str(d.date()), end=end,
                           limit=10000), rpm)
    bars = DATA / "forward" / "bars" / str(d.date()) / f"{exp.date()}.parquet"
    bars.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=f.C).to_parquet(bars)
    c, rc, vw = px["all"]["c"], px["raw"]["c"], px["raw"]["vw"]
    plan = x.drop_duplicates("symbol")[["d", "ent", "exp", "symbol", "S", "sig"]].assign(T=(exp - d).days / 365)
    r, m, v = legs.one((str(bars), plan[plan.symbol.isin(c.columns)], c, rc, vw, c.index[c.SPY.notna()]))
    r = r[r.fill].copy()
    i = r.mi.astype(int).values
    m, v, n = m[i], v[i], r.n.values.astype(int)
    bid = m * (1 - np.clip(pol.hs(np.nan_to_num(m), np.maximum(v, 10)), 0, .6))
    cost = r.ep.values * (1 + pol.hs(r.ep.values, r.evol.values))
    up, days = (c > c.ewm(span=20).mean()), c.index[c.SPY.notna()]
    out = []
    for j, (sym, ent) in enumerate(zip(r.symbol, r.ent)):
        above = up[sym].reindex(days[(days >= ent) & (days <= exp)]).values.astype(bool)
        armed = np.maximum.accumulate(above)
        broke = np.where(armed[1:] & ~above[1:])[0]
        sell = min(broke[0] + 2, n[j] - 1) if len(broke) else n[j] - 1      # the session after the close below
        out.append((bid[j, n[j] - 1] / cost[j], bid[j, sell] / cost[j], sell))
    r["hold"], r["trail"], r["t_exit"] = np.array(out, dtype=float).T
    keep = ["symbol", "delta", "ep", "peak", "t_peak", "hold", "trail", "t_exit"]
    return x.merge(r[keep], on=["symbol", "delta"], how="left")


def settle(now: datetime, rpm: int) -> None:
    for path in sorted(LEDGER.glob("20??-??-??.parquet")):
        done, x = LEDGER / "settled" / path.name, pd.read_parquet(path)
        if done.exists() or pd.Timestamp(now.date()) <= x.exp.iloc[0]:
            continue
        done.parent.mkdir(parents=True, exist_ok=True)
        settle_week(x, rpm).to_parquet(done)
        print(f"settled {path.stem}")


def report() -> None:
    fs = sorted((LEDGER / "settled").glob("*.parquet"))
    if not fs:
        print("nothing settled yet")
        return
    x = pd.concat(map(pd.read_parquet, fs))
    x = x[x.before_entry & x.hold.notna()]
    for dl, g in x.groupby("delta", sort=False):
        for name, y in (("story", g[g.story]), ("no story", g[~g.story & g.surp.notna()]), ("hot leaders with a story", g[g.three])):
            print(f"delta {dl} {name}: n={len(y)} trend exit={y.trail.mean() - 1:+.2f} hold={y.hold.mean() - 1:+.2f} "
                  f"reached 5x={(y.peak >= 5).mean():.2f}")


def show(x: pd.DataFrame) -> None:
    y = x[x.primary].sort_values("symbol")
    print(f"{x.symbol.nunique()} stocks, {len(y)} story calls, {int(y.three.sum())} of them hot leaders")
    print(y[["symbol", "S", "delta", "K", "exp", "prem0", "revg", "three", "peers"]].round(2).to_string(index=False))


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--replay", type=pd.Timestamp)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rpm", type=int, default=120)
    a, now = ap.parse_args(), datetime.now(weekly.ET)
    if a.replay is not None:
        ent = weekly.sessions(str(a.replay.date()), str((a.replay + pd.Timedelta(days=7)).date()))[1]
        x = score(a.replay, ent, a.rpm)
        x.to_parquet(weekly.DATA / "runs" / str(a.replay.date()) / "runner.parquet")
        show(x)
    if a.report:
        report()
    if a.auto:
        settle(now, a.rpm)
        d, ent = weekly.due_decision(now)
        path = LEDGER / f"{d.date()}.parquet"
        if d < weekly.FORWARD_FROM or path.exists():
            print(f"decision {d.date()}: {'before the forward start' if d < weekly.FORWARD_FROM else 'already logged'}")
            return
        x, done = score(d, ent, a.rpm), datetime.now(weekly.ET)
        x["version"], x["logged_at"] = VERSION, done.isoformat()
        x["before_entry"] = done < datetime(ent.year, ent.month, ent.day, 9, 30, tzinfo=weekly.ET)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        x.to_parquet(tmp)
        os.replace(tmp, path)
        show(x)


if __name__ == "__main__":
    main()
