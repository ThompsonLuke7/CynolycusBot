"""Weekly big-win shadow book. Research only: no orders, no account access. See README.md."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import xgboost as xgb

from core.calendar.us_market_calendar import is_trading_day

REPO = Path(__file__).resolve().parents[2]
STUDY = REPO / "research" / "big_win_book_2026-12-30"
DATA = REPO / "Data" / "research" / "big_win_book"
FROZEN, LEDGER = DATA / "frozen", DATA / "forward"
ET = ZoneInfo("America/New_York")
VERSION, FORWARD_FROM = "bigwin@1", pd.Timestamp("2026-12-31")
KINDS = ("ATM", "OTM")


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, STUDY / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([d for d in pd.date_range(start, end) if is_trading_day(d.date())])


def due_decision(now: datetime) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Most recent completed last-session-of-a-week, and the session after it."""
    today = pd.Timestamp(now.date())
    s = sessions(str((today - timedelta(days=15)).date()), str((today + timedelta(days=10)).date()))
    done = [d for d in s if d < today or (d == today and now.hour >= 17)]
    for d in reversed(done):
        nxt = s[s > d][0]
        if nxt.to_period("W") != d.to_period("W"):
            return d, nxt
    raise RuntimeError("no completed week found")


def expiry_for(entry: pd.Timestamp, f) -> pd.Timestamp:
    for p in pd.period_range(entry, periods=4, freq="M"):
        e = f.third_fri(p)
        if e not in sessions(str((e - pd.Timedelta(days=5)).date()), str(e.date())):
            e = sessions(str((e - pd.Timedelta(days=5)).date()), str(e.date()))[-1]
        if (e - entry).days >= 28:
            return e
    raise RuntimeError("no expiry found")


def train_frozen() -> None:
    """One-time fit with the study's fixed settings on every settled study trade."""
    if (FROZEN / "meta.json").exists():
        raise FileExistsError("frozen models exist; a new fit needs a new version")
    m = _load("bw_model", "03_model.py")
    x = pd.read_parquet(DATA / "dataset.parquet").sort_values(["d", "symbol"])
    x = x[x.pay.notna()]
    X = [c for c in x if c not in m.NOT]
    FROZEN.mkdir(parents=True, exist_ok=True)
    for k in KINDS:
        tr = x[x.kind == k]
        _, model = m.fit_predict(tr, tr.head(5), X, "double")
        model.save_model(FROZEN / f"{k}.json")
    json.dump(dict(version=VERSION, features=X, rows=len(x), last_expiry=str(x.exp.max().date()),
                   trained_at=datetime.now(ET).isoformat()), open(FROZEN / "meta.json", "w"), indent=1)


def liquid_symbols(d: pd.Timestamp, f, rpm: int) -> list[str]:
    """Top 500 common stocks by dollar volume in the calendar month before the decision."""
    mo = d.to_period("M") - 1
    y = pd.read_parquet(REPO / "Data/research/pit_universe/symbols.parquet")
    y = y[(y.kind == "stock") & (pd.to_datetime(y.last_month, utc=True) >= "2026-06-01")]
    sy, rows = sorted(y.symbol), []
    for i in range(0, len(sy), 200):
        rows += f.get("https://data.alpaca.markets/v2/stocks/bars",
                      dict(symbols=",".join(sy[i:i + 200]), timeframe="1Month", start=str(mo.start_time.date()),
                           end=str(mo.end_time.date()), adjustment="raw", feed="sip", limit=10000), rpm)
    b = pd.DataFrame(rows, columns=f.C)
    b = b[b.c >= 5].assign(dv=lambda q: q.v * q.vw).nlargest(500, "dv")
    if len(b) < 500:
        raise RuntimeError(f"only {len(b)} liquid names for {mo}; refusing a partial universe")
    return sorted(b.sym)


def score(d: pd.Timestamp, ent: pd.Timestamp, rpm: int, reuse: bool = False) -> pd.DataFrame:
    f, b, m = _load("bw_fetch", "01_fetch.py"), _load("bw_build", "02_build.py"), _load("bw_model", "03_model.py")
    exp, work = expiry_for(ent, f), DATA / "runs" / str(d.date())
    work.mkdir(parents=True, exist_ok=True)
    names = liquid_symbols(d, f, rpm)
    # Breadth is measured over the study's names, so keep them in the bar set.
    pool = sorted(set(names) | set(pd.read_parquet(DATA / "universe.parquet").symbol)) + ["SPY", "QQQ", "IWM"]
    for adj in ("raw", "all"):
        if reuse and (work / f"stock_{adj}.parquet").exists():
            continue
        rows = []
        for i in range(0, len(pool), 100):
            rows += f.get("https://data.alpaca.markets/v2/stocks/bars",
                          dict(symbols=",".join(pool[i:i + 100]), timeframe="1Day", start="2022-12-01",
                               end=str(d.date()), adjustment=adj, feed="sip", limit=10000), rpm)
        q = pd.DataFrame(rows, columns=f.C)
        q[q.d <= str(d.date())].to_parquet(work / f"stock_{adj}.parquet")
    b.O = work
    F, mk, c, rc, rvw = b.stock_feats()
    if d not in rc.index or rc.loc[d].notna().sum() < 400:
        raise RuntimeError(f"stock bars for {d.date()} are missing or incomplete")
    px = rc.loc[d]
    want = [(s, px[s]) for s in names if s in px and 5 <= px[s] < 10000]
    syms = set()
    for s, S in want:
        for k in f.strikes(S):
            if k > 0:
                tail = f"{exp:%y%m%d}%s{int(round(k * 1000)):08d}"
                syms.add(s.replace(".", "") + tail % "C")
                if .955 <= k / S <= 1.045:
                    syms.add(s.replace(".", "") + tail % "P")
    syms, rows = sorted(syms), []
    for i in range(0, len(syms), 100):
        rows += f.get("https://data.alpaca.markets/v1beta1/options/bars",
                      dict(symbols=",".join(syms[i:i + 100]), timeframe="1Day", start=str(d.date()),
                           end=str((d + pd.Timedelta(days=1)).date()), limit=10000), rpm)
    o = pd.DataFrame(rows, columns=f.C)
    o = o[o.d == str(d.date())]
    o["K"], o["cp"], o["root"] = o.sym.str[-8:].astype(int) / 1000, o.sym.str[-9], o.sym.str[:-15]
    by, out = dict(tuple(o.groupby("root"))), []
    for s, S in want:
        x = by.get(s.replace(".", ""))
        if x is None:
            continue
        x = b.week_view(x, S)
        calls, P = x[(x.cp == "C") & (x.v >= 10)], x[x.cp == "P"].set_index("K")
        for kind, tgt in (("ATM", 1.0), ("OTM", 1.07)):
            if calls.empty:
                continue
            j = (calls.K / S - tgt).abs().idxmin()
            if abs(calls.K[j] / S - tgt) > .035:
                continue
            out.append(dict(d=d, ent=ent, exp=exp, symbol=s, kind=kind, S=S, K=calls.K[j], prem0=calls.vw[j],
                            ovol=calls.v[j], putv=P.vw.get(calls.K[j], np.nan), cvol=x[x.cp == "C"].v.sum(),
                            pvol=P.v.sum(), option=calls.sym[j]))
    if len(out) < 400:
        raise RuntimeError(f"only {len(out)} option rows for {d.date()}; refusing a partial log")
    x = b.add_features(pd.DataFrame(out), F, mk, rvw)
    x = x[x.iv.notna() & x.rvm.notna()].reset_index(drop=True)
    X = json.load(open(FROZEN / "meta.json"))["features"]
    x[X] = x[X].astype(float)
    for k in KINDS:
        model = xgb.XGBClassifier()
        model.load_model(FROZEN / f"{k}.json")
        i = x.index[x.kind == k]
        x.loc[i, "p"] = model.predict_proba(x.loc[i, X])[:, 1]
    x["ptw"] = x["plr"] = x["p"]                     # arms() expects the study's columns
    for k in KINDS:
        A = m.arms(x[x.kind == k])
        x.loc[x.kind == k, "top10"], x.loc[x.kind == k, "book"] = A["MODEL10"], A["BOOK"]
    x["rank"] = x.groupby("kind").p.rank(ascending=False, method="first")
    return x.drop(columns=["ptw", "plr"])


def decide(now: datetime, rpm: int) -> None:
    d, ent = due_decision(now)
    path = LEDGER / f"{d.date()}.parquet"
    if d < FORWARD_FROM or path.exists():
        print(f"decision {d.date()}: {'before the forward start' if d < FORWARD_FROM else 'already logged'}")
        return
    x = score(d, ent, rpm)
    logged = datetime.now(ET)
    x["version"], x["logged_at"] = VERSION, logged.isoformat()
    x["before_entry"] = logged < datetime(ent.year, ent.month, ent.day, 9, 30, tzinfo=ET)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    x.to_parquet(tmp)
    os.replace(tmp, path)
    show(x)


def show(x: pd.DataFrame) -> None:
    cols = ["symbol", "S", "K", "exp", "prem0", "p", "rank", "cheap", "started", "book"]
    for k in KINDS:
        print(f"{k}\n" + x[(x.kind == k) & (x.top10 | x.book)].sort_values("rank")[cols].round(3).to_string(index=False))


def settle(now: datetime, rpm: int) -> None:
    f, b = _load("bw_fetch", "01_fetch.py"), _load("bw_build", "02_build.py")
    for path in sorted(LEDGER.glob("20??-??-??.parquet")):
        done, x = LEDGER / "settled" / path.name, pd.read_parquet(path)
        exp, ent = x.exp.iloc[0], x.ent.iloc[0]
        if done.exists() or pd.Timestamp(now.date()) <= exp:
            continue
        end, bars = str((exp + pd.Timedelta(days=1)).date()), {}
        for adj in ("raw", "all"):
            rows, sy = [], sorted(x.symbol.unique())
            for i in range(0, len(sy), 100):
                rows += f.get("https://data.alpaca.markets/v2/stocks/bars",
                              dict(symbols=",".join(sy[i:i + 100]), timeframe="1Day", start=str(ent.date()), end=end,
                                   adjustment=adj, feed="sip", limit=10000), rpm)
            q = pd.DataFrame(rows, columns=f.C)
            q["d"] = pd.to_datetime(q.d)
            bars[adj] = q.pivot_table(index="d", columns="sym", values="c")
        rows, sy = [], sorted(x.option.unique())
        for i in range(0, len(sy), 100):
            rows += f.get("https://data.alpaca.markets/v1beta1/options/bars",
                          dict(symbols=",".join(sy[i:i + 100]), timeframe="1Day", start=str(ent.date()), end=end,
                               limit=10000), rpm)
        o = pd.DataFrame(rows, columns=f.C)
        o["d"], o["K"], o["cp"] = pd.to_datetime(o.d), o.sym.str[-8:].astype(int) / 1000, o.sym.str[-9]
        by, out = dict(tuple(o.groupby("sym"))), []
        for t in x.itertuples():
            q, z = by.get(t.option), None
            e = q[q.d == ent] if q is not None else None
            if e is not None and len(e) and t.symbol in bars["raw"]:
                z = b.outcome(q, bars["all"][t.symbol], bars["raw"][t.symbol], t.K, ent, exp)
            out.append({**(z or {}), "oprem": e.vw.iloc[0] if z else np.nan, "evol": e.v.iloc[0] if z else np.nan})
        r = pd.concat([x, pd.DataFrame(out)], axis=1)
        ok = r.oprem.notna()
        s = b.add_payoffs(b.add_costs(r[ok].copy(), "evol", "oprem"))
        done.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([s, r[~ok]]).to_parquet(done)
        print(f"settled {path.stem}: {ok.sum()} priced, {(~ok).sum()} not traded on the entry day")


def report() -> None:
    fs = sorted((LEDGER / "settled").glob("*.parquet"))
    if not fs:
        print("nothing settled yet")
        return
    x = pd.concat(map(pd.read_parquet, fs))
    x = x[x.before_entry & x.pay.notna()]
    for k in KINDS:
        q = x[x.kind == k]
        for n, w in (("all", q), ("top10", q[q.top10.astype(bool)]), ("book", q[q.book.astype(bool)])):
            print(f"{k} {n}: n={len(w)} doubled={(w.pay >= 1).mean():.2f} sell@2x={w.pay.mean():+.3f} "
                  f"hold={w.hold.mean():+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--train-frozen", action="store_true")
    ap.add_argument("--replay", type=pd.Timestamp)
    ap.add_argument("--rpm", type=int, default=120)
    a = ap.parse_args()
    now = datetime.now(ET)
    if a.train_frozen:
        train_frozen()
    if a.auto:
        decide(now, a.rpm)
        settle(now, a.rpm)
    if a.replay is not None:
        nxt = sessions(str(a.replay.date()), str((a.replay + pd.Timedelta(days=7)).date()))[1]
        x = score(a.replay, nxt, a.rpm, reuse=True)
        x.to_parquet(DATA / "runs" / str(a.replay.date()) / "scored.parquet")
        show(x)
    if a.report:
        report()


if __name__ == "__main__":
    main()
