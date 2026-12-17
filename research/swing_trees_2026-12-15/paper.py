"""Read-only paper event replay. Aggregate statistics only. All times Eastern unless marked."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

PAPER = Path("Data/inference/broker_reconciliation/paper")
STATE = Path("Data/research/decision_state")
MODULES = {"momentum_expansion":"M", "multi_ticker_swing_htf":"P", "meta_ranker":"Meta"}
TZ = "America/New_York"
END = "2026-12-15"


def et(col):
    return pd.to_datetime(col, utc=True, format="mixed").dt.tz_convert(TZ)


def decisions():
    for mod, key in MODULES.items():
        for f in sorted((STATE/mod).glob("*/*.parquet")):
            if f.parent.name > END:
                continue
            x = pd.read_parquet(f, columns=["ticker","decision_ts","run_meta_json","selected","bar_ts",
                                           "score","rank","gate_reason","inference_start","inference_end"])
            assert x.ticker.is_unique and x.decision_ts.nunique()==1
            r = x.iloc[0]
            kind = json.loads(r.run_meta_json)["pass_kind"]
            when = r.decision_ts.tz_convert(TZ)
            stamp = x.bar_ts.mode().iloc[0].tz_convert(TZ)
            assert stamp.hour in (10,14)
            close = stamp.replace(hour=14 if stamp.hour == 10 else 16, minute=0, second=0)
            yield dict(module=key, when=when, kind=kind, close=close, hour=when.hour,
                       lag=(when-close).total_seconds()/60, stale=when.hour==16 and stamp.hour==10,
                       runtime=(r.inference_end-r.inference_start).total_seconds(),
                       selected=int(x.selected.sum())), x


def ledger():
    o = pd.read_json(PAPER/"order_registry.jsonl",lines=True)
    f = pd.DataFrame([json.loads(line)["activity"] for line in open(PAPER/"fills.jsonl")])
    assert o.order_id.is_unique and f.id.is_unique
    f["when"] = et(f.transaction_time)
    f = f[f.when.dt.strftime("%F")<=END]
    z = f.merge(o,on="order_id",validate="m:1",suffixes=("","_reg"))
    z = z[z.module.isin(MODULES)].copy()
    assert z.symbol.eq(z.symbol_reg).all() and z.side.eq(z.side_reg).all()
    z["module"] = z.module.map(MODULES)
    z["record"] = et(z.recorded_at)
    z["qty"] = z.qty.astype(float)
    z["amount"] = z.qty*z.price.astype(float)
    z = z.sort_values("when")
    orders = z.groupby("order_id").agg(module=("module","first"),symbol=("symbol","first"),
            route=("route","first"),side=("side","first"),qty=("qty","sum"),value=("amount","sum"),
            first=("when","min"),last=("when","max"),record=("record","first"),reason=("reason","first"))
    print("mapped rows",len(z),"orders",len(orders),"first",z.when.min().date(),
          "unmapped all modules", (~f.order_id.isin(o.order_id)).sum())
    return orders.sort_values("first")


if __name__=="__main__":
    runs, picks=[],[]
    for info,x in decisions():
        runs.append(info)
        p=x[x.selected].copy()
        for k,v in info.items():
            p[k]=v
        picks.append(p)
    r=pd.DataFrame(runs)
    p=pd.concat(picks)
    print("runs",r.groupby(["module","hour","stale"]).agg(n=("lag","size"),median=("lag","median"),
          minlag=("lag","min"),maxlag=("lag","max"),runtime_s=("runtime","median"),picks=("selected","sum")).round(2))
    o=ledger()
    buys=o[o.side=="buy"].copy()
    buys["ticker"]=buys.symbol.str.replace(r"\d{6}[CP]\d{8}$","",regex=True)
    buys["sec"]=(buys["first"]-buys.record).dt.total_seconds()
    print("entry registry to first fill",buys.groupby(["module","route"]).sec.agg(["size","min","median","max"]).round(1))
    x=buys.reset_index().merge(p,on=["module","ticker"])
    x["delay"]=(x["first"]-x.when).dt.total_seconds()
    x=x[x.delay.between(0,3600)&x["first"].dt.date.eq(x.when.dt.date)]
    x=x.sort_values("delay").drop_duplicates("order_id")
    x["total"]=(x["first"]-x.close).dt.total_seconds()/60
    print("same-hour associations",len(x),"of",buys["first"].dt.strftime("%F").ge("2026-11-17").sum())
    print(x.groupby(["module","hour"]).agg(n=("delay","size"),decision_fill_s=("delay","median"),
          bar_fill_min=("total","median")).round(2))
    # Apples-to-apples mid-session equity check, start of 14:00 hour as decision-clock proxy.
    moves=[]
    for a in x[(x.hour==14)&(x.route=="equity")].itertuples():
        path=Path("Data/shared/bars/1h")/(a.ticker+".parquet")
        if not path.exists():
            continue
        h=pd.read_parquet(path)
        bar=h[h.timestamp.eq(a.close)]
        if len(bar)==1 and bar.open.iloc[0]>0:
            moves.append((a.value/a.qty)/bar.open.iloc[0]-1)
    if moves:
        print("14h equity open to fill",len(moves),np.round([np.mean(moves),np.median(moves),np.median(np.abs(moves))],5))
