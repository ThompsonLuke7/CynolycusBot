"""Broker-matched paper realizations and fixed-horizon stock comparisons. No option marks."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from paper import PAPER, MODULES, END, et, ledger


@lru_cache(None)
def prices(t):
    path=Path("Data/shared/bars/1d")/(t+".parquet")
    if not path.exists():
        return pd.DataFrame()
    x=pd.read_parquet(path)
    x.index=et(x.timestamp).dt.strftime("%F")
    assert x.index.is_unique
    return x.sort_index().loc[:END]


def exits():
    x=pd.concat([pd.read_json("Data/inference/"+m+"/closed_trades.jsonl",lines=True) for m in MODULES])
    f=pd.DataFrame([json.loads(l)["activity"] for l in open(PAPER/"fills.jsonl")])
    assert f.id.is_unique
    f["when"]=et(f.transaction_time)
    f=f[f.when.dt.strftime("%F").le(END)&f.side.eq("sell")].copy()
    f["qty"]=f.qty.astype(float)
    f["value"]=f.qty*f.price.astype(float)
    a=f.groupby("order_id").agg(first=("when","min"),last=("when","max"),qty_b=("qty","sum"),
                                 value=("value","sum"),sym=("symbol","first"))
    x=x[x.order_id.isin(a.index)].merge(a,left_on="order_id",right_index=True,validate="1:1")
    ok=x.sym.eq(x.order_symbol)&np.isclose(x.qty,x.qty_b)&np.isclose(x.exit_fill_price,x.value/x.qty_b,atol=.005)
    print("matched exits / symbol+quantity+VWAP verified",len(x),ok.sum())
    x=x[ok & x.entry_avg_price.gt(0)].copy()
    x["ret"]=x.value/x.qty_b/x.entry_avg_price-1
    x["lag_s"]=(x["first"]-et(x.exit_submitted_at)).dt.total_seconds()
    x["hours"]=(x["last"]-et(x.entry_filled_at)).dt.total_seconds()/3600
    x["giveup"]=x.ret-x.decision_gain
    x["positive"]=x.ret>0
    print("negative elapsed", x.hours.lt(0).sum(), x.lag_s.lt(0).sum())
    x.loc[x.hours.lt(0),"hours"]=np.nan
    x.loc[x.lag_s.lt(0),"lag_s"]=np.nan
    print(x.groupby(["route","exit_reason"]).agg(n=("ret","size"),timed=("hours","count"),
          hours=("hours","median"),median=("ret","median"),winners=("positive","mean"),
          lag_s=("lag_s","median"),change_n=("giveup","count"),change=("giveup","median")).round(4).to_string())
    print("subhour",x[x.hours.lt(1)].groupby(["route","exit_reason"]).size().to_dict())
    print("fast",x[x.hours.lt(1)][["module","order_symbol","hours","exit_reason"]].round(4).to_string(index=False))
    print("exit with gain then negative",((x.decision_gain>0)&(x.ret<0)).sum())
    return x


def cohorts(cl):
    orders=ledger()
    buys=orders[(orders.side=="buy")&(orders.route=="equity")].copy()
    cal=prices("SPY").index
    out=[]
    # Exclude any partially explained sale for this symbol, even from an ambiguous owner.
    raw=pd.DataFrame([json.loads(line)["activity"] for line in open(PAPER/"fills.jsonl")])
    raw["when"]=et(raw.transaction_time)
    raw=raw[raw.side.eq("sell")]
    for a in buys.itertuples():
        day=a.last.strftime("%F")
        j=cal.get_loc(day)
        ds=cal[j:j+20]
        if len(ds)<20 or a.first.date()!=a.last.date():
            continue
        p=prices(a.symbol)
        if p.empty or not ds.isin(p.index).all():
            continue
        c=p.loc[ds].close.to_numpy()
        entry=a.value/a.qty
        if np.abs(np.diff(np.log(np.r_[entry,c]))).max()>.35:
            continue
        # Use only single-entry lives in this journal, require unchanged quantities and consistent ledger basis.
        same=buys[(buys.symbol==a.symbol)&(buys.module==a.module)]
        sells=cl[(cl.sym==a.symbol)&(cl.module.map(MODULES)==a.module)&(cl["first"]>=a.last)&
                 (cl["last"].dt.strftime("%F")<=ds[-1])]
        if len(same)!=1 or sells.qty_b.sum()>a.qty+1e-6 or not np.isclose(sells.entry_avg_price,entry,rtol=.002).all():
            continue
        trades=raw[(raw.symbol==a.symbol)&(raw.when>=a.last)&(raw.when.dt.strftime("%F")<=ds[-1])]
        if set(trades.order_id)!=set(sells.order_id):
            continue
        path=c/entry-1
        # Stock-only mark on day 20 for the unsold balance. Any cash proceeds stay idle.
        managed=(sells.value.sum()+(a.qty-sells.qty_b.sum())*c[-1])/a.value-1
        out.append(dict(start=day,module=a.module,trimmed=len(sells)>0,closed=np.isclose(sells.qty_b.sum(),a.qty),
                        reached20=path.max()>=.20,managed=managed,fixed=path[-1],peak=path.max(),trough=path.min()))
    x=pd.DataFrame(out)
    print("stock buys",len(buys),"eligible",len(x), "dates",x.start.nunique())
    print(x.groupby("module").mean(numeric_only=True).round(4))
    print("overall", x.mean(numeric_only=True).round(5).to_dict())
    print("reached 20",x[x.reached20].mean(numeric_only=True).round(5).to_dict())
    diff=x.managed-x.fixed
    daily=pd.DataFrame({"r":diff,"day":x.start}).groupby("day").r.agg(["sum","size"])
    ix=np.random.default_rng(42).integers(len(daily),size=(2000,len(daily)))
    boot=daily["sum"].to_numpy()[ix].sum(1)/daily["size"].to_numpy()[ix].sum(1)
    print("date cluster interval and MDE",np.round([*np.percentile(boot,[2.5,97.5]),2.8*boot.std()],6))
    print("managed minus fixed", round((x.managed-x.fixed).mean(),5),"closed",x.closed.sum(),"sold any",x.trimmed.sum())


if __name__=="__main__":
    cohorts(exits())
