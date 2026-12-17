"""Out-of-fold comparison, matched on the annual Meta boundaries for every arm."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata

from fit import OUT, N, KEY, KIT, read_scores, pools, manifest, meta, momentum_htf
from experiment import (membership, top, rank, mark, paired, slot_paths, momentum_candidate_mask,
                        peer_move, END, CUT)
from tails import weights

START = meta.CONFIG["folds"]["starts"][0]
H = 20
K = 10
COLUMNS = KEY + ["session","entry_px","adv20_lag","daily_atr_pct","rs_spy_5","h_vol_tod","fret_20",
    "fret_10","spy_fret_20","ctx_sector_code","ctx_mkt_regime_votes","ctx_stk_above_sma20",
    "dollar_vol_pctile_252","range_pos_20","rs_spy_20","xsec_ret_20_rank","low_price_flag",
    "dist_to_52w_high_atr","xsec_near_high_rank","y_L2_20","y_L1_20","daily_ret_5"]


def panel():
    d=pd.concat([pd.read_parquet(f,columns=COLUMNS,filters=[("session",">=","2019-07-01")])
                 for f in sorted(OUT.glob("matrix_*.parquet"))],ignore_index=True)
    p,_=manifest(momentum_htf.CONFIG)
    c=pd.read_parquet(p/"closes.parquet",filters=[("session","<",END)]).pivot(
        index="session",columns="entity",values="close").sort_index()
    days=d.session.to_numpy()[::N]
    assert d.groupby("timestamp").size().eq(N).all() and not d.duplicated(KEY).any()
    cal=c.index.get_indexer(days)
    ids=c.columns.get_indexer(d.entity).reshape(-1,N)
    assert ids.min()>=0 and np.diff(cal).min()>0
    return d,c,days,cal,ids


def scores(d, keys):
    res={}
    for k in keys:
        z=read_scores(k)
        base=d[d.session.ge(START)] if k[0] in "QU" else d
        assert z[KEY].equals(base[KEY].reset_index(drop=True)) and z.score.notna().all(), k
        a=np.full(len(d),np.nan,dtype="f")
        a[-len(z):]=z.score
        res[k]=a.reshape(-1,N)
        print("trees",k,z.groupby("fold").trees.first().tolist())
    return res


def outcomes(d,c,cal,ids,ix):
    # Cache only the 20-day endpoints and path flags, on the same rows for all arms.
    out=[]
    price=d.entry_px.to_numpy().reshape(-1,N)
    realized=d.fret_20.to_numpy().reshape(-1,N)
    spy=d.spy_fret_20.to_numpy().reshape(-1,N)
    for i in np.array_split(ix,20):
        paths=c.to_numpy()[cal[i,None,None]+np.arange(1,21),ids[i,:,None]]
        net,filled,ok,fail,hit=mark(paths,price[i],np.ones_like(price[i],bool))
        valid=ok & np.isfinite(realized[i])
        np.testing.assert_allclose(net[:,:,19][valid]+.002,realized[i][valid],atol=2e-5)
        benchmark=np.nanmedian(spy[i],axis=1)[:,None]
        assert np.isfinite(benchmark).all()
        out.append(np.stack([net[:,:,19],hit,fail,net[:,:,19]>0,net[:,:,19]>benchmark,
                  net[:,:,9],net[:,:,4],filled,filled&~ok,np.where(filled,np.nan_to_num(realized[i])-.002,0),
                  (net.max(2)+.002*filled),np.minimum(0,net.min(2))],axis=2).astype("f"))
    return np.concatenate(out)


METRICS="net hit20 earlyLoss win beatSPY d10 d5 filled censored endpoint peak mae".split()


def slot_test(d,c,cal,ids,ix,pos,live):
    sym=ids[ix[:,None],pos]
    paths=c.to_numpy()[cal[ix,None,None]+np.arange(1,21),sym[:,:,None]]
    px=d.entry_px.to_numpy().reshape(-1,N)[ix[:,None],pos]
    net,entered,_,_,_=mark(paths,px,live)
    daily=net.mean(1)
    offsets=np.array([slot_paths(daily,cal[ix],j) for j in range(H)])
    # Per-phase daily returns including idle sessions, offset-dependent entry/exit and cash.
    sharpes=[]
    for phase in range(H):
        i=np.searchsorted(cal[ix],cal[ix[0]]+phase)
        rets=np.zeros(cal[ix[-1]]-cal[ix[0]]+H)
        while i<len(ix):
            loc=cal[ix[i]]-cal[ix[0]]
            curve=1+daily[i]
            rets[loc:loc+H]=curve/np.r_[1.,curve[:-1]]-1
            i=np.searchsorted(cal[ix],cal[ix[i]]+H)
        sharpes.append(np.sqrt(252)*rets.mean()/rets.std() if rets.std()>0 else np.nan)
    return [*np.percentile(offsets[:,0],[10,50,90]),np.median(offsets[:,1]),np.nanmedian(sharpes) if np.isfinite(sharpes).any() else np.nan,
            np.median(offsets[:,2]),len(np.unique(sym[entered]))]


def contrast(results, a, b, metric, years):
    diff=results[a][metric]-results[b][metric]
    return [a,b,metric,*paired(diff),*[float(diff[years==k].mean()) for k in np.unique(years)]]


def compare(d,c,days,cal,ids,s,start,end,more=None):
    ix=np.flatnonzero((days>=start)&(cal+20<c.index.searchsorted(end)))
    years=np.searchsorted(meta.CONFIG["folds"]["starts"],days[ix],side="right")
    print("period",start,days[ix[-1]],c.index[cal[ix[-1]]+20],len(ix),flush=True)
    y=outcomes(d,c,cal,ids,ix)
    print("universe",y.shape,"hit20",int(y[:,:,1].sum()),"win",round(float(y[:,:,3].mean()),5))
    rows=np.arange(len(ix))[:,None]
    results,stats,comp={},[],[]
    reference={}
    def add(key,means,capacity=K,slots=None,ref=None):
        r=dict(zip(METRICS,means.T.astype(float)))
        r["capture"]=r["hit20"]*capacity/np.maximum(y[:,:,1].sum(1),1)
        results[key]=r
        stats.append([key,capacity,*[v.mean() for v in r.values()],*(slots if slots else [np.nan]*7)])
        if ref:
            reference[key]=ref
    def pick(key,a,eligible=True,ref=None):
        score=np.where(eligible,a,-np.inf)
        pos=top(score,K)
        live=np.isfinite(score[rows,pos])
        vals=y[rows,pos]*live[:,:,None]
        add(key,vals.mean(1),slots=slot_test(d,c,cal,ids,ix,pos,live),ref=ref)
    scores_i={k:v[ix] for k,v in s.items()}
    pool={k:v[ix] for k,v in pools(d).items()}
    gate=momentum_candidate_mask(d).to_numpy().reshape(-1,N)[ix]
    pool["gate"]=gate
    add("all",y.mean(1),N)
    for k,b in pool.items():
        count=b.sum(1)
        assert count.min()>0
        avg=(y*b[:,:,None]).sum(1)/count[:,None]
        add("manual_"+k,avg,float(count.mean()),ref="all")
        print("manual",k,"best win fraction",round(avg[:,3].max(),5),"99pct dates",int((avg[:,3]>=.99).sum()))
    w=weights(N,K,250)
    m,p=scores_i["M"],scores_i["P"]
    for key,a in scores_i.items():
        if key in ("M","P","Q","U"):
            pick(key,a,ref="M" if key!="M" else None)
            order=top(a,N)
            sorted_y=y[rows,order]
            add(key+"_random",(sorted_y*w[None,:,None]).sum(1),ref=key)
            for lo,hi in [(10,60),(60,250),(250,1500)]:
                add(key+f"_{lo+1}_{hi}",sorted_y[:,lo:hi].mean(1),hi-lo,ref=key)
            for name,b in pool.items():
                pick(key+"_"+name,a,b,ref=key)
            pick(key+"_gateLiq",a,gate&pool["liq"],ref=key+"_gate")
        elif key.endswith("null"):
            pick(key,a)
        else:
            pick(key,a,pool[key[1:]],ref=key[0]+"_"+key[1:])
    trend=c.to_numpy()[cal[ix,None]-21,ids[ix]]/c.to_numpy()[cal[ix,None]-252,ids[ix]]-1
    pick("trend",trend,ref="M")
    pick("serial",p,membership(m,250),ref="M")
    pick("blend",rank(m)+rank(p),ref="M")
    pick("split",np.where(membership(m,5),2.,p),ref="M")
    if more:
        for key,(score,eligible,ref) in more.items():
            pick(key,score[ix],eligible[ix],ref=ref)
    # Cross-sectional return IC uses the available export endpoints and identical masks.
    target=d.fret_20.to_numpy().reshape(-1,N)[ix]
    rt=rankdata(target,axis=1,nan_policy="omit")
    rt-=np.nanmean(rt,axis=1,keepdims=True)
    for key in scores_i:
        a=rankdata(np.where(np.isfinite(target),scores_i[key],np.nan),axis=1,nan_policy="omit")
        a-=np.nanmean(a,axis=1,keepdims=True)
        ic=np.nansum(a*rt,axis=1)/np.sqrt(np.nansum(a*a,axis=1)*np.nansum(rt*rt,axis=1))
        assert np.isfinite(ic).all()
        results[key]["ic"]=ic
        print("IC",key,*np.round(paired(ic),6))
    pairs=list(reference.items())
    pairs+=[(k,k+"null") for k in ("M","P","Q","U") if k+"null" in results]
    pairs+=[(k+"_"+tag,k+"_random") for k in ("M","P","Q","U") if k in results for tag in ("mix","mid","liq")]
    pairs+=[(k,"Q") for k in ("split","blend","serial","U") if "Q" in results]
    pairs+=[(k,"trend") for k in ("M","P","Q","U") if k in results]
    for key,ref in pairs:
        for metric in ["net","hit20","win","beatSPY","earlyLoss","d10","endpoint","ic"]:
            if metric in results[key] and metric in results[ref]:
                comp.append(contrast(results,key,ref,metric,years))
    for key in ("M","P","Q","U"):
        if key not in results:
            continue
        r=results[key]
        for label in ("d5","d10"):
            diff=r["net"]-r[label]
            comp.append([key,key,"net-"+label,*paired(diff),*[diff[years==k].mean() for k in np.unique(years)]])
    print(pd.DataFrame(stats,columns=["name","size",*METRICS,"recall","p10","p50","p90","dd","sharpe","cycles","names"]).round(7).to_csv(index=False))
    print(pd.DataFrame(comp,columns=["arm","ref","metric","avg","low","high","mde",*np.unique(years)]).round(7).to_csv(index=False))


if __name__=="__main__":
    args=panel()
    keys=sys.argv[1:] or "M P Q U Mliq Mmid Mmix Pliq Pmid Pmix Mnull Pnull Qnull Unull".split()
    scored=scores(args[0],keys)
    for start,end in [(START,CUT),(CUT,END)]:
        compare(*args,scored,start,end)
