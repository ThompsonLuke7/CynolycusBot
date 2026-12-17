"""Larger-universe diagnostic only. Evaluate 20 close-to-close returns from next close."""
import numpy as np
import pandas as pd
from judge import paired, START, CUT, END, top


def read(key):
    a=pd.read_parquet("Data/research/fundamentals/px_"+key+".parquet",
                      filters=[("__index_level_0__","<",pd.Timestamp(END))])
    assert a.index.is_unique and a.index.is_monotonic_increasing and a.columns.is_unique
    return a


if __name__=="__main__":
    dv=read("dv")
    raw=read("raw")
    adj=read("adj")
    for a in [raw,adj]:
        assert a.index.equals(dv.index) and a.columns.equals(dv.columns)
    print("PIT dimensions",adj.shape,adj.index[0],adj.index[-1])
    # require 20 past valid days. The decision at t uses through t-1, never today's volume.
    adv=dv.where(dv>0).rolling(20,min_periods=20).mean().shift()
    valid=(raw.shift()>=1)&adv.notna()
    score=adv.where(valid).to_numpy()
    for a,b in [(START,CUT),(CUT,END)]:
        ix=np.flatnonzero((adj.index>=a)&(np.arange(len(adj))+21<adj.index.searchsorted(b)))
        assert np.isfinite(score[ix]).sum(1).min()>=2900
        pos=top(score[ix],2900)
        r={}
        for j in np.array_split(np.arange(len(ix)),30):
            prices=adj.to_numpy()[ix[j,None,None]+np.arange(1,22),pos[j,:,None]]
            ok=np.isfinite(prices).all(2)&(prices.min(2)>0)
            change=np.where(ok[:,:,None],prices[:,:,1:]/prices[:,:,:1]-1,0)
            net=change[:,:,-1]-.002*np.isfinite(prices[:,:,0])
            hit=change.max(2)>=.20
            for k in [2900,1500,250]:
                out=np.column_stack([(net[:,:k]>0).mean(1),net[:,:k].mean(1),hit[:,:k].mean(1),
                       hit[:,:k].sum(1)/np.maximum(1,hit.sum(1)),1-ok[:,:k].mean(1)])
                r.setdefault(k,[]).append(out)
        r={k:np.concatenate(v) for k,v in r.items()}
        print(a,len(ix),"win,net,hit20,recall,missing")
        for k,x in r.items():
            print(k,np.round(x.mean(0),6),"vs 2900 net",np.round(paired(x[:,1]-r[2900][:,1]),6),
                  "best win",round(x[:,0].max(),5))
