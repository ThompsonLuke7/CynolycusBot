"""Post-hoc joint ranking, calibration and path tests on the same out-of-fold predictions."""
from judge import (panel,scores,outcomes,top,rank,N,paired,START,CUT,END,slot_test)
import numpy as np
import pandas as pd


def test(d,c,days,cal,ids,s,start,end):
    ix=np.flatnonzero((days>=start)&(cal+20<c.index.searchsorted(end)))
    rows=np.arange(len(ix))[:,None]
    y=outcomes(d,c,cal,ids,ix)
    def col(k):
        return d[k].to_numpy().reshape(-1,N)[ix]
    m,p,q,u=[s[k][ix] for k in "MPQU"]
    combo=(rank(q)+rank(u))/2 + .5/N
    adv=col("adv20_lag")
    av=col("dollar_vol_pctile_252")
    eligible=av>=.60
    filtered=np.where(eligible&(combo>=.9),combo,-np.inf)
    print("period",start,"Q percentiles",np.percentile(q,[25,50,90,99,100]).round(5))
    selected={}
    for name,signal in [("M",m),("P",p),("Q",q),("U",u),("combo",combo),("Mliquid",np.where(eligible,m,-np.inf)),
                        ("screen",filtered),("quality40",filtered)]:
        pos=top(signal,10)
        usable=np.isfinite(signal[rows,pos])
        if name in ("quality40","screen","Mliquid"):
            usable &= adv[rows,pos]>=5_000_000
        if name=="quality40":
            usable &= q[rows,pos]>=.4
        picks=pos[usable]
        vals=y[rows,pos]*usable[:,:,None]
        arr=vals.mean(1)
        selected[name]=arr
        stats=slot_test(d,c,cal,ids,ix,pos,usable)
        adv_med=np.median(adv[rows,pos][usable]) if len(picks) else np.nan
        atr_med=np.nanmedian(col("daily_atr_pct")[rows,pos][usable]) if len(picks) else np.nan
        hit=(vals[:,:,1]>0)
        giveback=hit & (vals[:,:,0]<=0)
        print(name,"slots",len(picks),"net hit loss win",np.round(arr[:,:4].mean(0),6),"winners losing by end",
              giveback.sum(),"/",hit.sum(),"median ADV & ATR%",np.round([adv_med/1e6,atr_med*100],3),
              "phase median/dd",np.round([stats[1],stats[3]],5))
    for a,b in [("combo","M"),("screen","Mliquid"),("quality40","screen"),("U","M")]:
        for j in [0,1]:
            print(a,b,["net","hit"][j],np.round(paired(selected[a][:,j]-selected[b][:,j]),6))


if __name__=="__main__":
    args=panel()
    s=scores(args[0],list("MPQU"))
    for a,b in [(START,CUT),(CUT,END)]:
        test(*args,s,a,b)
