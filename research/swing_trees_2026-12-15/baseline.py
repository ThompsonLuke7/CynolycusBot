"""Paired re-fit of the previous linear baseline and rank tie sensitivity."""
import numpy as np
import pandas as pd
from judge import N, OUT, panel, scores, outcomes, top, paired, START, CUT, END
from experiment import FEATURES, train, membership


if __name__=="__main__":
    fields=FEATURES+"timestamp session exit_session_20 adv20_lag y_L2_20 y_PIV entity".split()
    x=pd.concat([pd.read_parquet(f,columns=fields) for f in sorted(OUT.glob("matrix_*.parquet"))],ignore_index=True)
    liq=membership(x.adv20_lag.to_numpy().reshape(-1,N),250)
    days=x.session.to_numpy()[::N]
    linear=train(x,days,liq)
    d,c,days,cal,ids=panel()
    assert d[["timestamp","entity"]].equals(x.loc[x.session>="2019-07-01",["timestamp","entity"]].reset_index(drop=True))
    del x
    names="M P Mmid Mliq Mmix".split()
    s=scores(d,names)
    from fit import pools
    masks=pools(d)
    for a,b in [(START,CUT),(CUT,END)]:
        ix=np.flatnonzero((days>=a)&(cal+20<c.index.searchsorted(b)))
        y=outcomes(d,c,cal,ids,ix)
        ri=np.arange(len(ix))[:,None]
        print("baseline period",a)
        for k in names:
            eligible=masks[k[1:]][ix] if k[1:] else True
            old=linear[k[0]][-len(days):][ix]
            now=s[k][ix]
            base=y[ri,top(np.where(eligible,old,-np.inf),10)].mean(1)
            sc=np.where(eligible,now,-np.inf)
            pos=top(sc,10)
            new=y[ri,pos].mean(1)
            for j,metric in [(0,"net"),(1,"hit"),(2,"loss")]:
                print(k,metric,"old",round(float(base[:,j].mean()),6),"new-old",np.round(paired(new[:,j]-base[:,j]),6))
            cutoff=sc[ri,pos[:,9:]]
            contested=(sc>=cutoff).sum(1)>10
            print(k,"shared last seat",int(contested.sum()))
            # Exactly average all permutations of the marginal score ties.
            at=sc==cutoff
            higher=sc>cutoff
            r=y[:,:,0]
            tie_avg=((r*higher).sum(1)+(10-higher.sum(1))*(r*at).sum(1)/at.sum(1))/10
            print(k,"expected tie net",round(tie_avg.mean(),6))
