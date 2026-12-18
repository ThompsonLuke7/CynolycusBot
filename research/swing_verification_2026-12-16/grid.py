"""Compare fixed broad scores under identical competition for ten seats."""
import argparse
import numpy as np
import pandas as pd
from refit import RUN, fit


def run(out):
    fit.OUT=out
    import judge as j
    d,c,days,cal,ids=j.panel()
    s=j.scores(d,["M","P","Q","U"])
    masks=j.pools(d)
    masks["liquid100"]=j.membership(d.adv20_lag.to_numpy().reshape(-1,j.N),100)
    masks["liquid500"]=j.membership(d.adv20_lag.to_numpy().reshape(-1,j.N),500)
    masks["continuation"]=j.momentum_candidate_mask(d).to_numpy().reshape(-1,j.N)
    s["meta_combo"]=j.rank(s["Q"])+j.rank(s["U"])
    s["base_blend"]=j.rank(s["M"])+j.rank(s["P"])
    rows=[]
    for a,b in [(j.START,j.CUT),(j.CUT,j.END)]:
        ix=np.flatnonzero((days>=a)&(cal+20<c.index.searchsorted(b)))
        y=j.outcomes(d,c,cal,ids,ix).astype("float64")
        loc=np.arange(len(ix))[:,None]
        for model,score in s.items():
            sc=score[ix]
            assert np.isfinite(sc).all()
            ordered=y[loc,j.top(sc,j.N)]
            avg={"all":ordered[:,:10].mean(1)}
            for width in (100,250,500):
                avg["random"+str(width)]=np.einsum("ijk,j->ik",ordered,j.weights(j.N,10,width))
            for label,mask in masks.items():
                positions=j.top(np.where(mask[ix],sc,-np.inf),10)
                assert mask[ix][loc,positions].all()
                avg[label]=y[loc,positions].mean(1)
            for label,x in avg.items():
                control={"liquid100":"random100","liquid500":"random500","liq":"random250",
                         "mix":"random250","mid":"random250"}.get(label,"all")
                row=dict(start=a,model=model,pool=label,dates=len(ix),control=control,
                         **dict(zip(j.METRICS,x.mean(0))))
                for metric in ("net","hit20","d10","earlyLoss"):
                    k=j.METRICS.index(metric)
                    delta=j.paired(x[:,k]-avg[control][:,k])
                    row.update({metric+"_"+key:v for key,v in zip(["diff","low","high","mde"],delta)})
                rows.append(row)
    pd.DataFrame(rows).to_csv(out/"grid.csv",mode="x",index=False,float_format="%.8f")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=int,default=1)
    run(RUN/str(parser.parse_args().run))
