"""Secondary screens. No refit or use of a future return to establish membership."""
import numpy as np
from judge import (N, START, CUT, END, panel, scores, outcomes, top, membership,
                   momentum_candidate_mask, paired, weights, pools)
from strategies.momentum_expansion.config.momentum_config import MOMENTUM_CANDIDATE_FILTER_CONFIG

DROP = {"price":["low_price_flag"],"volume":["dollar_vol_pctile_252"],
        "near_high":["dist_to_52w_high_atr","xsec_near_high_rank"],
        "strength":["rs_spy_20","xsec_ret_20_rank"],"range":["range_pos_20"]}


def screen(d):
    fields = sum(DROP.values(), [])
    assert all(f in d for f in fields)
    return {name:momentum_candidate_mask(d[fields].drop(columns=cols)).to_numpy().reshape(-1,N)
            for name,cols in {"intact":[],**DROP}.items()}


def run(d,c,days,cal,ids,m,filters,start,end):
    ix=np.flatnonzero((days>=start)&(cal+20<c.index.searchsorted(end)))
    rows=np.arange(len(ix))[:,None]
    y=outcomes(d,c,cal,ids,ix)
    s=m[ix]
    print("period",start,len(ix),"net,hit,early loss,net at 40bp, paired net delta/low/high/MDE")
    def show(name,mask,base=None):
        pos=top(np.where(mask,s,-np.inf),10)
        assert mask[rows,pos].all()
        x=y[rows,pos].mean(1)
        print(name,np.round([*x[:,:3].mean(0),np.mean(x[:,0]-.002*x[:,7])],6),
              np.round(paired(x[:,0]-base[:,0]),6) if base is not None else "")
        return x
    full=show("M",np.ones_like(s,bool))
    intact=show("gate",filters["intact"][ix],full)
    for name in DROP:
        show("remove_"+name,filters[name][ix],intact)
    volume=d.adv20_lag.to_numpy().reshape(-1,N)[ix]
    ranked=y[rows,top(s,N)]
    pools_i={k:v[ix] for k,v in pools(d).items()}
    for n in [100,250,500]:
        expected=(ranked*weights(N,10,n)[None,:,None]).sum(1)
        print("random",n,expected[:,:3].mean(0).round(6))
        mask=membership(volume,n)
        if n==250:
            np.testing.assert_array_equal(mask,pools_i["liq"])
        else:
            pools_i["liq"+str(n)]=mask
        show("liq"+str(n),mask,expected)
    for name,mask in pools_i.items():
        selected=ids[ix][mask].reshape(len(ix),-1)
        churn=np.mean([1-len(np.intersect1d(a,b))/len(a) for a,b in zip(selected,selected[1:])])
        print(name,"mean daily list replacement",round(churn,5))
    votes=d.ctx_mkt_regime_votes.to_numpy().reshape(-1,N)[ix]
    assert np.nanmax(np.nanstd(votes,axis=1))<1e-5
    votes=votes[:,0]
    print("missing regime dates",np.isnan(votes).sum())
    liq=y[rows,top(np.where(pools_i["liq"],s,-np.inf),10)].mean(1)
    for lo,hi in [(0,1),(2,3),(4,4),(5,6),(7,7)]:
        ii=(votes>=lo)&(votes<=hi)
        if ii.any():
            print("votes",lo,hi,ii.sum(),"M and liq net/hit/early",
                  np.round([x[ii,:3].mean(0) for x in (full,liq)],5).tolist())


if __name__=="__main__":
    args=panel()
    m=scores(args[0],["M"])["M"]
    filters=screen(args[0])
    print(MOMENTUM_CANDIDATE_FILTER_CONFIG)
    for a,b in [(START,CUT),(CUT,END)]:
        run(*args,m,filters,a,b)
