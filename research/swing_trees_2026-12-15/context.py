"""Secondary historical checks. Business identity, peer acceleration, earnings and filing data."""
import pandas as pd
import numpy as np
from judge import (N, START, CUT, END, panel, scores, outcomes, rank, peer_move, top, paired)
from fit import KEY, meta, manifest


def supplemental(d,cal,ids):
    key=pd.to_datetime(d.session).dt.to_period("M").dt.to_timestamp()
    keys=pd.MultiIndex.from_arrays([key,d.entity])
    sector=pd.read_parquet("Data/research/sector_identity/sector_identity_pit.parquet")
    sector=sector[(sector.sic_source=="filing")&(sector.label_source=="sic")].set_index(["snapshot_month","sec_id"])
    assert sector.index.is_unique
    sid=pd.factorize(sector.sector_etf.reindex(keys))[0].astype(float).reshape(-1,N)
    sid[sid<0]=np.nan
    # Prior visible monthly panel only. Allow the builder's 7-day reporting tolerance in full.
    cols="date sec_id row_avail rev_g gmar".split()
    fund=pd.read_parquet("Data/research/fundamentals/panel_monthly_v2.parquet",columns=cols,
                         filters=[("date","<",pd.Timestamp(END))])
    assert (fund.row_avail.dropna()<fund.date[fund.row_avail.notna()]).all()
    fund["month"]=fund.date.dt.to_period("M").dt.to_timestamp()+pd.offsets.MonthBegin(1)
    fund=fund.set_index(["month","sec_id"])
    assert fund.index.is_unique
    f=fund.reindex(keys)
    safe=((f.row_avail+pd.Timedelta(days=7)).to_numpy()<pd.to_datetime(d.session).to_numpy())
    growth=f.rev_g.to_numpy().copy()
    prior=fund.gmar.reindex(pd.MultiIndex.from_arrays([key-pd.DateOffset(years=1),d.entity])).to_numpy()
    margin=f.gmar.to_numpy()-prior
    growth[~safe]=np.nan
    margin[~safe]=np.nan
    g=rank(growth.reshape(-1,N))
    delta=rank(margin.reshape(-1,N))
    print("identity, growth, margin coverage",np.isfinite(sid).mean(),np.isfinite(growth).mean(),np.isfinite(margin).mean())
    p,_=manifest(meta.CONFIG)
    dates=pd.concat([pd.read_parquet(f,columns=KEY+["is_earnings_today","is_pre_earnings_3d","is_post_earnings_3d"])
                     for f in sorted(p.glob("meta_*.parquet"))]).sort_values(KEY,ignore_index=True)
    assert dates[KEY].equals(d[KEY])
    pre=(dates.is_earnings_today.eq(1)|dates.is_pre_earnings_3d.eq(1)).to_numpy().reshape(-1,N)
    post=dates.is_post_earnings_3d.eq(1).to_numpy().reshape(-1,N)
    above=d.ctx_stk_above_sma20.to_numpy().reshape(-1,N)
    sector2=d.ctx_sector_code.to_numpy().reshape(-1,N)
    return sid,sector2,g,delta,pre,post,above


def run(d,c,days,cal,ids,s,context,start,end):
    sid,sector2,g,delta,pre,post,above=context
    ix=np.flatnonzero((days>=start)&(cal+20<c.index.searchsorted(end)))
    rows=np.arange(len(ix))[:,None]
    y=outcomes(d,c,cal,ids,ix)
    m=rank(s["M"])
    v=d.ctx_mkt_regime_votes.to_numpy().reshape(-1,N)
    choices={"M":s["M"],"growth":.8*m+.2*g,"margins":.8*m+.2*delta,
             "skip_report":np.where(pre,-np.inf,m),"post_only":np.where(post,m,-np.inf)}
    for h in [1,3,5]:
        ch=peer_move(sid,above,ids,cal,h)
        choices["business"+str(h)]=.8*m+.2*rank(ch)
        if h==3:
            choices["exposure3"]=.8*m+.2*rank(peer_move(sector2,above,ids,cal,h))
            choices["local_relief"]=np.where((v<5)|((v>=5)&(ch>0)),m,-np.inf)
            choices["veto"]=np.where(v<5,m,-np.inf)
            placebo=np.random.default_rng(42).permuted(ch>0,axis=1)
            choices["random_relief"]=np.where((v<5)|((v>=5)&placebo),m,-np.inf)
    data={}
    print("period",start,len(ix))
    for k,score in choices.items():
        pos=top(score[ix],10)
        active=np.isfinite(score[ix][rows,pos])
        data[k]=(y[rows,pos]*active[:,:,None]).mean(1)
        a=data[k]
        print(k,"net,hit,early loss,fill",np.round(a[:,[0,1,2,7]].mean(0),6),
              "vs M net",np.round(paired(a[:,0]-data["M"][:,0]),6))
    for a,b in [("local_relief","random_relief"),("business3","exposure3")]:
        print(a,b,np.round(paired(data[a][:,0]-data[b][:,0]),6))
    for k,score in s.items():
        pos=top(score[ix],10)
        names=ids[ix[:,None],pos]
        z=y[rows,pos,0]
        contribution=np.bincount(names.ravel(),weights=z.ravel())/z.size
        best=contribution.argsort()[-5:]
        print(k,"most profitable five (hindsight)",c.columns[best].tolist(),
              "net contribution",round(contribution[best].sum(),6),"rest cash for removed",round(z.mean()-contribution[best].sum(),6),
              "cap gains 50%",round(np.minimum(z,.50).mean(),6),"top 10 cutoff ties",
              int(((score[ix]==score[ix][rows,pos[:,9:]]).sum(1)>1).sum()))
        # Exit thought experiment, fixed known horizon, choose at T, re-evaluate at T+1.
        keep=ix[np.diff(cal)[ix]==1]
        px=d.entry_px.to_numpy().reshape(-1,N)
        first=top(score[keep],10)
        prev=ids[keep[:,None],first]
        mapping=np.stack([pd.Index(ids[i+1]).get_indexer(z) for i,z in zip(keep,prev)])
        new=top(score[keep+1],10)
        vals=[]
        for sel in [mapping,new]:
            code=ids[keep[:,None]+1,sel]
            open_px=px[keep[:,None]+1,sel]
            paths=c.to_numpy()[cal[keep,None,None]+np.arange(2,21),code[:,:,None]]
            available=(sel>=0)&np.isfinite(open_px)
            good=available&np.isfinite(paths).all(2)
            vals.append((np.where(good,paths[:,:,-1]/open_px-1,0)-.002*available).mean(1))
        initial=z[np.diff(cal)[ix]==1].mean(1)
        print(k,"wait minus immediate",np.round(paired(vals[0]-initial),6),
              "refresh minus wait",np.round(paired(vals[1]-vals[0]),6))


if __name__=="__main__":
    args=panel()
    s=scores(args[0],["M","P"])
    ctx=supplemental(args[0],args[3],args[4])
    for a,b in [(START,CUT),(CUT,END)]:
        run(*args,s,ctx,a,b)
