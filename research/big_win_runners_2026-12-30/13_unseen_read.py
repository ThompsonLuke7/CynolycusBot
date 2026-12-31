"""Score the 2017-2023 test exactly as PREREG_2017_2023.md says."""
import importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).parent; s=importlib.util.spec_from_file_location('u',H/'12_unseen.py'); U=importlib.util.module_from_spec(s); s.loader.exec_module(U); O=U.O
x=pd.read_parquet(O/'plan.parquet'); Q={pd.Timestamp(p.stem):pd.read_parquet(p).set_index('symbol') for p in (O/'q').glob('*.parquet')}; need=set(x.ent)|set(x.xd[x.xd<x.exp]); assert need<=set(Q),f'{len(need-set(Q))} days of quotes missing'
E={d:q.to_dict('index') for d,q in Q.items()}; r=[]
for t in x.itertuples():
    T=(t.exp-t.d).days/365; a=U.W.asked(t.S,t.sig,T)
    for dl in((.35,.2) if t.arm=='rule' else (.35,)):
        best=None
        for k in a[dl]:
            q=E[t.ent].get(U.osi(t.symbol,t.exp,k)); z=abs(np.log(k/U.W.k_of(t.S,t.sig,T,dl)))/(t.sig*T**.5)
            if q and q['ask_px_00']<=1.35*q['bid_px_00'] and z<=.25 and (best is None or z<best[0]): best=(z,k,q)
        if best is None: r.append(dict(i=t.Index,delta=dl)); continue
        _,k,q=best; ask=q['ask_px_00']; hold=max(t.end-k,0)/ask; b=E.get(t.xd,{}).get(U.osi(t.symbol,t.exp,k)) if t.xd<t.exp else None
        r.append(dict(i=t.Index,delta=dl,K=k,ask=ask,bid=q['bid_px_00'],hold=hold,trail=hold if t.xd>=t.exp else np.nan if t.split else b['bid_px_00'] if b else 0.)); 
        if t.xd<t.exp and not t.split: r[-1]['trail']/=ask
f=x.join(pd.DataFrame(r).set_index('i')).reset_index(drop=True); f['mo']=f.d.dt.strftime('%Y-%m'); f['yr']=f.d.dt.year; f.to_parquet(O/'trades.parquet'); print('priced share',f.groupby(['arm','delta']).ask.apply(lambda s:s.notna().mean()).round(3).to_dict(),'split before exit',f[f.ask.notna()].groupby('arm').trail.apply(lambda s:s.isna().sum()).to_dict()); print('sanity corr(hold, stock move)',round(f.hold.corr(f.end/f.S,method='spearman'),2),'median half spread',round(((f.ask-f.bid)/(f.ask+f.bid)).median(),3))
rng=np.random.default_rng(1); ms=sorted(f.mo.unique())
def ci(v,m): g=pd.DataFrame(dict(v=np.asarray(v),m=np.asarray(m))).groupby('m').v.agg(['sum','size']).values; i=rng.integers(0,len(g),(5000,len(g))); return np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5]).round(3).tolist()
out={}
for k in('trail','hold'):
    c=f[(f.arm=='control')&f[k].notna()]; cm=c.groupby(['d','vb'])[k].mean(); print('\n==',k,'| control avg',round(c[k].mean()-1,3),ci(c[k]-1,c.mo),'n',len(c),(c.groupby('yr')[k].mean()-1).round(2).to_dict())
    for arm,dl in(('rule',.35),('story',.35),('rule',.2)):
        y=f[(f.arm==arm)&(f.delta==dl)&f[k].notna()]
        o=dict(n=len(y),bets=int(y.groupby(['symbol','exp']).ngroups),avg=round(y[k].mean()-1,3),avg_ci=ci(y[k]-1,y.mo),win=round((y[k]>1).mean(),3),x5=round((y[k]>=5).mean(),3),by_year=(y.groupby('yr')[k].mean()-1).round(2).to_dict())
        if dl==.35: v=y[k]-pd.MultiIndex.from_arrays([y.d,y.vb]).map(cm.to_dict()).values.astype(float); v=v.dropna(); o.update(diff=round(v.mean(),3),diff_ci=ci(v,y.loc[v.index].mo),diff_by_year=v.groupby(y.loc[v.index].yr).mean().round(2).to_dict(),no_top5=round(y[k].sort_values().iloc[:-5].mean()-1,3))
        out[f'{arm}|{dl}|{k}']=o; print(arm,dl,o)
json.dump(out,open(O/'result.json','w'),indent=1,default=str)
