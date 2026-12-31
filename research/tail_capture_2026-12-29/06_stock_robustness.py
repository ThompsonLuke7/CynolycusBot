"""Post-hoc stress checks on T2 (exploratory, not part of the fixed rules)."""
from pathlib import Path
import numpy as np,pandas as pd
x=pd.read_parquet(Path(__file__).resolve().parents[2]/'Data/research/tail_capture_20261229/stock_cheap.parquet'); rng=np.random.default_rng(0)
def d(x,col,by='mo'):
    ks=x[by].unique(); a=np.array([[x[(x[by]==k)&(x.q==j)][col].agg(f) for j in(2,0) for f in('sum','size')] for k in ks],float); f=lambda t:t[...,0]/t[...,1]-t[...,2]/t[...,3]
    return round(f(a.sum(0)),3),np.nanpercentile(f(a[rng.integers(0,len(a),(3000,len(a)))].sum(1)),[2.5,97.5]).round(3),'months +',int((f(a)>0).sum()),'/',len(a)
x['callw']=x.call.clip(upper=4); x['stradw']=x.strad.clip(upper=4)
for c in('call','callw','strad','stradw'): print('month bootstrap',c,*d(x,c))
y=x.copy(); y['ivq']=y.groupby('mo').iv.transform(lambda v:pd.qcut(v.rank(method='first'),3,labels=False)); y['q']=y.groupby(['mo','ivq']).cheap.transform(lambda v:pd.qcut(v.rank(method='first'),3,labels=False))
for c in('callw','stradw'): print('IV-matched',c,*d(y,c)); 
for i,g in y.groupby('ivq'): print('  IV tercile',i,'strad',*d(g,'stradw'))
z=x.sort_values('d').drop_duplicates(['tk','mo']); print('one per ticker-month n',len(z),'strad',*d(z,'stradw'),'call',*d(z,'callw'))
t=x.call.sort_values(ascending=False); print('share of total call profit from top 1% trades',round(t.head(len(t)//100).sum()/t.sum(),2),'mean call ex top 1%',round(t.iloc[len(t)//100:].mean(),3))
for h in(.05,.10,.15,.25): print('straddle mean, cheap third, round-trip cost',h,round(((x[x.q==2].strad+1)*1.05/(1+h)-1).mean(),3))
