import pandas as pd,numpy as np
g=pd.read_pickle('Data/research/tail_capture_20261229/cf.pkl'); g=g[g.hold.notna()]
g['min']=(g.xt-g.ent).dt.total_seconds()/60; g['day']=g.ent.dt.date
i=g[g.m=='intraday_structure'].copy(); i['idx']=i.und.isin(['SPY','QQQ','IWM','GLD','SLV','DIA','TLT','USO'])
print(i['min'].describe(percentiles=[.25,.5,.75,.9]).round(1).to_string())
f=lambda x:pd.Series(dict(n=len(x),days=x.day.nunique(),act=x.r.mean(),hold=x.hold.mean(),tp2=x.tp2.mean(),tp3=x.tp3.mean(),tp5=x.tp5.mean(),P2=(x.maxx>=2).mean(),P3=(x.maxx>=3).mean()))
print(i.groupby('idx').apply(f,include_groups=False).round(3)); print(i.groupby(['idx','cp']).apply(f,include_groups=False).round(3))
x=i[i.idx]; 
for n,z in [('index all',x),('index ex best day',x[x.day!=x.groupby('day').hold.sum().idxmax()])]: print(n,f(z).round(3).to_dict())
# one entry per underlying/day/side (first), removes re-entries
u=i.sort_values('ent').drop_duplicates(['und','day','cp']); print('first per name/day/side\n',u.groupby('idx').apply(f,include_groups=False).round(3))
sw=g[g.m.isin(['multi_ticker_swing_htf','momentum_expansion','meta_ranker','multi_ticker_swing','dealer_ranker'])]
sw=sw.assign(db=pd.cut(sw.dte,[-1,7,14,21,30,99])); print(sw.groupby('db',observed=True).apply(f,include_groups=False).round(3)); print('swing',f(sw).round(3).to_dict())
k=sw.sort_values('ent').drop_duplicates(['order_symbol']); print('swing unique contracts',f(k).round(3).to_dict())
rng=np.random.default_rng(1)
print('days with >=1 position reaching 2x', g.groupby('day').apply(lambda q:(q.maxx>=2).any(),include_groups=False).mean().round(2),'days',g.day.nunique())
print('total: reached 2x',(g.maxx>=2).sum(),'closed>=2x',(g.r>=1).sum(),'2x before exit',(g.maxheld>=2).sum(), 'n',len(g))
def sim(p,frac,n,win=1,loss=-1,N=200000):
    w=rng.random((N,n))<p; e=np.cumprod(np.where(w,1+frac*win,1+frac*loss),axis=1); return dict(p=p,frac=frac,n=n,med=round(float(np.median(e[:,-1])),2),mean=round(float(e[:,-1].mean()),2),P2x_touch=round(float((e.max(1)>=2).mean()),3),Phalf=round(float((e.min(1)<=.5).mean()),3))
for p in (.35,.45,.5,.6):
    for fr in (.05,.1,.2,.5): print(sim(p,fr,50))
print([ (p,round(p**4,3)) for p in (.35,.5,.6)])
