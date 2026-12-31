"""After the read (exploratory): missing dead companies, and whether 'already hot' helps or hurts inside the story group."""
import importlib.util,warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_runners'; U=O/'unseen'; rng=np.random.default_rng(1)
def ci(v,m): g=pd.DataFrame(dict(v=np.asarray(v),m=np.asarray(m))).groupby('m').v.agg(['sum','size']).values; i=rng.integers(0,len(g),(3000,len(g))); return np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5]).round(2).tolist()
a=pd.read_parquet(U/'trades.parquet'); a=a[(a.delta==.35)&a.hold.notna()]; a['st']=a.arm.isin(['rule','story'])
b=pd.read_parquet(O/'trades.parquet'); b=b[b.delta==.35].copy(); b['st']=(b.surp>0)&(b.revg>=.2); b=b[b.surp.notna()]; b['qg']=b.qg; b['vb']=b.groupby('d').sig.transform(lambda s:pd.qcut(s,5,labels=False))
for n,f in(('2017-23',a),('2024-26',b)):
    c=f[~f.st].groupby(['d','vb']).hold.mean(); y=f[f.st].copy(); y['x']=y.hold-pd.MultiIndex.from_arrays([y.d,y.vb]).map(c.to_dict()).values.astype(float); y=y.dropna(subset=['x']); y['how hot']=pd.cut(y.q60,[0,.4,.8,1],labels=['weak','middle','top20%']); y['growth']=pd.cut(y.revg,[.2,.35,.6,99],labels=['20-35%','35-60%','>60%'],include_lowest=True); y['vol']=y.vb
    print('\n',n)
    for k in('how hot','growth','vol'):
        for g,z in y.groupby(k,observed=True): print(f'  {k} {g}: n={len(z)} hold avg {z.hold.mean()-1:+.2f} vs control {z.x.mean():+.2f} {ci(z.x,z.mo)}')
# dead companies: stock-only view, sales growth from the CIK-based table that keeps them
u=pd.read_parquet(U/'plan.parquet'); s=pd.read_parquet(R/'Data/research/fundamentals/sec_pit_facts.parquet'); print(s.shape,list(s.columns)[:14],s.metric.unique()[:40] if 'metric' in s else '')
