import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parents[2]/'Data/research/big_win_runners'; x=pd.read_parquet(O/'spy0dte_0.parquet'); 
if 'err' in x: print('skipped',x[x.err.notna()].groupby('err').size().to_dict()); x=x[x.err.isna()]
rng=np.random.default_rng(0)
def ci(s,g): m=s.groupby(g).agg(['sum','size']).values; i=rng.integers(0,len(m),(1500,len(m))); return np.percentile(m[i,0].sum(1)/m[i,1].sum(1),[2.5,97.5]).round(2)
print('sessions',x.day.nunique(),x.day.min(),x.day.max()); r=[]
for (c,p),g in x.groupby(['clock','px']):
    if c not in(585,600,690,750,810,870): continue
    r.append(dict(t=f'{c//60}:{c%60:02d}',px=p,n=len(g),**{f'>={k}x':round(100*(g.peak>=k).mean(),1) for k in(2,5,10,20)},hold=round(g.hold.mean()-1,2),hold_ci=ci(g.hold-1,g.day),x2=round(g.x2.mean()-1,2),house=round(g.house.mean()-1,2),no_top1=round(g.hold.sort_values().iloc[:-max(1,len(g)//100)].mean()-1,2)))
print(pd.DataFrame(r).to_string())
d=x[x.clock==600].groupby('day').peak.max(); print('days with ANY of the 12 10:00 options reaching 5x/10x/20x',[(d>=k).mean().round(3) for k in(5,10,20)],'by year 10x',(d>=10).groupby(d.index.str[:4]).mean().round(2).to_dict())
d=x.groupby('day').peak.max(); print('any clock 10x',(d>=10).mean().round(3)); print(x.sort_values('peak',ascending=False).drop_duplicates('day').head(12)[['day','clock','side','ask','K','peak','hold','house']].round(1).to_string())
