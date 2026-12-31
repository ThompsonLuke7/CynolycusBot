"""Try to break the setup result: concentration, year, week-matched and volatility-matched controls, survivorship, costs."""
import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parents[2]/'Data/research/big_win_runners'; f=pd.read_parquet(O/'trades.parquet'); rng=np.random.default_rng(1)
f['volb']=f.groupby(['d','delta']).sig.transform(lambda s:pd.qcut(s,5,labels=False,duplicates='drop'))
def ci(v,mo,n=3000): g=pd.DataFrame(dict(v=v.values,m=mo.values)).groupby('m').v.agg(['sum','size']).values; i=rng.integers(0,len(g),(n,len(g))); return np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5])
r=[]
for g in('leader','hot','story','three','all4'):
    for dl in(.5,.35,.2,.1):
        a=f[f.delta==dl]; y=a[a[g]]
        for k in('hold','trail','houseH'):
            o=a[~a[g]]; wk=y[k]-y.d.map(o.groupby('d')[k].mean()); vm=y[k]-pd.MultiIndex.from_arrays([y.d,y.volb]).map(o.groupby(['d','volb'])[k].mean().to_dict()).values.astype(float); vm=vm.dropna()
            ns=y.groupby('symbol')[k].agg(lambda s:(s-1).sum()).sort_values(ascending=False); w,v=ci(wk,y.mo),ci(vm,y.loc[vm.index].mo); t5=y.drop(y[k].nlargest(5).index)[k].mean()-1; b=ns.index[:3]
            r.append(dict(g=g,dl=dl,exit=k,n=len(y),bets=y.groupby(['symbol','exp']).ngroups,avg=y[k].mean()-1,med=y[k].median()-1,wkdiff=wk.mean(),wk_lo=w[0],wk_hi=w[1],voldiff=vm.mean(),v_lo=v[0],v_hi=v[1],no5=t5,no3names=y[~y.symbol.isin(b)][k].mean()-1,top=','.join(b),**{str(q):y[y.d.dt.year==q][k].mean()-1 for q in(2024,2025,2026)}))
r=pd.DataFrame(r); r.to_csv(O/'table_break.csv',index=False); print(r[r.g.isin(['three','story','all4'])|(r.exit=='hold')].round(2).to_string())
a=f[f.delta==.2]; print('survivor check: hold, rows with earnings facts vs without',a.groupby(a.surp.notna()).hold.agg(['mean','size']).round(2).to_dict())
y=a[a.three]; print(y.nlargest(15,'hold')[['d','symbol','K','S','ep','peak','hold','trail','rollC']].round(2).to_string()); print(y.groupby(y.symbol).hold.agg(['size','mean']).sort_values('size').tail(20).round(2).T.to_string())
