"""Is the development result real or bad prints? Development rows only."""
import importlib.util,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
H=Path(__file__).resolve().parent; O=H.parents[1]/'Data/research/big_win_book'
def bs(S,K,T,s,r=.045): d=(np.log(S/K)+(r+s*s/2)*T)/(s*T**.5); return S*norm.cdf(d)-K*np.exp(-r*T)*norm.cdf(d-s*T**.5)
raw=pd.read_parquet(O/'stock_raw.parquet'); raw['d']=pd.to_datetime(raw.d); k=raw.set_index(['d','sym'])
for kind in ('ATM','OTM'):
    z=pd.read_parquet(O/f'scored_{kind}_dev.parquet'); ix=pd.MultiIndex.from_arrays([z.ent,z.symbol]); z['evw']=k.vw.reindex(ix).values; z['ecl']=k.c.reindex(ix).values; z['r']=z.groupby('d').p.rank(ascending=False,method='first'); T=(z.dte/365)
    z['fair']=bs(z.evw,z.K,T,z.iv); z['px_vs_fair']=z.oprem/z.fair; z['intr_gap']=z.oprem-(z.evw-z.K).clip(lower=0); m=z.r<=10
    print(f'\n=== {kind}'); g=lambda q:pd.Series(dict(n=len(q),dbl=q.double.mean(),pay=q.pay.mean(),stock=q.und_ret.mean(),entry_vs_fair=q.px_vs_fair.median(),below_intr=(q.intr_gap<0).mean(),ent_day=(q.evw/q.S-1).mean(),ovol=q.ovol.median(),prem=q.oprem.median(),hs=q.hs.median(),ivgap=q.ivgap.median(),noput=q.ivgap.isna().mean(),split=q.split.mean(),only_vwap=((q.double==1)&(q.maxint*(1-q.hs)<2*q.oprem*(1+q.hs))).mean()))
    print(pd.DataFrame({'model10':g(z[m]),'rest':g(z[~m])}).round(3).T.to_string())
    print(z.assign(pick=m,vb=pd.cut(z.ovol,[0,49,249,999,1e9],labels=['10-49','50-249','250-999','1000+'])).groupby(['vb','pick'],observed=True).apply(g,include_groups=False)[['n','dbl','pay','stock','entry_vs_fair','ivgap']].round(3).to_string())
    print(z.assign(pick=m,f=pd.cut(z.px_vs_fair,[0,.5,.8,.95,1.05,1.2,2,99])).groupby(['f','pick'],observed=True).apply(g,include_groups=False)[['n','dbl','pay','stock']].round(3).to_string())
    print('most picked',z[m].symbol.value_counts().head(12).to_dict()); print(z[m].sort_values('ivgap')[['d','symbol','S','evw','K','prem0','oprem','fair','iv','ivgap','ovol','maxvw','maxint','fin','und_ret','double']].iloc[::60].round(2).to_string())
