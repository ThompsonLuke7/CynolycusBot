"""Next-quarter revenue guidance midpoint vs the quarter just reported, from the press release text."""
import re,gzip,html,warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_runners'; REL=R/'Data/raw/sec_earnings_releases'
N=r'\$\s?([\d,]+(?:\.\d+)?)\s*(billion|million|B\b|M\b)?'; U=dict(billion=1e9,million=1e6,B=1e9,M=1e6)
RNG=re.compile(N+r'\s*(?:to|and|-|–|—)\s*(?:approximately\s*)?'+N); PM=re.compile(N+r',?\s*(?:±|\+/-|plus or minus)\s*(?:\$?[\d.,]+)'); REV=re.compile(r'(?:revenues?|net sales|sales)\b[^.$]{0,90}?'+N,re.I)
def num(v,u,d=None): return float(v.replace(',',''))*U.get(u or d,np.nan) if v.replace(',','').replace('.','') else np.nan
def one(a):
    t,acc,ts=a; f=REL/t/f'{acc}.txt.gz'
    if not f.exists(): return None
    return dict(k=t,at=ts,**parse(gzip.open(f,'rt',errors='ignore').read()))
def parse(s):
    s=re.sub(r'\s+',' ',html.unescape(s)); r=next((num(m[1],m[2]) for m in REV.finditer(s[:6000]) if m[2]),np.nan)
    unit='million' if re.search(r'\(?\$? ?(in )?millions|\$M\b',s) else None; g=np.nan
    for m in re.finditer(r'(outlook|guidance|expects?|anticipates?|forecasts?|projects?)',s,re.I):
        w=s[m.start():m.start()+420]; k=re.search(r'(revenues?|net sales)\b',w,re.I)
        if not k: continue
        z=w[k.start():k.start()+170]
        if re.search(r'(full[- ]year|fiscal year|full fiscal|for the year|annual)',w[:k.start()+170],re.I) and not re.search(r'quarter',w[:k.start()+170],re.I): continue
        if not re.search(r'quarter|Q[1-4]',s[max(0,m.start()-120):m.start()+420],re.I): continue
        x=RNG.search(z)
        if x: b=num(x[3],x[4],unit); lo=num(x[1],x[2] or x[4],unit); mid=(lo+b)/2
        else:
            x=PM.search(z); mid=num(x[1],x[2],unit) if x else np.nan
        if r>0 and mid>0 and .6<=mid/r<=2.: g=mid/r-1; break
    return dict(rev=r,guide=g)
if __name__=='__main__':
    c=pd.read_parquet(O/'context.parquet'); ks=set(c.symbol.str.replace('.','-',regex=False)); m=pd.read_parquet(REL/'_manifest.parquet'); m=m[(m.status=='ok')&m.ticker.isin(ks)&(m.acceptance_ts>=pd.Timestamp('2023-09-01',tz='UTC'))]
    with Pool(3) as p: g=pd.DataFrame([x for x in p.map(one,list(zip(m.ticker,m.accession,m.acceptance_ts)),chunksize=40) if x])
    g['at']=g['at'].dt.tz_convert('America/New_York').dt.tz_localize(None).astype('datetime64[ns]'); g=g.sort_values('at'); g.to_parquet(O/'guide.parquet')
    c=c.drop(columns=[x for x in('guide','g_guide') if x in c]); c['k']=c.symbol.str.replace('.','-',regex=False); c['now']=(c.d+pd.Timedelta(hours=16)).astype('datetime64[ns]'); z=pd.merge_asof(c.sort_values('now'),g[['k','at','guide']].rename(columns=dict(at='gat')),left_on='now',right_on='gat',by='k'); z.loc[(z.now-z.gat).dt.days>100,'guide']=np.nan
    v=z.set_index(['d','symbol']).guide; z['g_guide']=[np.nanmean(v.reindex([(d,s) for s in p.split(',')]).values) if isinstance(p,str) else np.nan for d,p in zip(z.d,z.peers)]
    z.drop(columns=['k','now','gat']).to_parquet(O/'context.parquet'); print('releases',len(g),'with next-quarter guide',g.guide.notna().mean().round(3),g.guide.describe().round(3).to_dict()); print(g[g.k.isin(['SNDK','MU','NVDA','WDC','AMD','LITE'])&(g['at']>'2025-07')].to_string())
