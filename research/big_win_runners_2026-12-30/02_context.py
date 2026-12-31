"""Point-in-time story and group facts for each (decision day, stock). Every input carries its own availability time."""
import sys,re,gzip,importlib.util
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_runners'; REL=R/'Data/raw/sec_earnings_releases'
PH=dict(demand=r'(strong|robust|record|unprecedented|exceptional|accelerat\w+|growing|increas\w+|surging|insatiable)\s+(\w+\s+){0,3}demand|demand\s+(\w+\s+){0,3}(exceed\w*|outpac\w*|accelerat\w*|remain\w* strong)',
  ai=r'artificial intelligence|\bAI\b',supply=r'(tight|constrain\w+|limited)\s+(\w+\s+){0,2}supply|supply\s+(\w+\s+){0,2}(constrain\w+|tight\w*|shortage\w*)|sold out|shortage',
  record=r'record\s+(\w+\s+){0,3}(revenue|sales|bookings|orders|earnings|margin|cash flow)',raise_=r'(rais\w+|increas\w+|lift\w+)\s+(\w+\s+){0,5}(guidance|outlook|forecast)',
  backlog=r'(record|grow\w*|increas\w*|strong)\s+(\w+\s+){0,3}(backlog|order book)|backlog\s+(\w+\s+){0,3}(grew|increas\w+|record)',price=r'(higher|increas\w+|improv\w+|strong\w*)\s+(\w+\s+){0,3}(pricing|selling prices|asps?\b)')
RX={k:re.compile(v,re.I if k!='ai' else 0) for k,v in PH.items()}
def txt(a):
    t,acc,ts=a; f=REL/t/f'{acc}.txt.gz'
    if not f.exists(): return None
    return dict(ticker=t,ts=ts,**phrases(gzip.open(f,'rt',errors='ignore').read()))
def phrases(s):
    s=re.split(r'forward[- ]looking statements',s,flags=re.I)[0] if len(re.split(r'forward[- ]looking statements',s,flags=re.I)[0])>3000 else s
    return {'w_'+k:len(x.findall(s)) for k,x in RX.items()}
def releases(sy):
    m=pd.read_parquet(REL/'_manifest.parquet'); m=m[(m.status=='ok')&m.ticker.isin(sy)&(m.acceptance_ts>=pd.Timestamp('2023-09-01',tz='UTC'))]
    with Pool(3) as p: r=[x for x in p.map(txt,list(zip(m.ticker,m.accession,m.acceptance_ts)),chunksize=50) if x]
    r=pd.DataFrame(r); r['at']=r.ts.dt.tz_convert('America/New_York').dt.tz_localize(None); r['phr']=(r[[c for c in r if c.startswith('w_')]]>0).sum(axis=1); return r.drop(columns='ts').sort_values('at')
def revenue(sy,q=None):
    q=pd.read_parquet(R/'Data/research/fundamentals/sec_quarterly_facts.parquet') if q is None else q; q=q[(q.metric=='revenue')&q.ticker.isin(sy)&(q.value>0)]; q['ps'],q['pe'],q['at']=(pd.to_datetime(q[c]) for c in('period_start','period_end','available_at'))
    q=q[(q.pe-q.ps).dt.days.between(75,105)&(q.pe>='2021-06')].sort_values('at').drop_duplicates(['ticker','pe'])
    a=q[['ticker','pe','at','value']]; b=a.rename(columns=dict(pe='pe0',at='at0',value='v0')); j=a.merge(b,on='ticker'); j=j[(j.pe-j.pe0).dt.days.between(350,380)]; j['at']=j[['at','at0']].max(axis=1); j['revg']=j.value/j.v0-1
    j=j.sort_values(['ticker','pe']); j['revacc']=j.revg-j.groupby('ticker').revg.shift(); j=j.sort_values(['ticker','at','pe']); j=j[j.pe>=j.groupby('ticker').pe.cummax()]
    j['at']=j['at']+pd.Timedelta(days=1); return j[['ticker','at','pe','revg','revacc']].sort_values('at')   # date-only stamp: usable the next day
def groups(x,c,lr):
    """The ten stocks each name moved with most over 120 days, market removed, and how those are doing."""
    e50=c/c.ewm(span=50).mean()-1; r60,r20=c/c.shift(60)-1,c/c.shift(20)-1; g=[]
    for d,z in x.groupby('d'):
        s=[k for k in z.symbol if k in lr]; w=lr.loc[:d].tail(120); w=w[[k for k in s if w[k].notna().sum()>=100]]; m=lr.SPY.loc[w.index]; w=w.fillna(0); w=w.sub(w.mean()); mm=(m-m.mean()).values; b=w.values.T@mm/(mm@mm); rs=w.values-np.outer(mm,b); C=np.corrcoef(rs.T); np.fill_diagonal(C,-9)
        top=np.argsort(-C,axis=1)[:,:10]; co=np.array(w.columns); q=z.set_index('symbol').reindex(co); f=lambda v:np.nanmean(np.asarray(v,float)[top],axis=1)
        g.append(pd.DataFrame(dict(d=d,symbol=co,g_r60=f(r60.loc[d,co]),g_r20=f(r20.loc[d,co]),g_up=f((e50.loc[d,co]>0)),g_corr=np.take_along_axis(C,top,1).mean(1),g_surp=f(q.surpct),g_phr=f(q.phr),g_revg=f(q.revg.clip(-1,3)),peers=[','.join(co[t]) for t in top])))
    return pd.concat(g)
def main():
    p=pd.read_parquet(O/'plan.parquet')[['d','symbol']]; a=pd.read_parquet(R/'Data/research/big_win_book/stock_all.parquet',columns=['sym','d','c']); a['d']=pd.to_datetime(a.d); c=a.pivot_table(index='d',columns='sym',values='c'); lr=np.log(c).diff(); sy=set(p.symbol)
    p['k']=p.symbol.str.replace('.','-',regex=False); p['now']=p.d+pd.Timedelta(hours=16); p=p.sort_values('now'); ks=set(p.k)|sy
    e=pd.read_parquet(R/'signals/news/data/processed/yahoo_earnings_events.parquet'); e=e[e.ticker.isin(ks)&e.reported_eps.notna()&(e.available_date>='2023-06-01')].copy(); e['at']=e.available_date+pd.Timedelta(hours=9)
    rel=(c.pct_change(fill_method=None).sub(c.SPY.pct_change(fill_method=None),axis=0)).stack(); e['react']=rel.reindex(pd.MultiIndex.from_arrays([e.available_date,e.ticker.str.replace('-','.')])).values
    e['surp']=np.where(e.eps_estimate.notna(),np.sign(e.reported_eps-e.eps_estimate),np.nan); e=e.sort_values(['ticker','at']).drop_duplicates(['ticker','at'],keep='last'); e['beats4']=e.groupby('ticker').surp.transform(lambda s:(s>0).rolling(4,min_periods=1).sum())
    e['surpct']=((e.reported_eps-e.eps_estimate)/e.eps_estimate.abs().clip(lower=.05)).clip(-3,3); e=e[['ticker','at','react','surp','surpct','beats4']].sort_values('at')
    def asof(l,r,nm):
        r=r.copy(); r['at']=r['at'].astype('datetime64[ns]'); l=l.copy(); l['now']=l.now.astype('datetime64[ns]')
        z=pd.merge_asof(l,r.rename(columns=dict(ticker='k')).assign(at_=lambda x:x['at']),left_on='now',right_on='at',by='k'); z[nm]=(z.now-z.at_).dt.days; return z.drop(columns=['at','at_'])
    x=asof(p,e,'e_age'); x=asof(x,releases(ks),'t_age'); rv=revenue(ks); x=asof(x,rv.drop(columns='pe'),'r_age')
    bad=x.r_age>200; x.loc[bad,['revg','revacc']]=np.nan; bad=x.e_age>100; x.loc[bad,['react','surp','surpct','beats4']]=np.nan; bad=x.t_age>100; x.loc[bad,[k for k in x if k.startswith('w_')]+['phr']]=np.nan
    g=groups(x,c,lr)
    x=x.merge(g,on=['d','symbol'],how='left').drop(columns=['k','now']); x.to_parquet(O/'context.parquet'); return x
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore'); x=main(); print(len(x),x.notna().mean().round(3).to_dict())
    print(x[x.symbol.isin(['MU','SNDK'])&x.d.dt.month.isin([9,1])&(x.d>='2025-09')].groupby('symbol').head(5)[['d','symbol','react','surpct','e_age','phr','w_demand','w_ai','w_supply','revg','g_r60','g_up','peers']].to_string())
