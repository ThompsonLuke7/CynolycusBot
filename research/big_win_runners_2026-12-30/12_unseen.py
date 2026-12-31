"""The single 2017-2023 read. steps: stocks | plan | quotes | read. See PREREG_2017_2023.md."""
import sys,importlib.util,warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R)); H=Path(__file__).parent; O=R/'Data/research/big_win_runners/unseen'; (O/'q').mkdir(parents=True,exist_ok=True)
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
W=load(H/'01_fetch_wide.py','wide'); F=W.F; B=load(R/'research/big_win_book_2026-12-30/02_build.py','bw_build'); B.O=O; X=load(H/'02_context.py','ctx')
def universe():
    sm=pd.read_parquet(R/'Data/research/pit_universe/symbol_months.parquet'); y=pd.read_parquet(R/'Data/research/pit_universe/symbols.parquet'); sm=sm.merge(y[['symbol','kind']],on='symbol'); sm['mo']=pd.to_datetime(sm.month,utc=True).dt.strftime('%Y-%m'); sm['dv']=sm.volume*sm.vwap
    sm=sm[(sm.kind=='stock')&sm.mo.between('2016-12','2023-11')&(sm.close>=5)]; sm['rk']=sm.groupby('mo').dv.rank(ascending=False,method='first'); u=sm[sm.rk<=500][['mo','symbol']].copy(); u['use']=(pd.PeriodIndex(u.mo,freq='M')+1).astype(str); return u
def stocks():
    sy=sorted(universe().symbol.unique())+['SPY','QQQ','IWM']; print('names',len(sy),flush=True)
    for a in('raw','all'):
        f=O/f'stock_{a}.parquet'
        if f.exists(): continue
        r=[]
        for i in range(0,len(sy),100): r+=F.get('https://data.alpaca.markets/v2/stocks/bars',dict(symbols=','.join(sy[i:i+100]),timeframe='1Day',start='2016-01-04',end='2024-02-20',adjustment=a,feed='sip',limit=10000),170)
        pd.DataFrame(r,columns=F.C).to_parquet(f); print(a,len(r),flush=True)
def plan():
    fe,mk,c,rc,vw=B.stock_feats(); days=c.index[c.SPY.notna()]; dec=pd.Series(days,index=days).groupby(days.to_period('W')).max(); dec=dec[(dec>='2017-01-20')&(dec<='2023-12-15')]; u=universe(); lr=np.log(c).diff(); sg=(lr.rolling(20,min_periods=16).std()+lr.rolling(60,min_periods=48).std())/2*252**.5
    ex=[F.third_fri(p) for p in pd.period_range('2017-01','2024-02',freq='M')]; ex=[e if e in days else days[days<e].max() for e in ex]; P=[]
    for d in dec:
        nx=days[days>d][0]; e=min(x for x in ex if (x-nx).days>=28); s=[k for k in u[u.use==d.strftime('%Y-%m')].symbol if k in c and 5<=rc.at[d,k]<10000]; P.append(pd.DataFrame(dict(d=d,ent=nx,exp=e,symbol=s,S=rc.loc[d,s].values,sig=sg.loc[d,s].values)))
    x=pd.concat(P); x=x[x.sig.between(.05,4)].reset_index(drop=True); x['k']=x.symbol.str.replace('.','-',regex=False); ks=set(x.k)
    e=pd.read_parquet(R/'signals/news/data/processed/yahoo_earnings_events.parquet'); e=e[e.ticker.isin(ks)&e.reported_eps.notna()&e.eps_estimate.notna()]; e=e.assign(surp=np.sign(e.reported_eps-e.eps_estimate),at=e.available_date.astype('datetime64[ns]'))[['ticker','at','surp']].sort_values('at').rename(columns=dict(ticker='k')); x['now']=x.d.astype('datetime64[ns]')+pd.Timedelta(hours=16); x=x.sort_values('now')
    x=pd.merge_asof(x,e.assign(ea=e['at']),left_on='now',right_on='at',by='k').drop(columns='at'); x.loc[(x.now-x.ea).dt.days>100,'surp']=np.nan
    q=X.revenue.__globals__['pd'].read_parquet(R/'Data/research/fundamentals/sec_quarterly_facts.parquet'); q=q[(q.metric=='revenue')&q.ticker.isin(ks)&(q.value>0)]
    old=X.revenue.__code__.co_consts; assert '2021-06' in old; import types; rev=types.FunctionType(X.revenue.__code__.replace(co_consts=tuple('2015-01' if v=='2021-06' else v for v in old)),X.revenue.__globals__,'revenue',X.revenue.__defaults__)   # same code, earlier start date
    rv=rev(ks,q).rename(columns=dict(ticker='k')); rv['at']=rv['at'].astype('datetime64[ns]'); x=pd.merge_asof(x,rv[['k','at','revg']].assign(ra=rv['at']),left_on='now',right_on='at',by='k').drop(columns='at'); x.loc[(x.now-x.ra).dt.days>200,'revg']=np.nan
    x['surpct']=x['phr']=np.nan; g=X.groups(x.sort_values(['d','symbol']),c,lr); x=x.merge(g[['d','symbol','g_r60']],on=['d','symbol'],how='left'); ix=pd.MultiIndex.from_arrays([x.d,x.symbol])
    for k in('r60','hi52','e50'): x[k]=fe[k].stack().reindex(ix).values
    x['q60'],x['qg']=x.groupby('d').r60.rank(pct=True),x.groupby('d').g_r60.rank(pct=True); x['story']=(x.surp>0)&(x.revg>=.2); x['rule']=(x.q60>=.8)&(x.hi52>=.9)&(x.e50>0)&(x.qg>=.8)&x.story; x['vb']=x.groupby('d').sig.transform(lambda s:pd.qcut(s,5,labels=False)); rng=np.random.default_rng(0); x=x.sort_values(['d','symbol']).reset_index(drop=True); x['u']=rng.random(len(x))
    x['arm']=np.where(x.rule,'rule',''); w=x[~x.rule&x.story]; x.loc[w.index[w.groupby('d').u.rank()<=40],'arm']='story'; w=x[~x.story&x.surp.notna()]; x.loc[w.index[w.groupby('d').u.rank()<=40],'arm']='control'; x=x[x.arm!=''].copy()
    e20=(c>c.ewm(span=20).mean()); pos={d:i for i,d in enumerate(days)}; rows=[]
    for t in x.itertuples():
        a,b=pos[t.ent],pos[t.exp]; dd=days[a:b+1]; r=rc[t.symbol].reindex(dd); 
        if pd.isna(r.iloc[0]): rows.append((None,)*3); continue
        fac=(c[t.symbol].reindex(dd)/r); fac=fac/fac.iloc[0]; fac=fac.where((fac-1).abs()>.04,1.).ffill(); und=(r*fac).ffill(); up=e20[t.symbol].reindex(dd).values.astype(bool); arm=np.maximum.accumulate(up); br=np.where(arm[1:]&~up[1:])[0]; j=min(br[0]+2,len(dd)-1) if len(br) else len(dd)-1; rows.append((dd[j],und.iloc[-1],bool((fac.iloc[:j+1]!=1).any())))
    x['xd'],x['end'],x['split']=zip(*rows); x=x[x.xd.notna()]; x.to_parquet(O/'plan.parquet'); print(x.groupby('arm').agg(n=('symbol','size'),names=('symbol','nunique')).to_string(),'\nweeks',x.d.nunique(),'rule per year',x[x.rule].groupby(x.d.dt.year).size().to_dict())
def osi(s,e,k): return f"{s.replace('.',''):<6}{e:%y%m%d}C{int(round(k*1000)):08d}"
def quotes():
    from scripts.research_data.fetch_databento import load_key
    import databento as db
    c=db.Historical(load_key()); x=pd.read_parquet(O/'plan.parquet'); J={}
    for t in x.itertuples():
        a=W.asked(t.S,t.sig,(t.exp-t.d).days/365); s=[osi(t.symbol,t.exp,k) for dl in((.35,.2) if t.arm=='rule' else (.35,)) for k in a[dl]]
        for d in {t.ent,t.xd}-({t.exp}): J.setdefault(d,set()).update(s)
    J=[(d,sorted(s)) for d,s in sorted(J.items()) if not (O/f'q/{d.date()}.parquet').exists()]
    def kw(d,s): a=pd.Timestamp(f'{d.date()} 12:00',tz='America/New_York').tz_convert('UTC'); return dict(dataset='OPRA.PILLAR',schema='cbbo-1m',symbols=s,stype_in='raw_symbol',start=a.isoformat(),end=(a+pd.Timedelta(minutes=5)).isoformat())
    def retry(f,**k):
        import time
        for i in range(6):
            try: return f(**k)
            except Exception as e:
                if 'None of the symbols' in str(e): return None      # none of these strikes was ever listed
                if i==5 or '402' in str(e): raise
                time.sleep(4*(i+1))
    if '--buy' not in sys.argv:
        z=J[::25]; 
        with ThreadPoolExecutor(12) as ex: k=list(ex.map(lambda j:sum(retry(c.metadata.get_cost,**kw(j[0],j[1][i:i+1900])) or 0 for i in range(0,len(j[1]),1900)),z))
        print('days',len(J),'symbols',sum(len(s) for _,s in J),'estimated $',round(sum(k)*sum(len(s) for _,s in J)/sum(len(s) for _,s in z),3)); return
    def buy(j):
        q=[retry(c.timeseries.get_range,**kw(j[0],j[1][i:i+1900])) for i in range(0,len(j[1]),1900)]; q=pd.concat([v.to_df() for v in q if v is not None]+[pd.DataFrame(columns=['symbol','bid_px_00','ask_px_00'])]); q=q[(q.bid_px_00>0)&(q.ask_px_00>q.bid_px_00)] if len(q) else pd.DataFrame(columns=['symbol','bid_px_00','ask_px_00']); q=q.groupby('symbol')[['bid_px_00','ask_px_00']].median().reset_index(); p=O/f'q/{j[0].date()}.parquet'; q.to_parquet(p.with_suffix('.part')); p.with_suffix('.part').rename(p); return len(q)
    with ThreadPoolExecutor(24) as ex: print('rows',sum(ex.map(buy,J)))
if __name__=='__main__': {'stocks':stocks,'plan':plan,'quotes':quotes}[sys.argv[1]]()
