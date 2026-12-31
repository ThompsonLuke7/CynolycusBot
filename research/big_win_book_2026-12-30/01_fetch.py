"""Point-in-time stock and option daily bars for the big-win book. Free Alpaca data, one paced worker, resumable."""
import sys,time,argparse
from pathlib import Path
import numpy as np,pandas as pd,requests
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_book'; O.mkdir(parents=True,exist_ok=True)
env={}
for l in open(R/'.env'):
    if '=' in l and not l.startswith('#'):
        k,v=l.strip().split('=',1); env[k]=v.strip().strip('"\'')
H={'APCA-API-KEY-ID':env['APCA_API_KEY_ID'],'APCA-API-SECRET-KEY':env['APCA_API_SECRET_KEY']}; ses=requests.Session(); last=[0.]
def get(url,p,rpm):
    out=[]
    while True:
        for k in range(8):
            w=60/rpm-(time.time()-last[0]); time.sleep(max(0,w)); last[0]=time.time()
            try: r=ses.get(url,headers=H,params=p,timeout=60)
            except requests.RequestException: time.sleep(5*(k+1)); continue
            if r.status_code==429 or r.status_code>=500: time.sleep(10*(k+1)); continue
            break
        else: raise RuntimeError('retries exhausted')
        r.raise_for_status(); j=r.json()
        for s,b in (j.get('bars') or {}).items(): out+=[(s,x['t'][:10],x['o'],x['h'],x['l'],x['c'],x['v'],x.get('n'),x.get('vw')) for x in b]
        if not j.get('next_page_token'): return out
        p=dict(p,page_token=j['next_page_token'])
C=['sym','d','o','h','l','c','v','n','vw']
def universe():
    sm=pd.read_parquet(R/'Data/research/pit_universe/symbol_months.parquet'); y=pd.read_parquet(R/'Data/research/pit_universe/symbols.parquet')
    sm=sm.merge(y[['symbol','kind']],on='symbol'); sm['mo']=pd.to_datetime(sm.month,utc=True).dt.strftime('%Y-%m'); sm['dv']=sm.volume*sm.vwap
    sm=sm[(sm.kind=='stock')&(sm.mo>='2024-01')&(sm.close>=5)&(sm.mo<='2026-09')]; sm['rk']=sm.groupby('mo').dv.rank(ascending=False,method='first')
    u=sm[sm.rk<=500][['mo','symbol','rk','dv']].copy(); u['use_mo']=(pd.PeriodIndex(u.mo,freq='M')+1).astype(str); return u
def stocks(u,rpm):
    sy=sorted(u.symbol.unique())+['SPY','QQQ','IWM']
    for a in ('raw','all'):
        f=O/f'stock_{a}.parquet'
        if f.exists(): continue
        r=[]
        for i in range(0,len(sy),100): r+=get('https://data.alpaca.markets/v2/stocks/bars',dict(symbols=','.join(sy[i:i+100]),timeframe='1Day',start='2022-12-01',end='2026-12-29',adjustment=a,feed='sip',limit=10000),rpm)
        pd.DataFrame(r,columns=C).to_parquet(f); print(a,len(r),flush=True)
def third_fri(p):
    d=pd.Timestamp(p.start_time); return d+pd.Timedelta(days=(4-d.dayofweek)%7+14)
def plan(u):
    raw=pd.read_parquet(O/'stock_raw.parquet'); raw['d']=pd.to_datetime(raw.d); px=raw.pivot_table(index='d',columns='sym',values='c')
    days=px.index[px.SPY.notna()]; dec=pd.Series(days,index=days).groupby(days.to_period('W')).max(); dec=dec[(dec>='2024-02-01')&(dec<='2026-08-31')]
    exps=[third_fri(p) for p in pd.period_range('2024-02','2026-12',freq='M')]; exps=[e if e in days or e>days.max() else days[days<e].max() for e in exps]
    rows=[]
    for d in dec:
        nx=days[days>d][0]; e=min(x for x in exps if (x-nx).days>=28)
        if e>pd.Timestamp('2026-09-30'): continue
        for s in u[u.use_mo==d.strftime('%Y-%m')].symbol:
            S=px.at[d,s] if s in px else np.nan
            if 5<=S<10000: rows.append((d,nx,e,s,S))
    p=pd.DataFrame(rows,columns=['d','ent','exp','symbol','S']); p.to_parquet(O/'plan.parquet'); return p
def strikes(S):
    st=next((x for x in (.5,1,2.5,5,10,25,50) if x>=.0125*S),100); a=np.arange(np.floor(.955*S/st),np.ceil(1.12*S/st)+1)*st
    big=st*2 if st not in(1,) else 2.5; b=np.arange(np.floor(.93*S/big),np.ceil(1.13*S/big)+1)*big; return sorted(set(np.round(np.r_[a,b],2)))
def options(p,rpm):
    dd=O/'opt'; dd.mkdir(exist_ok=True)
    for e,g in p.groupby('exp'):
        f=dd/f'{e.date()}.parquet'
        if f.exists(): continue
        t=time.time(); sy=set()
        for s,S in zip(g.symbol,g.S):
            root=s.replace('.','')
            for k in strikes(S):
                if k<=0: continue
                t_=f'{root}{e:%y%m%d}%s{int(round(k*1000)):08d}'; sy.add(t_%'C')
                if .955<=k/S<=1.045: sy.add(t_%'P')
        sy=sorted(sy); r=[]
        for i in range(0,len(sy),100): r+=get('https://data.alpaca.markets/v1beta1/options/bars',dict(symbols=','.join(sy[i:i+100]),timeframe='1Day',start=str(g.d.min().date()),end=str((e+pd.Timedelta(days=1)).date()),limit=10000),rpm)
        q=pd.DataFrame(r,columns=C); q.to_parquet(f.with_suffix('.part')); f.with_suffix('.part').rename(f); print(e.date(),'asked',len(sy),'listed+traded',q.sym.nunique(),'rows',len(q),'names',g.symbol.nunique(),round(time.time()-t),'s',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--rpm',type=int,default=130); a=a.parse_args(); u=universe(); u.to_parquet(O/'universe.parquet'); stocks(u,a.rpm); p=plan(u); print('decisions',p.d.nunique(),'rows',len(p),'names',p.symbol.nunique(),'expiries',p.exp.nunique(),flush=True); options(p,a.rpm); print('DONE',flush=True)
