"""Wider strikes (delta .5 .35 .2 .1) for the big_win_book weeks. Free Alpaca data, one paced worker, resumable."""
import sys,time,importlib.util
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]; B=R/'Data/research/big_win_book'; O=R/'Data/research/big_win_runners'
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
F=load(R/'research/big_win_book_2026-12-30/01_fetch.py','bw_fetch')
DEL=(.5,.35,.2,.1)
def step(S): return next((x for x in (.5,1,2.5,5,10,25,50) if x>=.0125*S),100)
def k_of(S,sig,T,d): return S*np.exp(-norm.ppf(d)*sig*T**.5+.5*sig*sig*T)
def asked(S,sig,T):
    """{delta: strikes asked that week}: grid neighbours of the target, fine and coarse grid. Uses only S and past volatility."""
    out={}
    for d in DEL:
        k=k_of(S,sig,T,d); st=step(S); v=set()
        for g in (st,2.5 if st==1 else st*2): v|={np.floor(k/g)*g,np.ceil(k/g)*g}
        out[d]=sorted({round(float(x),2) for x in v if x>0})
    return out
def plan():
    p=pd.read_parquet(B/'plan.parquet'); a=pd.read_parquet(B/'stock_all.parquet',columns=['sym','d','c']); a['d']=pd.to_datetime(a.d); c=a.pivot_table(index='d',columns='sym',values='c'); lr=np.log(c).diff()
    s=(lr.rolling(20,min_periods=16).std()+lr.rolling(60,min_periods=48).std())/2*252**.5
    p['sig']=s.stack().reindex(pd.MultiIndex.from_arrays([p.d,p.symbol])).values; p['T']=(p.exp-p.d).dt.days/365
    return p[p.sig.between(.05,4)].reset_index(drop=True)
if __name__=='__main__':
    p=plan(); p.to_parquet(O/'plan.parquet'); print('rows',len(p),flush=True)
    for e,g in p.groupby('exp'):
        f=O/f'opt/{e.date()}.parquet'
        if f.exists(): continue
        t=time.time(); sy=set()
        for r in g.itertuples():
            for ks in asked(r.S,r.sig,r.T).values():
                for k in ks: sy.add(f"{r.symbol.replace('.','')}{e:%y%m%d}C{int(round(k*1000)):08d}")
        old=B/f'opt/{e.date()}.parquet'; oq=pd.read_parquet(old); oq=oq[oq.sym.isin(sy)]; new=sorted(sy-set(oq.sym)); r=[]
        for i in range(0,len(new),100): r+=F.get('https://data.alpaca.markets/v1beta1/options/bars',dict(symbols=','.join(new[i:i+100]),timeframe='1Day',start=str(g.d.min().date()),end=str((e+pd.Timedelta(days=1)).date()),limit=10000),150)
        q=pd.concat([oq,pd.DataFrame(r,columns=F.C)],ignore_index=True); q.to_parquet(f.with_suffix('.part')); f.with_suffix('.part').rename(f); print(e.date(),'asked',len(sy),'new',len(new),'traded',q.sym.nunique(),round(time.time()-t),'s',flush=True)
    print('DONE',flush=True)
