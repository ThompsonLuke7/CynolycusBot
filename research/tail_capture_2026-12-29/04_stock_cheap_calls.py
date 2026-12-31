"""T2 of PREREG_cheap_moves.md."""
import glob,os
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; B=R/'Data/options_history/bars/1Day'; U=R/'Data/research/bars_1d_sip_adj'
rows=[];why={}
def no(k): why[k]=why.get(k,0)+1
for tk in sorted(os.listdir(B)):
    f=U/f'{tk}.parquet'
    if not f.exists(): no('no underlying'); continue
    u=pd.read_parquet(f); u.columns=[c.lower() for c in u.columns]
    if not isinstance(u.index,pd.DatetimeIndex): u=u.set_index(next(c for c in u.columns if c in('timestamp','date','t','session')))
    ix=pd.DatetimeIndex(pd.to_datetime(u.index)); ix=ix.tz_convert('America/New_York').tz_localize(None) if ix.tz is not None else ix
    c=pd.Series(u.close.values,ix.normalize()); c=c[~c.index.duplicated()].sort_index(); lr=np.log(c).diff()
    rv=(lr.rolling(20).std()+lr.rolling(60).std())/2*252**.5; m60=c/c.shift(60)-1; hi=c/c.rolling(252,min_periods=120).max()
    for g in (B/tk).glob('*.parquet'):
        e=pd.Timestamp(g.stem)
        if e>pd.Timestamp('2026-09-30'): continue
        o=pd.read_parquet(g)
        if o.empty: no('empty'); continue
        o['d']=pd.to_datetime(o.t,utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize(); o['dte']=(e-o.d).dt.days
        o=o[o.dte.between(20,35)&(o.v>=10)]
        if o.empty: no('no liquid print in window'); continue
        o['cp']=o.osi_symbol.str[-9]; o['K']=o.osi_symbol.str[-8:].astype(int)/1000
        w=o.pivot_table(index=['d','K'],columns='cp',values='vw')
        if not {'C','P'}<=set(w.columns): no('one side only'); continue
        w=w.dropna().reset_index(); w['S']=w.K+w.C-w.P; w=w[(w.K/w.S-1).abs()<=.05]
        if w.empty: no('no near-money pair'); continue
        w=w[w.d==w.d.min()]; w=w.loc[(w.K-w.S).abs().idxmin()]; d=w.d
        ex=c[c.index<=e]
        if d not in c.index or c.index.max()<e or np.isnan(rv.get(d,np.nan)): no('no price or vol'); continue
        rat=ex.iloc[-1]/c[d]; ST=w.S*rat; T=(e-d).days/365; iv=(w.C+w.P)/(w.S*.7979*T**.5); path=w.S*c[(c.index>d)&(c.index<=e)]/c[d]
        rows.append(dict(tk=tk,e=e,d=d,S=w.S,K=w.K,C=w.C,P=w.P,iv=iv,rv=rv[d],cheap=rv[d]/iv,m60=m60[d],hi=hi[d],rat=rat-1,adj=c[d]/w.S,call=max(ST-w.K,0)/(w.C*1.05)-1,strad=abs(ST-w.K)/((w.C+w.P)*1.05)-1,touch=(path.max()-w.K)/(w.C*1.05)>=2))
x=pd.DataFrame(rows); print('skipped',why); print('raw n',len(x),'expiries',x.e.nunique(),'tickers',x.tk.nunique())
x=x[x.iv.between(.05,4)&x.cheap.between(.1,5)]; x['mo']=x.e.dt.to_period('M')
x=x[x.groupby('mo').tk.transform('size')>=15].copy(); x['q']=x.groupby('mo').cheap.transform(lambda v:pd.qcut(v.rank(method='first'),3,labels=False)); x['up']=x.m60>x.groupby('mo').m60.transform('median')
print('n used',len(x),'months',x.mo.nunique()); x.to_parquet(R/'Data/research/tail_capture_20261229/stock_cheap.parquet')
s=lambda g:pd.Series(dict(n=len(g),iv=g.iv.median(),rv=g.rv.median(),call=g.call.mean(),call_med=g.call.median(),strad=g.strad.mean(),fin2x=(g.call>=1).mean(),touch2x=g.touch.mean(),stock=g.rat.mean()))
print(x.groupby('q').apply(s,include_groups=False).round(3)); print(x.groupby(['up','q']).apply(s,include_groups=False).round(3))
rng=np.random.default_rng(0); wk=x.e.unique(); by={w:g for w,g in x.groupby('e')}
def boot(col,f=lambda g:g,n=1500):
    a=np.array([[f(by[w])[lambda g:g.q==j][col].sum() for j in(2,0)]+[(f(by[w]).q==j).sum() for j in(2,0)] for w in wk],float)
    z=a[rng.integers(0,len(a),(n,len(a)))].sum(1); v=z[:,0]/z[:,2]-z[:,1]/z[:,3]; t=a.sum(0); return round(t[0]/t[2]-t[1]/t[3],3),np.percentile(v,[2.5,97.5]).round(3),'MDE80',round(2.8*v.std(),3)
for c in('call','strad','touch','rat'): print('cheap minus expensive',c,*boot(c))
print('trend-up only, call',*boot('call',lambda g:g[g.up])); print('by year',x.groupby([x.e.dt.year,'q']).agg(n=('call','size'),call=('call','mean'),strad=('strad','mean')).round(2).unstack())
