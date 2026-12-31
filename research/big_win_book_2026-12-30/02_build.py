"""Decision-week dataset: stock facts at the close, option entry next session, label = did the call double. See PREREGISTRATION.md."""
import glob,sys,importlib.util
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_book'; RF=.045
PB=[0,.25,.5,1,2,5,10,20,1e9]; VB=[-1,9,49,249,999,1e12]
def spreads():
    """Median half-spread / mid by option price and volume, recorded 16:00 chains, 21-65 DTE, near the money."""
    f=O/'half_spread.parquet'
    if f.exists(): return pd.read_parquet(f)
    fs=sorted(glob.glob(str(R/'Data/dealer_positioning/iv_surface/2026*/iv_contracts.parquet')))[::4]; r=[]
    for p in fs:
        q=pd.read_parquet(p,columns=['dte','strike','option_type','bid','ask','volume','spot','non_standard']); q=q[(q.option_type=='C')&q.dte.between(21,65)&(q.strike/q.spot).between(.95,1.12)&(q.bid>0)&(q.ask>q.bid)&~q.non_standard.astype(bool)&(q.volume>=10)]
        m=(q.bid+q.ask)/2; r.append(pd.DataFrame(dict(pb=pd.cut(m,PB,labels=False),vb=pd.cut(q.volume,VB,labels=False),hs=(q.ask-q.bid)/2/m)))
    t=pd.concat(r).groupby(['pb','vb']).hs.agg(['median','size']).reset_index(); t.to_parquet(f); return t
def bs_iv(px,S,K,T,cp):
    lo,hi=np.full(len(px),.03),np.full(len(px),5.)
    for _ in range(50):
        m=(lo+hi)/2; d1=(np.log(S/K)+(RF+m*m/2)*T)/(m*T**.5); d2=d1-m*T**.5; v=S*norm.cdf(d1)-K*np.exp(-RF*T)*norm.cdf(d2)
        if cp=='P': v=v-S+K*np.exp(-RF*T)
        up=v<px; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
    return np.where((m<.035)|(m>4.9),np.nan,m)
def stock_feats():
    a=pd.read_parquet(O/'stock_all.parquet'); raw=pd.read_parquet(O/'stock_raw.parquet')
    for x in (a,raw): x['d']=pd.to_datetime(x.d)
    pv=lambda x,c:x.pivot_table(index='d',columns='sym',values=c)
    c,h,l,o=(pv(a,k) for k in 'chlo'); v=pv(raw,'v')*pv(raw,'c'); rc,rvw=pv(raw,'c'),pv(raw,'vw'); lr=np.log(c).diff(); vol=lambda n:lr.rolling(n,min_periods=int(n*.8)).std()*252**.5
    tr=np.maximum(h-l,np.maximum((h-c.shift()).abs(),(l-c.shift()).abs())); F=dict(r1=c.pct_change(fill_method=None),r5=c/c.shift(5)-1,r20=c/c.shift(20)-1,r60=c/c.shift(60)-1,r120=c/c.shift(120)-1,mom12_1=c.shift(21)/c.shift(252)-1,
      hi52=c/h.rolling(252,min_periods=120).max(),lo52=c/l.rolling(252,min_periods=120).min()-1,hi20=c/h.shift().rolling(20).max()-1,e20=c/c.ewm(span=20).mean()-1,e50=c/c.ewm(span=50).mean()-1,e200=c/c.rolling(200,min_periods=120).mean()-1,
      rv10=vol(10),rv20=vol(20),rv60=vol(60),atr=(tr/c).rolling(14).mean(),volr=v/v.shift().rolling(20).mean(),volr5=v.rolling(5).mean()/v.rolling(60).mean(),max20=lr.rolling(20).max(),min20=lr.rolling(20).min(),gap20=(o/c.shift()-1).abs().rolling(20).max(),clv=(c-l)/(h-l),ldv=np.log(v.rolling(20).mean()))
    F['volratio']=F['rv10']/F['rv60']; s=c.SPY; mk=pd.DataFrame(dict(spy5=s/s.shift(5)-1,spy20=s/s.shift(20)-1,spy60=s/s.shift(60)-1,spyrv=vol(20).SPY,spy200=s/s.rolling(200,min_periods=120).mean()-1,breadth50=(F['e50']>0).where(c.notna()).mean(axis=1),iwm20=c.IWM/c.IWM.shift(20)-s/s.shift(20)))
    return F,mk,c,rc,rvw
def outcome(x,s,r,K,ent,e):
    """Best later daily VWAP, best and final intrinsic value (split-safe) for one call after its entry day."""
    w=x[(x.cp=='C')&(x.K==K)&(x.d>ent)&(x.d<=e)].set_index('d').vw; rr=r[(r.index>=ent)&(r.index<=e)]; aa=s.reindex(rr.index)
    if rr.notna().sum()<2 or pd.isna(rr.iloc[0]): return None
    fac=(aa/rr)/(aa/rr).iloc[0]; und=rr*np.where((fac-1).abs()>.04,fac,1.); split=bool(((fac-1).abs()>.04).any()); und=und.ffill()
    iv_=np.maximum(und-K,0); m=w[w.index.isin(fac[(fac-1).abs()<=.04].index)]
    return dict(maxvw=m.max() if len(m) else 0.,maxint=iv_.iloc[1:].max(),fin=iv_.iloc[-1],und_ret=und.iloc[-1]/und.iloc[0]-1,split=split,und_max=und.iloc[1:].max()/und.iloc[0]-1,last_seen=r.last_valid_index())
_s=importlib.util.spec_from_file_location('bw_fetch_b',Path(__file__).with_name('01_fetch.py')); fetch=importlib.util.module_from_spec(_s); _s.loader.exec_module(fetch)
def week_view(x0,S):
    """Only the strikes this week's own price asks for. The files hold every week's strikes for an expiry, so using
    them all tells an early week where the stock later went (the 2026-12-30 v1 leak)."""
    ks=np.round(fetch.strikes(S),3); x0=x0[x0.K.round(3).isin(ks)]; return x0[(x0.cp=='C')|(x0.K/S).between(.955,1.045)]
def one(a):
    f,g,c,rc=a; q=pd.read_parquet(f); e=pd.Timestamp(Path(f).stem); q['d']=pd.to_datetime(q.d); q['K']=q.sym.str[-8:].astype(int)/1000; q['cp']=q.sym.str[-9]; q['root']=q.sym.str[:-15]
    by={k:x for k,x in q.groupby('root')}; out=[]
    for t in g.itertuples():
        x=by.get(t.symbol.replace('.',''))
        if x is None: continue
        x0=week_view(x[x.d==t.d],t.S); C=x0[(x0.cp=='C')&(x0.v>=10)]; E=x[(x.d==t.ent)&(x.cp=='C')&(x.v>=10)].set_index('K').vw
        if C.empty: continue
        P=x0[x0.cp=='P'].set_index('K'); cv,pv=x0[x0.cp=='C'].v.sum(),P.v.sum(); s=c[t.symbol]; r=rc[t.symbol]
        for kind,tgt in (('ATM',1.),('OTM',1.07)):
            j=(C.K/t.S-tgt).abs().idxmin(); K,vv,pc=C.at[j,'K'],C.at[j,'v'],C.at[j,'vw']
            if abs(K/t.S-tgt)>.035: continue
            z=outcome(x,s,r,K,t.ent,e)
            if z is None: continue
            out.append(dict(d=t.d,ent=t.ent,exp=e,symbol=t.symbol,kind=kind,S=t.S,K=K,prem0=pc,oprem=E.get(K,np.nan),ovol=vv,putv=P.vw.get(K,np.nan),cvol=cv,pvol=pv,**z))
    return pd.DataFrame(out)
def main():
    F,mk,c,rc,rvw=stock_feats(); p=pd.read_parquet(O/'plan.parquet'); jobs=[]
    for e,g in p.groupby('exp'):
        f=O/f'opt/{e.date()}.parquet'
        if f.exists(): sy=[s for s in g.symbol.unique() if s in c]; w=slice(g.d.min(),e); jobs.append((str(f),g,c.loc[w,sy],rc.loc[w,sy]))
    with Pool(4) as P: x=pd.concat(P.map(one,jobs,chunksize=1),ignore_index=True)
    x=add_features(x,F,mk,rvw); x=add_costs(x,'ovol','oprem'); x=add_payoffs(x); x=x[x.iv.notna()&x.rvm.notna()]; x.to_parquet(O/'dataset.parquet'); return x
def add_features(x,F,mk,rvw):
    ix=pd.MultiIndex.from_arrays([x.d,x.symbol])
    for k,v in F.items(): x[k]=v.stack().reindex(ix).values
    for k in mk: x[k]=mk[k].reindex(x.d).values
    x['dte']=(x.exp-x.ent).dt.days; T=((x.exp-x.d).dt.days/365).values; Sv=rvw.stack().reindex(ix).values
    ic=bs_iv(x.prem0.values,Sv,x.K.values,T,'C'); ip=bs_iv(x.putv.values,Sv,x.K.values,T,'P'); ip=np.where(x.putv.notna(),ip,np.nan); x['iv']=np.nanmean(np.vstack([ic,ip]),axis=0); x['ivgap']=ic-ip
    x['rvm']=(x.rv20+x.rv60)/2; x['cheap']=x.rvm/x.iv; x['premp']=x.prem0/x.S; x['cpr']=np.log((x.cvol+1)/(x.pvol+1)); x['money']=x.K/x.S-1; x['started']=((x.hi20>0)&(x.volr>=1.5)).astype(int)
    for f in ('r5','r20','r60','mom12_1','hi52','rv20','iv','cheap','volr','premp','cpr'): x['q_'+f]=x.groupby(['d','kind'])[f].rank(pct=True)
    return x
def add_costs(x,vol,px):
    t=spreads().set_index(['pb','vb'])['median']; k=pd.MultiIndex.from_arrays([pd.cut(x[px],PB,labels=False),pd.cut(x[vol],VB,labels=False)]); x['hs']=t.reindex(k).values; x['hs']=x.hs.fillna(t.max()); return x
def add_payoffs(x):
    for mult,n in ((1,''),(2,'_c2')):
        h=x.hs*mult; cost=x.oprem*(1+h); hit=np.maximum(x.maxvw,x.maxint)*(1-h)>=2*cost; x['double'+n]=np.where(cost.notna(),hit,np.nan); x['pay'+n]=np.where(hit,1.,x.fin*(1-h)/cost-1); x['hold'+n]=x.fin*(1-h)/cost-1
    return x
if __name__=='__main__':
    x=main(); print(len(x),x.d.min(),x.d.max(),x.groupby('kind').size().to_dict()); print('nulls',x.isna().mean()[lambda v:v>.02].round(3).to_dict()); print(spreads().pivot(index='pb',columns='vb',values='median').round(3))
    a=x[x.pay.notna()&(x.kind=='ATM')&(x.d<'2026-01-01')]; print('DEVELOPMENT ONLY: names/week',a.groupby('d').size().median(),'corr(hold,stock move)',round(a.hold.corr(a.und_ret,'spearman'),3),'iv med',a.iv.median().round(3),'rv',a.rvm.median().round(3),'half spread med',a.hs.median().round(3),'split share',a.split.mean().round(4))
