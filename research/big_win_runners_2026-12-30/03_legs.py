"""One call per (week, stock, delta) with its full daily sellable-price path."""
import sys,importlib.util,warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_runners'; H=Path(__file__).parent; NT=50
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
W=load(H/'01_fetch_wide.py','wide'); B=load(R/'research/big_win_book_2026-12-30/02_build.py','bw_build')
def bs(S,K,T,v):
    T=np.maximum(T,1e-6); s=v*np.sqrt(T); d1=np.log(S/K)/s+.045*T/s+s/2; return S*norm.cdf(d1)-K*np.exp(-.045*T)*norm.cdf(d1-s)
def one(a):
    f,g,c,rc,vw,sess=a; q=pd.read_parquet(f); e=pd.Timestamp(Path(f).stem); q['d']=pd.to_datetime(q.d); q=q[q.d<=e]; by={k:x.set_index('d') for k,x in q.groupby('sym')}; out=[];Q=[]
    for t in g.itertuples():
        root=t.symbol.replace('.',''); rr=rc[t.symbol]; dd=sess[(sess>=t.ent)&(sess<=e)]; r=rr.reindex(dd); a_=c[t.symbol].reindex(dd)
        if len(dd)<5 or pd.isna(r.iloc[0]): continue
        fac=(a_/r)/(a_/r).iloc[0]; fac=fac.where((fac-1).abs()>.04,1.).ffill(); und=(r*fac).ffill().values; pre=(fac==1).values; cal=np.array((e-dd).days)/365.
        for dl,ks in W.asked(t.S,t.sig,t.T).items():
            tg=W.k_of(t.S,t.sig,t.T,dl); best=None
            for k in ks:
                x=by.get(f'{root}{e:%y%m%d}C{int(round(k*1000)):08d}')
                if x is None or t.d not in x.index or x.at[t.d,'v']<50: continue
                z=abs(np.log(k/tg))/(t.sig*t.T**.5)
                if z<=.25 and (best is None or z<best[0]): best=(z,k,x)
            if best is None: continue
            _,k,x=best; row=dict(d=t.d,ent=t.ent,exp=e,symbol=t.symbol,delta=dl,S=t.S,K=k,sig=t.sig,prem0=x.at[t.d,'vw'],vol0=x.at[t.d,'v'],fill=False,n=len(dd))
            if t.ent in x.index and x.at[t.ent,'v']>=10:
                y=x.reindex(dd); ep=y.vw.iloc[0]; s0=vw[t.symbol].get(t.ent,np.nan); s0=s0 if s0>0 else und[0]; px,vo=y.vw.values,y.v.fillna(0).values; real=pre&(vo>=10); u=und.copy(); u[0]=s0
                Q.append((px,vo,u,pre,np.full(len(dd),k),cal,t.sig)); hh=np.where(real,y.h.values,0.); pk=np.where(real,px,0.); row.update(fill=True,ep=ep,evol=vo[0],peak=pk[1:].max()/ep,peak_hi=hh[1:].max()/ep,t_peak=int(pk[1:].argmax())+1,traded=float((vo[1:]>=5).mean()),split=bool((~pre).any()),und_max=und[1:].max()/s0-1,und_end=und[-1]/s0-1,mi=len(Q)-1)
            out.append(row)
    # marks: real daily average when >= 5 traded, else Black-Scholes at the last implied volatility seen; value at expiry = intrinsic
    n=[len(z[0]) for z in Q]; px,vo,u,pre,K,cal=(np.concatenate([z[i] for z in Q]) for i in range(6)); sg=np.repeat([z[6] for z in Q],n); ok=pre&(vo>=5); w=np.full(len(px),np.nan); w[ok]=B.bs_iv(px[ok],u[ok],K[ok],np.maximum(cal[ok],.004),'C')
    leg=np.repeat(np.arange(len(Q)),n); day=np.concatenate([np.arange(k) for k in n]); v=pd.Series(w).groupby(leg).ffill().fillna(pd.Series(sg)).values; m=np.where(ok,px,bs(u,K,np.maximum(cal,.001),v)); last=np.r_[leg[1:]!=leg[:-1],True]; m[last]=np.maximum(u[last]-K[last],0)
    M=np.full((len(Q),NT),np.nan); V=np.zeros((len(Q),NT)); I=M.copy(); M[leg,day]=m; V[leg,day]=vo; I[leg,day]=v; x=pd.DataFrame(out); f=x.fill.values; x.loc[f,'iv0']=I[x.mi[f].astype(int),0]
    return x,M,V
def main():
    F,mk,c,rc,vw=B.stock_feats(); sess=c.index[c.SPY.notna()]; p=pd.read_parquet(O/'plan.parquet'); J=[]
    for e,g in p.groupby('exp'):
        sy=[s for s in g.symbol.unique() if s in c]; w=slice(g.d.min(),e); J.append((str(O/f'opt/{e.date()}.parquet'),g,c.loc[w,sy],rc.loc[w,sy],vw.loc[w,sy],sess))
    with Pool(4) as P: r=P.map(one,J,chunksize=1)
    off=0; X=[]
    for x,m,_ in r: x['mi']=x.mi+off; off+=len(m); X.append(x)
    x=pd.concat(X,ignore_index=True); x.to_parquet(O/'legs.parquet'); np.savez_compressed(O/'paths.npz',m=np.concatenate([m for _,m,_ in r]).astype('float32'),v=np.concatenate([v for *_,v in r]).astype('float32')); return x
if __name__=='__main__':
    x=main(); y=x[x.fill]; print(len(x),'filled',len(y),y.groupby('delta')[['peak','peak_hi','traded','split']].describe(percentiles=[.5,.9,.99]).T.round(3).to_string()[:3000]); print('corr end value vs stock',y.und_end.corr(y.peak,'spearman'))
