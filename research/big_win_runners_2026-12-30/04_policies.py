"""Setup groups x strikes x exits, per PLAN.md. Writes trades.parquet (one row per filled call with every exit's multiple)."""
import sys,importlib.util,warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; O=R/'Data/research/big_win_runners'; H=Path(__file__).parent
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
L=load(H/'03_legs.py','legs'); B=L.B
def hs(px,vol):
    t=B.spreads().set_index(['pb','vb'])['median']; T=np.full((len(B.PB)-1,len(B.VB)-1),t.max())
    for (i,j),v in t.items(): T[int(i),int(j)]=v
    a=np.clip(np.digitize(px,B.PB[1:-1],right=True),0,T.shape[0]-1); b=np.clip(np.digitize(vol,B.VB[1:-1],right=True),0,T.shape[1]-1); return T[a,b]
def build(mult=1.):
    x=pd.read_parquet(O/'legs.parquet'); z=np.load(O/'paths.npz'); f=x[x.fill].copy(); f['mi']=f.mi.astype(int); M=z['m'][f.mi].astype(float); V=z['v'][f.mi]; n=f.n.values
    F,mk,c,rc,vw=B.stock_feats(); sess=c.index[c.SPY.notna()]; e20,e50=c.ewm(span=20).mean(),c.ewm(span=50).mean(); si=np.searchsorted(sess,f.ent.values); ci={s:i for i,s in enumerate(c.columns)}; cc=np.array([ci[s] for s in f.symbol])
    ab=lambda E:(c>E).reindex(sess).values; a20,a50=ab(e20),ab(e50); D=np.minimum(si[:,None]+np.arange(L.NT),len(sess)-1); U20,U50=a20[D,cc[:,None]],a50[D,cc[:,None]]
    half=np.clip(hs(np.nan_to_num(M),np.maximum(V,10))*mult,0,.6); bid=M*(1-half); r=np.arange(len(f)); cost=f.ep.values*(1+hs(f.ep.values,f.evol.values)*mult); G=bid/cost[:,None]; last=n-1; end=G[r,last]
    tix=np.arange(L.NT); G2=np.where((tix>0)&(tix<=last[:,None]),G,-1); hit=G2>=2; h=hit.any(1); t2=np.where(h,hit.argmax(1),999); real=V>=10
    armed=np.maximum.accumulate(U20,axis=1); br=armed&~U20&(tix>=1); tb=np.where(br.any(1),br.argmax(1)+1,999); tt=np.minimum(tb,last); trail=G[r,tt]
    first=t2<=tt; aft=br&(tix>=t2[:,None]); ta=np.minimum(np.where(aft.any(1),aft.argmax(1)+1,999),last)
    f['x2']=np.where(h,2.,end); f['hold']=end; f['trail']=trail; f['house']=np.where(first,1+.5*trail,trail); f['houseH']=np.where(h,1+.5*end,end); f['cost']=cost; f['ceil']=f.peak
    f['t_exit']=tt
    # roll: house, but with a 50-day stop, and the remainder moves to the next monthly 6 sessions before expiry while above the 50-day average
    key={(d,s,dl):i for i,(d,s,dl) in enumerate(zip(f.d,f.symbol,f.delta))}; wk=np.sort(f.d.unique()); ent=f.ent.values; we=f.groupby('d').ent.first().reindex(wk).values; exp=f.exp.values; sy=f.symbol.values; dl=f.delta.values; out=np.empty(len(f)); outC=np.empty(len(f)); ks_=c.values[np.searchsorted(c.index,f.d.values),cc]/f.S.values; legs=np.ones(len(f),int); days=np.zeros(len(f),int); mxv=np.empty(len(f))
    def leg(i,stop_from=1):
        a=np.where(~U50[i,stop_from:last[i]+1])[0]; b=a[0]+stop_from+1 if len(a) else 999; q=max(last[i]-6,1); k=min(b,last[i]); return (k,'stop') if b<=q else (q,'roll')
    for i in range(len(f)):
        cash,u,val,j,seen=0.,1.,1.,i,False; tot=0; cc_,q_=0.,1.
        while True:
            k,why=leg(j); g=G[j]
            if not seen and h[j] and val>=1 and t2[j]<=k: cash+=.5*val*2; u=.5; seen=True; cc_+=.5*q_*2*cost[j]; q_*=.5
            v=u*val*g[k]; tot+=k; day=sess[min(si[j]+k,len(sess)-1)]
            if why=='stop' or legs[i]>=18: cc_+=q_*cost[j]*g[k]; break
            cand=wk[(we>=np.datetime64(day))][:1]; nj=key.get((pd.Timestamp(cand[0]),sy[i],dl[i])) if len(cand) else None
            if nj is None or exp[nj]<=exp[j]: 
                v=u*val*g[last[j]]; tot+=last[j]-k; cc_+=q_*cost[j]*g[last[j]]; break
            sale=q_*cost[j]*g[k]; q_*=ks_[nj]/ks_[j]; q2=min(q_,sale/cost[nj]); cc_+=sale-q2*cost[nj]; q_=q2; val=val*g[k]; j=nj; legs[i]+=1
        out[i]=cash+v; outC[i]=cc_/cost[i]; days[i]=tot
    f['roll']=out; f['rollC']=outC; f['legs']=legs; f['roll_days']=days
    # context
    C=pd.read_parquet(O/'context.parquet'); f=f.merge(C,on=['d','symbol'],how='left'); ix=pd.MultiIndex.from_arrays([f.d,f.symbol])
    for k,v in F.items(): f[k]=v.stack().reindex(ix).values
    for k in mk: f[k]=mk[k].reindex(f.d).values
    p=pd.read_parquet(O/'plan.parquet')[['d','symbol']].merge(C[['d','symbol','g_r60']],on=['d','symbol'],how='left'); p['r60']=F['r60'].stack().reindex(pd.MultiIndex.from_arrays([p.d,p.symbol])).values
    p['q60']=p.groupby('d').r60.rank(pct=True); p['qg']=p.groupby('d').g_r60.rank(pct=True); f=f.merge(p[['d','symbol','q60','qg']],on=['d','symbol'],how='left')
    f['leader']=(f.q60>=.8)&(f.hi52>=.9)&(f.e50>0); f['hot']=f.qg>=.8; f['story']=(f.surp>0)&((f.revg>=.2)|(f.phr>=2)|(f.guide>=.08)); f['start']=(f.hi20>0)&(f.volr>=1.5); f['junk']=(f.e200<0)&(f.q60<=.4)
    f['three']=f.leader&f.hot&f.story; f['all4']=f.three&f.start; f['every']=True; f['mo']=f.d.dt.strftime('%Y-%m'); return f
def bs(x,col,n=2000,seed=0):
    g=x.groupby('mo')[col].agg(['sum','size']).values; i=np.random.default_rng(seed).integers(0,len(g),(n,len(g))); return np.percentile(g[i,0].sum(1)/g[i,1].sum(1)-1,[2.5,97.5])
if __name__=='__main__':
    f=build(); f.to_parquet(O/'trades.parquet'); print('trades',len(f),'weeks',f.d.nunique(),'| MU/SNDK legs',f.symbol.isin(['MU','SNDK']).sum(),'| corr hold vs stock',round(f.hold.corr(f.und_end,'spearman'),2))
    rows=[]
    for g in('every','junk','leader','hot','story','start','three','all4'):
        for dl in L.W.DEL:
            y=f[f[g]&(f.delta==dl)]
            if len(y)<20: continue
            q=dict(setup=g,delta=dl,n=len(y),names=y.symbol.nunique(),**{f'>={k}x':round(100*(y.peak>=k).mean(),1) for k in(2,5,10)})
            for k in('x2','hold','trail','house','houseH','roll','rollC'): q[k]=round(100*(y[k].mean()-1))
            for k in('hold','rollC'): lo,hi=bs(y,k); q[k+'_ci']=f'{100*lo:.0f}..{100*hi:.0f}'
            rows.append(q)
    r=pd.DataFrame(rows); r.to_csv(O/'table_setups.csv',index=False); print(r.to_string())
