"""T3: could entry-time facts have separated our winners from losers?"""
from pathlib import Path
import pickle,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
O=Path(__file__).resolve().parents[2]/'Data/research/tail_capture_20261229'
g=pd.read_pickle(O/'cf.pkl'); g=g[g.hold.notna()].copy(); B,U=pickle.load(open(O/'bars.pkl','rb'))
g['day']=g.ent.dt.tz_convert('America/New_York').dt.normalize().dt.tz_localize(None)
D={s:pd.DataFrame(v).assign(d=lambda q:pd.to_datetime(q.t.str[:10])).set_index('d') for s,v in U.items()}
def feat(t):
    u=D.get(t.und); s=D['SPY']
    if u is None: return {}
    p=u[u.index<t.day]; q=s[s.index<t.day]
    if len(p)<21: return {}
    sg=1 if t.cp=='C' else -1; c=p.c; S=c.iloc[-1]; lr=np.log(c).diff(); rv=lr.tail(20).std()*252**.5; T=max(t.dte,.5)/365
    fut=lambda x:x[(x.index>=t.day)&(x.index<=t.exp)].c.iloc[-1]/x[x.index<t.day].c.iloc[-1]-1
    return dict(dte=t.dte,money=sg*(S/t.K-1),prem=t.e0/S,cheap=rv*T**.5*.4*S/t.e0,rv=rv,r5=sg*(S/c.iloc[-6]-1),r20=sg*(S/c.iloc[-21]-1),hi20=sg*(S/c.tail(20).max()-1),volr=p.v.iloc[-1]/p.v.tail(20).mean(),spy5=sg*(q.c.iloc[-1]/q.c.iloc[-6]-1),put=float(sg<0),price=np.log(S),hour=t.ent.hour+t.ent.minute/60,FUT_spy=sg*fut(s),FUT_u=sg*fut(u))
F=pd.DataFrame([feat(t) for t in g.itertuples()],index=g.index); X=[c for c in F if not c.startswith('FUT')]
g=pd.concat([g[['m','day','und','maxx','hold','r','pnl']],F],axis=1).dropna(subset=X); rng=np.random.default_rng(0)
mods=dict(logit=lambda:make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=.1,max_iter=500)),forest=lambda:RandomForestClassifier(150,min_samples_leaf=15,n_jobs=2,random_state=0))
def oof(x,y,mk):
    p=np.full(len(x),np.nan)
    for a,b in GroupKFold(5).split(x,y,x.day): p[b]=mk().fit(x[X].iloc[a],y[a]).predict_proba(x[X].iloc[b])[:,1]
    return p
for n,x in [('swing',g[~g.m.isin(['intraday_structure','spy_daytrader'])]),('intraday',g[g.m.isin(['intraday_structure','spy_daytrader'])])]:
    y=(x.maxx>=2).astype(int).values; print(f'\n{n}: n={len(x)} days={x.day.nunique()} reached2x={y.mean():.3f}')
    for k,mk in mods.items():
        p=oof(x,y,mk); a=roc_auc_score(y,p); ds=x.day.unique(); ix=x.reset_index(drop=True).groupby(x.day.values).indices; bs=[]
        for _ in range(400):
            j=np.concatenate([ix[d] for d in rng.choice(ds,len(ds))]); 
            if 0<y[j].mean()<1: bs.append(roc_auc_score(y[j],p[j]))
        nul=[roc_auc_score(z,oof(x,z,mk)) for z in (rng.permutation(y) for _ in range(10))] if k=='logit' else []
        top=p>=np.quantile(p,.8); print(k,'AUC',round(a,3),np.percentile(bs,[2.5,97.5]).round(3),'shuffled',np.round([min(nul),max(nul)],2) if nul else '','| top fifth reached 2x',round(y[top].mean(),3),'actual return top/rest',round(x.r[top].mean(),3),round(x.r[~top].mean(),3))
    print('hindsight: AUC of underlying move after entry',round(roc_auc_score(y,x.FUT_u),3),'| of SPY move after entry',round(roc_auc_score(y,x.FUT_spy),3)); print('2x share by after-entry SPY direction right/wrong',round(y[x.FUT_spy>0].mean(),3),round(y[x.FUT_spy<=0].mean(),3))
    print({c:round(roc_auc_score(y,x[c]),3) for c in X})
