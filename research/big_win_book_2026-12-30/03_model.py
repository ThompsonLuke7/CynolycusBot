"""Walk-forward model and the fixed arms. Development by default; --holdout reads 2026 once and records it."""
import sys,json,time
from pathlib import Path
import numpy as np,pandas as pd,xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent; O=H.parents[1]/'Data/research/big_win_book'; HOLD='--holdout' in sys.argv; KIND='OTM' if '--otm' in sys.argv else 'ATM'
NOT={'d','ent','exp','symbol','kind','S','K','oprem','ovol','putv','cvol','pvol','maxvw','maxint','fin','und_ret','split','und_max','last_seen','hs','double','pay','hold','double_c2','pay_c2','hold_c2','prem0','mo'}
def fit_predict(tr,te,X,y,seed=0):
    m=xgb.XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.03,subsample=.7,colsample_bytree=.6,min_child_weight=50,reg_lambda=5,n_jobs=2,random_state=seed,eval_metric='logloss'); m.fit(tr[X],tr[y]); return m.predict_proba(te[X])[:,1],m
def walk(x,X):
    x['mo']=x.d.dt.to_period('M'); rng=np.random.default_rng(7); out=[]
    for mo in sorted(x.mo.unique()):
        te=x[x.mo==mo].copy(); tr=x[(x.exp<mo.start_time)&x.pay.notna()].copy()
        if tr.mo.nunique()<6: continue
        tr['tw']=tr.groupby('d').double.transform(lambda v:rng.permutation(v.values))
        te['p'],m=fit_predict(tr,te,X,'double'); te['ptw'],_=fit_predict(tr,te,X,'tw')
        te['plr']=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=.02,max_iter=400)).fit(tr[X].clip(-1e4,1e4),tr.double).predict_proba(te[X].clip(-1e4,1e4))[:,1]; out.append(te)
    return pd.concat(out),m
def arms(z):
    r=lambda c:z.groupby('d')[c].rank(ascending=False,method='first'); ch=z.groupby('d').cheap.rank(pct=True)>2/3; st=z.started==1; A={'ALL':z.p.notna(),'CHEAP':ch,'STARTED':st,'CHEAP+STARTED':ch&st,'MODEL10':r('p')<=10,'LOGIT10':r('plr')<=10,'TWIN10':r('ptw')<=10}
    for n,c in (('BOOK','p'),('TWINBOOK','ptw')):
        k=(r(c)<=50)&ch&st; A[n]=k&(z[c].where(k).groupby(z.d).rank(ascending=False,method='first')<=3)
    if 'pay' in z: A={n:k&z.pay.notna() for n,k in A.items()}   # ranked before, graded after, the entry day is known
    return A
def boot(z,a,b=None,col='pay',n=4000):
    ks=sorted(z.mo.unique()); s=lambda k:np.array([[z[col][k&(z.mo==m)].sum(),(k&(z.mo==m)).sum()] for m in ks],float); u=s(a); w=s(b) if b is not None else None; i=np.random.default_rng(0).integers(0,len(ks),(n,len(ks)))
    f=lambda q:q[...,0]/q[...,1]; v=f(u[i].sum(1))-(f(w[i].sum(1)) if w is not None else 0); est=f(u.sum(0))-(f(w.sum(0)) if w is not None else 0); mm=f(u)-(f(w) if w is not None else 0)
    return dict(est=round(float(est),3),lo=round(float(np.nanpercentile(v,2.5)),3),hi=round(float(np.nanpercentile(v,97.5)),3),mde80=round(float(2.8*np.nanstd(v)),3),months_pos=f'{int(np.nansum(mm>0))}/{int(np.isfinite(mm).sum())}')
def report(z):
    A=arms(z); rows={}
    for n,k in A.items():
        q=z[k]; w=(q.pay>=1).mean(); L=-q.pay[q.pay<1].mean(); rows[n]=dict(n=len(q),per_wk=len(q)/z.d.nunique(),dbl=w,need=L/(1+L),pay=q.pay.mean(),pay_c2=q.pay_c2.mean(),hold=q.hold.mean(),stock=q.und_ret.mean(),stk20=(q.und_max>=.2).mean(),iv=q.iv.median(),names=q.symbol.nunique())
    t=pd.DataFrame(rows).T.round(3); print(t.to_string()); b={'MODEL10-ALL':boot(z,A['MODEL10'],A['ALL']),'MODEL10-TWIN10':boot(z,A['MODEL10'],A['TWIN10']),'LOGIT10-ALL':boot(z,A['LOGIT10'],A['ALL']),'CHEAP-ALL':boot(z,A['CHEAP'],A['ALL']),'STARTED-ALL':boot(z,A['STARTED'],A['ALL']),'BOOK':boot(z,A['BOOK']),'BOOK-ALL':boot(z,A['BOOK'],A['ALL']),'BOOK-TWINBOOK':boot(z,A['BOOK'],A['TWINBOOK'])}
    print(pd.DataFrame(b).T.to_string()); wk=lambda c:np.mean([roc_auc_score(g.double,g[c]) for _,g in z[z.pay.notna()].groupby('d') if 0<g.double.mean()<1]); auc={c:round(wk(c),3) for c in('p','plr','ptw')}; print('within-week AUC',auc); return t,b,auc
if __name__=='__main__':
    x=pd.read_parquet(O/'dataset.parquet'); x=x[x.kind==KIND].sort_values(['d','symbol']).reset_index(drop=True); X=[c for c in x if c not in NOT]
    if not HOLD: x=x[x.d<'2026-01-01'].copy()
    z,m=walk(x,X); z=z[z.d>='2026-01-01'] if HOLD else z; print(KIND,'HOLDOUT' if HOLD else 'DEVELOPMENT',len(z),z.d.min().date(),z.d.max().date(),'features',len(X)); t,b,auc=report(z)
    tag=f"{KIND}_{'holdout' if HOLD else 'dev'}"; z.to_parquet(O/f'scored_{tag}.parquet'); (H/'outputs').mkdir(exist_ok=True); json.dump(dict(read_at=time.strftime('%F %T'),table=t.to_dict('index'),boot=b,auc=auc),open(H/f'outputs/{tag}.json','w'),indent=1)
    if not HOLD: print('by half-year MODEL10-ALL',{str(h):round(g.pay[arms(g)['MODEL10']].mean()-g.pay.mean(),3) for h,g in z.groupby(z.d.dt.year*10+(z.d.dt.month>6)+1)}); print('top features',pd.Series(m.feature_importances_,X).nlargest(12).round(3).to_dict())
