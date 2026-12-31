"""Walk-forward model on the biggest-gain target. arg: base | ctx | twin. One month at a time; training options must have expired first."""
import sys,importlib.util
from pathlib import Path
import numpy as np,pandas as pd,xgboost as xgb
O=Path(__file__).resolve().parents[2]/'Data/research/big_win_runners'; A=sys.argv[1]; f=pd.read_parquet(O/'trades.parquet')
f['ivr']=f.prem0/f.S; f['money']=f.K/f.S-1; f['y']=np.log(f.peak.clip(.25,20)); T0='r1 r5 r20 r60 r120 mom12_1 hi52 lo52 hi20 e20 e50 e200 rv10 rv20 rv60 atr volr volr5 max20 min20 gap20 clv ldv volratio spy5 spy20 spy60 spyrv spy200 breadth50 iwm20'.split()+['delta','ivr','money','sig','q60']
CT=['react','surp','surpct','beats4','e_age','w_demand','w_ai','w_supply','w_record','w_raise_','w_backlog','w_price','phr','revg','revacc','guide','g_guide','g_r60','g_r20','g_up','g_corr','g_surp','g_phr','g_revg','qg']
X=T0+([] if A=='base' else CT); f[X]=f[X].astype(float); per=f.d.dt.to_period('M'); rng=np.random.default_rng(3); out=[]
if A=='twin': f['y']=f.groupby(['d','delta']).y.transform(lambda v:rng.permutation(v.values))
for mo in sorted(per.unique()):
    te=f[per==mo]; tr=f[f.exp<mo.start_time]
    if tr.d.dt.to_period('M').nunique()<6: continue
    m=xgb.XGBRegressor(n_estimators=250,max_depth=4,learning_rate=.04,subsample=.6,colsample_bytree=.5,min_child_weight=100,reg_lambda=5,n_jobs=2,tree_method='hist',random_state=0); m.fit(tr[X],tr.y); out.append(pd.DataFrame(dict(i=te.index,p=m.predict(te[X]))))
p=pd.concat(out); p.to_parquet(O/f'pred_{A}.parquet'); print(A,len(p),pd.Series(m.feature_importances_,X).nlargest(14).round(3).to_dict())
