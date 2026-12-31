"""Post-hoc reads after the holdout was opened. Exploratory: these cannot certify anything."""
import importlib.util
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent; O=H.parents[1]/'Data/research/big_win_book'; s=importlib.util.spec_from_file_location('m',H/'03_model.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
cs=pd.read_csv(H.parent/'swing_lifecycle_2026-12-18/cases.csv',parse_dates=['chart_start','chart_end'])
for k in ('ATM','OTM'):
    D,V=(pd.read_parquet(O/f'scored_{k}_{t}.parquet') for t in('dev','holdout'))
    for n,z in (('dev',D),('holdout',V)):
        A=m.arms(z); z['half']=np.where(z.pay>=1,.5+.5*z.hold,z.hold); q=z[A['MODEL10']]
        print(f'\n{k} {n}: hold', m.boot(z,A['MODEL10'],None,'hold'),'\n   hold vs ALL',m.boot(z,A['MODEL10'],A['ALL'],'hold'),'\n   hold vs TWIN',m.boot(z,A['MODEL10'],A['TWIN10'],'hold'),'\n   half at 2x',m.boot(z,A['MODEL10'],None,'half'),'| hold without best 5 trades',round(q.hold.sort_values().iloc[:-5].mean(),3),'median',round(q.hold.median(),2))
        print('   2x-sale payoff level',m.boot(z,A['MODEL10']),'one per name-expiry',round(q.sort_values('d').drop_duplicates(['symbol','exp']).pay.mean(),3)); b=(z.r60*0+z.und_ret); print('   by month',q.groupby('mo').pay.mean().round(2).to_dict() if n=='holdout' else '')
        # control: same-week names matched on implied vol and strike distance
        z['bk']=z.groupby('d').iv.transform(lambda v:pd.qcut(v.rank(method='first'),5,labels=False)); base=z[~A['MODEL10']].groupby(['d','bk']).pay.mean().rename('c'); w=z[A['MODEL10']].join(base,on=['d','bk']); w['x']=w.pay-w.c; print('   minus same-week similar-IV names',m.boot(w.assign(pay=w.x),w.x.notna()))
    z=V; z['rank']=z.groupby('d').p.rank(ascending=False); A=m.arms(z); z['book']=A['BOOK']
    for c in cs.itertuples():
        w=z[(z.symbol==c.ticker)&(z.d>=c.chart_start-pd.Timedelta(days=4))&(z.d<=c.chart_end)]
        if len(w): print(c.case_id,k,w[['d','rank','cheap','started','book','pay','hold']].round(2).values.tolist())
