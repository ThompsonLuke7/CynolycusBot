"""Which part of the story matters; does it survive without the SNDK-prompted guidance piece; model ranks; MU/SNDK campaigns."""
import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parents[2]/'Data/research/big_win_runners'; f=pd.read_parquet(O/'trades.parquet'); rng=np.random.default_rng(1)
f['volb']=f.groupby(['d','delta']).sig.transform(lambda s:pd.qcut(s,5,labels=False,duplicates='drop'))
def ci(v,mo,n=3000): g=pd.DataFrame(dict(v=v.values,m=mo.values)).groupby('m').v.agg(['sum','size']).values; i=rng.integers(0,len(g),(n,len(g))); return np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5]).round(2)
def line(a,m,k): y,o=a[m],a[~m]; q=y[k]-pd.MultiIndex.from_arrays([y.d,y.volb]).map(o.groupby(['d','volb'])[k].mean().to_dict()).values.astype(float); q=q.dropna(); return dict(n=len(y),bets=y.groupby(['symbol','exp']).ngroups,avg=round(y[k].mean()-1,2),vs_same_week_same_vol=round(q.mean(),2),ci=ci(q,y.loc[q.index].mo),p5x=round((y.peak>=5).mean(),3))
S={'beat':f.surp>0,'beat 4 of 4':f.beats4==4,'rev +20%':f.revg>=.2,'rev +50%':f.revg>=.5,'rev +20% & accel':(f.revg>=.2)&(f.revacc>0),'phrases>=2':f.phr>=2,'guide>=8%':f.guide>=.08,'report-day jump >=5%':f.react>=.05,'story w/o guide':(f.surp>0)&((f.revg>=.2)|(f.phr>=2)),'story=beat&rev20':(f.surp>0)&(f.revg>=.2),'beat, no story':(f.surp>0)&~f.story,'missed':f.surp<0,'peers rev +20%':f.g_revg>=.2,'three w/o guide':f.leader&f.hot&(f.surp>0)&((f.revg>=.2)|(f.phr>=2)),'leader&hot, NO story':f.leader&f.hot&~f.story,'story excl MU,SNDK,WDC,STX':f.story&~f.symbol.isin(['MU','SNDK','WDC','STX'])}
r=[dict(part=n,delta=dl,**line(f[f.delta==dl],m[f.delta==dl],'hold')) for n,m in S.items() for dl in(.35,.2)]; print(pd.DataFrame(r).to_string())
print('\nMODEL top 10 a week')
for A in('base','ctx','twin'):
    p=pd.read_parquet(O/f'pred_{A}.parquet').set_index('i').p; g=f.loc[p.index].assign(p=p)
    ic=g.groupby(['d','delta']).apply(lambda z:z.p.corr(z.peak,method='spearman')).mean()
    for dl in(.35,.2):
        a=g[g.delta==dl]; m=a.groupby('d').p.rank(ascending=False,method='first')<=10; w=a[m]; b=a[m&a.story]
        print(A,dl,'rank corr',round(ic,3),{k:line(a,m,k) for k in('hold','trail')}, 'by yr',(w.groupby(w.d.dt.year).hold.mean()-1).round(2).to_dict(),'| & story n',len(b),round(b.hold.mean()-1,2))
print('\nCAMPAIGNS: multiple of the first cost')
c=f[f.symbol.isin(['MU','SNDK','WDC','LITE','PLTR','NVDA'])&f.three&f.delta.isin([.35,.2])].sort_values('d')
print(c.groupby(['symbol','delta']).agg(signals=('d','size'),first=('d','first'),hold=('hold','mean'),trail=('trail','mean'),houseH=('houseH','mean'),roll_reinvest=('roll','mean'),roll_same_n=('rollC','mean'),best=('rollC','max'),median=('rollC','median'),legs=('legs','median')).round(2).to_string())
q=f[f.symbol.isin(['SNDK','MU'])&(f.delta==.35)&(f.d>='2025-08-20')].sort_values(['symbol','d']); print(q[['d','symbol','S','K','ep','three','start','peak','x2','hold','trail','roll','rollC','legs','roll_days']].round(2).to_string())
