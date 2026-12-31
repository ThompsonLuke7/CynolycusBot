"""Re-price the final rule with real quotes: buy at the noon ask on entry day, sell at the noon bid on the trend-exit day."""
import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parents[2]/'Data/research/big_win_runners'; f=pd.read_parquet(O/'trades.parquet'); st=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(O.parent/'big_win_book/stock_raw.parquet',columns=['sym','d']).query("sym=='SPY'").d).sort_values())
f=f[f.leader&f.hot&(f.surp>0)&(f.revg>=.2)&~f.split&f.delta.isin([.5,.35,.2])].copy(); f['xd']=st[st.get_indexer(f.ent)+f.t_exit]; f['osi']=[f"{r.symbol.replace('.',''):<6}{r.exp:%y%m%d}C{int(round(r.K*1000)):08d}" for r in f.itertuples()]
q=pd.concat([pd.read_parquet(p).assign(day=pd.Timestamp(p.stem)) for p in (O/'quotes').glob('*.parquet')]).set_index(['day','symbol']); g=lambda d:q.reindex(pd.MultiIndex.from_arrays([f[d],f.osi]))
f['eb'],f['ea']=g('ent').values.T; f['xb'],f['xa']=g('xd').values.T; held=f.xd>=f.exp; f['trail_q']=np.where(held,f.trail*f.cost/f.ea,f.xb/f.ea); f['hold_q']=f.hold*f.cost/f.ea; f['hs']=(f.ea-f.eb)/(f.ea+f.eb)
print('entry quotes found',f.ea.notna().mean().round(3),'exit quotes found',f.xb[~held].notna().mean().round(3)); rng=np.random.default_rng(1)
def ci(y,k): m=y.groupby('mo')[k].agg(['sum','size']).values; i=rng.integers(0,len(m),(4000,len(m))); return np.percentile(m[i,0].sum(1)/m[i,1].sum(1)-1,[2.5,97.5]).round(2)
for dl in(.5,.35,.2):
    y=f[(f.delta==dl)&f.ea.notna()&(held|f.xb.notna())]; print(dl,'n',len(y),'| hold est/real',round(y.hold.mean()-1,2),round(y.hold_q.mean()-1,2),ci(y,'hold_q'),'| trend exit est/real',round(y.trail.mean()-1,2),round(y.trail_q.mean()-1,2),ci(y,'trail_q'),'| real half-spread median',round(y.hs.median(),3),'assumed',round((y.cost/y.ep-1).median(),3))
f.to_parquet(O/'final_rule_quotes.parquet')
