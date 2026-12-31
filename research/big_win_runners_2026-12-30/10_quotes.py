"""Real bid/ask from Databento OPRA (cbbo-1m) for the setup calls: entry day and trail-exit day, 5 minutes near noon ET.
Free quote by default; --buy LIMIT downloads only if the total quote is under LIMIT dollars."""
import sys,importlib.util
from pathlib import Path
import pandas as pd
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R)); O=R/'Data/research/big_win_runners'; Q=O/'quotes'; Q.mkdir(exist_ok=True); sp=importlib.util.spec_from_file_location('f',R/'research/options_levels_2026-12-08/01_fetch_ladder.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
import databento as db
c=db.Historical(m.load_key()); f=pd.read_parquet(O/'trades.parquet'); f=f[f.leader&f.hot&(f.surp>0)&(f.revg>=.2)&~f.split&f.delta.isin([.5,.35,.2])]; b=pd.read_parquet(R/'Data/research/big_win_book/stock_raw.parquet',columns=['sym','d']); ses=pd.DatetimeIndex(pd.to_datetime(b[b.sym=='SPY'].d).sort_values()); f['xd']=ses[ses.get_indexer(f.ent)+f.t_exit]
osi=lambda r:f"{r.symbol.replace('.',''):<6}{r.exp:%y%m%d}C{int(round(r.K*1000)):08d}"; f['osi']=[osi(r) for r in f.itertuples()]
L=pd.concat([f[['ent','osi']].rename(columns=dict(ent='day')),f.loc[f.xd<f.exp,['xd','osi']].rename(columns=dict(xd='day'))]).drop_duplicates(); J=[(d,sorted(g.osi)) for d,g in L.groupby('day')]
def kw(d,s): a=pd.Timestamp(f'{d.date()} 12:00',tz='America/New_York').tz_convert('UTC'); return dict(dataset='OPRA.PILLAR',schema='cbbo-1m',symbols=s,stype_in='raw_symbol',start=a.isoformat(),end=(a+pd.Timedelta(minutes=5)).isoformat())
def cost(j): return sum(m.with_retry(c.metadata.get_cost,**kw(j[0],j[1][i:i+1900])) for i in range(0,len(j[1]),1900))
def buy(j):
    p=Q/f'{j[0].date()}.parquet'
    if p.exists(): return 0
    x=[m.with_retry(c.timeseries.get_range,**kw(j[0],j[1][i:i+1900])).to_df() for i in range(0,len(j[1]),1900)]; x=pd.concat(x); x=x[(x.bid_px_00>0)&(x.ask_px_00>x.bid_px_00)].groupby('symbol')[['bid_px_00','ask_px_00']].median().reset_index(); x.to_parquet(p); return len(x)
import warnings; warnings.filterwarnings('ignore')
with ThreadPoolExecutor(6) as ex: k=list(ex.map(cost,J))
print('days',len(J),'contract-days',len(L),'quote $',round(sum(k),3),flush=True)
if '--buy' in sys.argv:
    lim=float(sys.argv[-1]); assert sum(k)<=lim,'over limit'
    with ThreadPoolExecutor(12) as ex: n=sum(ex.map(buy,J))
    print('bought rows',n)
