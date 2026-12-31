"""Free Databento price quote (metadata only, buys nothing): 5 minutes of bid/ask for one week's ATM+OTM contracts."""
import sys,importlib.util
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R)); s=importlib.util.spec_from_file_location('f',R/'research/options_levels_2026-12-08/01_fetch_ladder.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
import databento as db
c=db.Historical(m.load_key()); x=pd.read_parquet(R/'Data/research/big_win_book/dataset.parquet'); x=x[x.d==x.d.min()]
sy=[f"{r.symbol.replace('.',''):<6}{r.exp:%y%m%d}C{int(round(r.K*1000)):08d}" for r in x.itertuples()]; day=x.ent.iloc[0].strftime('%Y-%m-%d')
for w,a,b in (('5 min near noon','17:00','17:05'),('5 min before close','20:50','20:55')):
    k=c.metadata.get_cost(dataset='OPRA.PILLAR',schema='cbbo-1m',symbols=sy,stype_in='raw_symbol',start=f'{day}T{a}',end=f'{day}T{b}'); print(w,len(sy),'contracts $',round(k,5),'-> 133 weeks $',round(k*133,3))
