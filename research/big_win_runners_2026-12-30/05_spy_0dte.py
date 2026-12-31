"""SPY same-day options on real quotes: buy at ask, best later bid. Every session we own except sealed Oct-Nov 2026."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; RAW=R/'Data/research/databento/OPRA.PILLAR/cbbo-1m/SPY_ladder'; O=R/'Data/research/big_win_runners/spy0dte.parquet'; CL=[585,600,630,690,750,810,870]; PX=[.05,.1,.2,.4,.8,1.6]
def one(day):
    import databento as db
    try: q=db.DBNStore.from_file(RAW/f'{day}.dbn.zst').to_df()
    except Exception as e: return [dict(day=day,err=str(e)[:90])]
    s=q.symbol.astype(str).str.replace(' ','',regex=False); m=s.str.startswith('SPY'+pd.Timestamp(day).strftime('%y%m%d')); q,s=q[m.values],s[m]
    if q.empty: return [dict(day=day,err='no same-day expiry')]
    ts=pd.DatetimeIndex(q.index).tz_convert('America/New_York'); q=pd.DataFrame(dict(mn=ts.hour*60+ts.minute,s=s.values,b=q.bid_px_00.values,a=q.ask_px_00.values,sz=q.bid_sz_00.values))
    B=q.pivot_table(index='mn',columns='s',values='b',aggfunc='last',dropna=False); A=q.pivot_table(index='mn',columns='s',values='a',aggfunc='last',dropna=False); B=B.where((A>B)|(B>0)); out=[]
    K=pd.Series({c:int(c[10:])/1000 for c in B}); cp=pd.Series({c:c[9] for c in B})
    for c in CL:
        if c not in B.index: continue
        b,a=B.loc[c],A.loc[c]; fut=B.loc[c+1:]; 
        if len(fut)<20: continue
        ok=(b>0)&(a>b)
        for side in 'CP':
            z=a[ok&(cp==side)]
            for px in PX:
                if z.empty: continue
                k=(np.log(z/px)).abs().idxmin()
                if abs(np.log(z[k]/px))>.35: continue
                f=fut[k].fillna(0); r=f/z[k]; h2=(r>=2).values; e20=r.iloc[-1]
                j=np.argmax(h2) if h2.any() else None; run=np.nan
                if j is not None:   # house: half off at 2x, rest exits after giving back half of its best price
                    t=r.iloc[j:]; pk=t.cummax(); st=(t<=pk*.5).values; run=t.iloc[np.argmax(st)] if st.any() else e20
                out.append(dict(day=day,clock=c,side=side,px=px,ask=z[k],bid=b[k],K=K[k],peak=r.max(),x2=2. if h2.any() else e20,hold=e20,house=1+.5*run if h2.any() else e20,left=len(fut)))
    return out
if __name__=='__main__':
    i,n=int(sys.argv[1]),int(sys.argv[2]); days=[d for d in sorted(x.name[:10] for x in RAW.glob('*.zst')) if not '2026-10'<=d[:7]<='2026-11'][i::n]
    with Pool(3) as p: r=[z for x in p.imap_unordered(one,days,chunksize=4) for z in x]
    pd.DataFrame(r).to_parquet(O.with_name(f'spy0dte_{i}.parquet')); print(len(days),len(r))
