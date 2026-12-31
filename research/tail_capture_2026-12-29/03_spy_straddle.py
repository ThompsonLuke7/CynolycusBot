"""T1 of PREREG_cheap_moves.md."""
import sys,warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; RAW=R/'Data/research/databento/OPRA.PILLAR/cbbo-1m/SPY_ladder'; C=R/'Data/research/tail_capture_20261229/spy_straddle_quotes.parquet'
CL=[600,660,720,780,840]
P=pd.read_parquet(R/'Data/research/day_type/panel_clock.parquet'); P=P[(P.symbol=='SPY')&P.clock_min.isin(CL)]
def one(day):
    import databento as db
    try: q=db.DBNStore.from_file(RAW/f'{day}.dbn.zst').to_df()
    except Exception as e: return [dict(session=day,err=str(e)[:80])]
    tag=pd.Timestamp(day).strftime('%y%m%d'); s=q.symbol.astype(str).str.replace(' ','',regex=False)
    q=q[s.str.startswith('SPY'+tag)]; s=s[s.str.startswith('SPY'+tag)]
    t='ts_recv' if 'ts_recv' in q.columns else None
    ts=pd.DatetimeIndex(q[t] if t else q.index).tz_convert('America/New_York')
    q=pd.DataFrame(dict(mn=ts.hour*60+ts.minute+ts.second/60,cp=s.str[9].values,K=s.str[10:].astype(int).values/1000,b=q.bid_px_00.values,a=q.ask_px_00.values))
    out=[]
    for c in CL:
        w=q[(q.mn>c-5)&(q.mn<=c+.05)&(q.b>0)&(q.a>q.b)].sort_values('mn').groupby(['K','cp']).last()
        if w.empty: continue
        u=w[['b','a']].unstack().dropna()
        if u.empty: continue
        mid=(u.b+u.a)/2; k=(mid.C-mid.P).abs().idxmin()
        out.append(dict(session=day,clock_min=c,K=k,ca=u.a.C[k],pa=u.a.P[k],cb=u.b.C[k],pb=u.b.P[k],spot=k+mid.C[k]-mid.P[k]))
    return out
def build():
    days=sorted(x.name[:10] for x in RAW.glob('*.zst')); have=set(P.session.astype(str).str[:10]); days=[d for d in days if d in have and not '2026-10'<=d[:7]<='2026-11']
    with Pool(4) as p: r=[z for x in p.imap_unordered(one,days,chunksize=8) for z in x]
    d=pd.DataFrame(r); 
    if 'err' in d: print('errors',d.err.notna().sum()); d=d[d.err.isna()]
    d.to_parquet(C); return d
if __name__=='__main__':
    d=pd.read_parquet(C) if C.exists() else build()
    d['session']=pd.to_datetime(d.session); d=d.merge(P[['session','clock_min','close','day_close','day_open','half_day','rest_signed','forecast_rest_range_pct','fomc']],on=['session','clock_min'])
    tr=P[P.session<'2023-01-01']; k=(100*tr.rest_signed.abs()/tr.close).groupby(tr.clock_min).mean()/tr.groupby('clock_min').forecast_rest_range_pct.mean(); print('k',k.round(3).to_dict())
    d['spot_chk']=(d.spot/d.close-1).abs(); print('parity spot vs bar close, median/p99 gap',d.spot_chk.median(),d.spot_chk.quantile(.99),'rows',len(d))
    # real quotes are raw prices; move taken as pct of the bar series to survive dividend adjustment
    d['ST']=d.spot*(d.day_close/d.close); d['cost']=d.ca+d.pa+.02
    d['pay']=(d.ST-d.K).abs(); d['r']=d.pay/d.cost-1; d['exp_move']=k.reindex(d.clock_min).values*d.forecast_rest_range_pct/100*d.spot; d['cheap']=d.exp_move/(d.ca+d.pa)
    up=d.close>=d.day_open; d['r1']=np.where(up,np.maximum(d.ST-d.K,0)/(d.ca+.01),np.maximum(d.K-d.ST,0)/(d.pa+.01))-1
    rng=np.random.default_rng(0)
    def ci(x): x=np.asarray(x); return np.percentile(rng.choice(x,(4000,len(x))).mean(1),[2.5,97.5]).round(3)
    for c,x in d.sort_values('session').groupby('clock_min'):
        x=x.copy(); q=x.cheap.shift(1).rolling(250,min_periods=60).quantile(2/3); x=x[q.notna()]; h=x.cheap>q[q.notna()]; A,B=x[h],x[~h]
        dm=rng.choice(A.r,(4000,len(A))).mean(1)-rng.choice(B.r,(4000,len(B))).mean(1)
        se=np.sqrt(A.r.var()/len(A)+B.r.var()/len(B))
        print(f"\n{c//60}:00 n={len(x)} all {x.r.mean():+.3f} {ci(x.r)} | cheap n={len(A)} {A.r.mean():+.3f} {ci(A.r)} | other {B.r.mean():+.3f} | diff {A.r.mean()-B.r.mean():+.3f} {np.percentile(dm,[2.5,97.5]).round(3)} MDE80 {2.8*se:.3f} (level {2.8*A.r.std()/len(A)**.5:.3f})")
        print('  2x share cheap/other',round((A.r>=1).mean(),3),round((B.r>=1).mean(),3),'| one-sided with move: cheap',A.r1.mean().round(3),ci(A.r1),'other',B.r1.mean().round(3),'2x',round((A.r1>=1).mean(),3),round((B.r1>=1).mean(),3))
        print('  corr(cheap,r)',round(x.cheap.corr(x.r,'spearman'),3),'corr(implied,|move|)',round((x.ca+x.pa).div(x.spot).corr((x.day_close/x.close-1).abs(),'spearman'),3),'corr(forecast,|move|)',round(x.forecast_rest_range_pct.corr((x.day_close/x.close-1).abs(),'spearman'),3),'by year cheap',A.groupby(A.session.dt.year).r.mean().round(2).to_dict())
