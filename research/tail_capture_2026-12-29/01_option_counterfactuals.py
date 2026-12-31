import json,glob,re,os,pickle,time
import pandas as pd,numpy as np,requests
S='Data/research/tail_capture_20261229/'
env={}
for l in open('.env'):
    if '=' in l and not l.startswith('#'):
        k,v=l.strip().split('=',1); env[k]=v.strip().strip('"\'')
H={'APCA-API-KEY-ID':env['APCA_API_KEY_ID'],'APCA-API-SECRET-KEY':env['APCA_API_SECRET_KEY']}
R=[]
for f in glob.glob('Data/inference/*/closed_trades.jsonl'):
    for l in open(f):
        if l.strip():
            r=json.loads(l); r['m']=f.split('/')[2]; R.append(r)
d=pd.DataFrame(R); d=d[d.realized_pnl.notna()&(d.simulated!=True)&d.order_symbol.astype(str).str.match(r'^[A-Z]+\d{6}[CP]\d{8}$')].copy()
d=d[d.side!='buy'] 
d['ent']=pd.to_datetime(d.entry_filled_at.fillna(d.entry_submitted_at).fillna(d.entry_bar),utc=True,errors='coerce',format='mixed')
d['xt']=pd.to_datetime(d.ts,utc=True,format='mixed')
d['cost']=d.entry_avg_price*d.qty*100
g=d.groupby(['m','order_symbol','entry_avg_price']).agg(ticker=('ticker','first'),ent=('ent','min'),xt=('xt','max'),pnl=('realized_pnl','sum'),cost=('cost','sum'),why=('exit_reason',lambda x:' / '.join(map(str,x)))).reset_index()
print('positions',len(g),'no entry time',g.ent.isna().groupby(g.m).sum().to_dict())
g['ent']=g.ent.fillna(g.xt)
x=g.order_symbol.str.extract(r'^([A-Z]+)(\d{6})([CP])(\d{8})$'); g['und']=x[0]; g['exp']=pd.to_datetime(x[1],format='%y%m%d'); g['cp']=x[2]; g['K']=x[3].astype(int)/1000
g['r']=g.pnl/g.cost; g['e0']=g.entry_avg_price
g['dte']=(g.exp-g.ent.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()).dt.days
g=g[g.exp<pd.Timestamp('2026-12-29')].reset_index(drop=True); print('expired',len(g))
def pages(url,p):
    out={}
    while True:
        r=requests.get(url,headers=H,params=p,timeout=60)
        if r.status_code==429: time.sleep(5);continue
        if r.status_code!=200: print(r.status_code,r.text[:200]); return out
        j=r.json()
        for s,b in (j.get('bars') or {}).items(): out.setdefault(s,[]).extend(b)
        if not j.get('next_page_token'): return out
        p=dict(p,page_token=j['next_page_token']); time.sleep(.3)
c=S+'bars.pkl'
if os.path.exists(c): B,U=pickle.load(open(c,'rb'))
else:
    B={};U={}
    for (e,),q in g.groupby(['exp']):
        for i in range(0,q.order_symbol.nunique(),50):
            sy=list(q.order_symbol.unique()[i:i+50]); short=q[q.order_symbol.isin(sy)]
            for tf,sub in [('5Min',short[short.dte<=2]),('1Hour',short[short.dte>2])]:
                if len(sub):
                    o=pages('https://data.alpaca.markets/v1beta1/options/bars',dict(symbols=','.join(sub.order_symbol.unique()),timeframe=tf,start=sub.ent.min().strftime('%Y-%m-%dT00:00:00Z'),end=(e+pd.Timedelta(days=1)).strftime('%Y-%m-%dT00:00:00Z'),limit=10000))
                    for s,b in o.items(): B[(s,tf)]=b
    un=sorted(g.und.unique())
    for i in range(0,len(un),100):
        U.update(pages('https://data.alpaca.markets/v2/stocks/bars',dict(symbols=','.join(un[i:i+100]),timeframe='1Day',start='2026-07-01',end='2026-12-28T23:00:00Z',adjustment='raw',feed='sip',limit=10000)))
    pickle.dump((B,U),open(c,'wb'))
uc={s:{b['t'][:10]:b['c'] for b in v} for s,v in U.items()}
rows=[]
for i,t in g.iterrows():
    tf='5Min' if t.dte<=2 else '1Hour'
    b=B.get((t.order_symbol,tf)) or B.get((t.order_symbol,'1Hour')) or B.get((t.order_symbol,'5Min'))
    u=uc.get(t.und,{}).get(t.exp.strftime('%Y-%m-%d'))
    if not b or u is None: rows.append({});continue
    b=pd.DataFrame(b); b['t']=pd.to_datetime(b.t,utc=True); b=b[b.t>=t.ent]   # first full bar after entry
    iv=max(0,(u-t.K) if t.cp=='C' else (t.K-u))
    hi=b.h.max() if len(b) else np.nan
    hold=b[b.t<=t.xt]; hih=hold.h.max() if len(hold) else np.nan
    m=max((hi if hi==hi else 0),iv)/t.e0
    rh=iv/t.e0*.97-1
    o=dict(maxx=m,maxheld=(hih/t.e0 if hih==hih else np.nan),hold=rh)
    for T in (1.5,2,3,5): 
        o[f'tp{T}']=T-1 if m>=T else rh
        o[f'half{T}']=.5*(T-1)+.5*rh if m>=T else rh
    rows.append(o)
g=pd.concat([g,pd.DataFrame(rows)],axis=1); g.to_pickle(S+'cf.pkl')
g=g[g.hold.notna()]
g['grp']=np.where(g.m.isin(['intraday_structure','spy_daytrader']),g.m,np.where(g.m=='multi_ticker_swing','swing30m',np.where(g.m=='dealer_ranker','dealer','HTF+Mom+Meta')))
pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
def s(x): 
    o=dict(n=len(x),dte=x.dte.median(),actual=x.r.mean())
    for k in ['hold','tp1.5','tp2','tp3','tp5','half2','half3']: o[k]=x[k].mean()
    for T in (1.5,2,3,5,10): o[f'P{T}x']=(x.maxx>=T).mean()
    o['P2xheld']=(x.maxheld>=2).mean(); o['act100']=(x.r>=1).mean()
    return pd.Series(o)
print(g.groupby('grp').apply(s).T.round(3)); print(s(g).round(3).to_string())
def boot(x,k):
    dd=(x[k]-x.r); day=x.ent.dt.date; a=dd.groupby(day).agg(['sum','count']).values; rg=np.random.default_rng(0)
    z=[(lambda q:q[:,0].sum()/q[:,1].sum())(a[rg.integers(0,len(a),len(a))]) for _ in range(4000)]; return dd.mean(),np.percentile(z,[2.5,97.5])
def bootm(x,k):
    day=x.ent.dt.date; a=x[k].groupby(day).agg(['sum','count']).values; rg=np.random.default_rng(0)
    z=[(lambda q:q[:,0].sum()/q[:,1].sum())(a[rg.integers(0,len(a),len(a))]) for _ in range(4000)]; return np.percentile(z,[2.5,97.5])
for n,x in g.groupby('grp'):
    for k in ['hold','tp2','half2','tp3']: print(n,k,'minus actual',[np.round(v,3) for v in boot(x,k)],'level CI',bootm(x,k).round(3))
print(g.groupby([g.grp,g.ent.dt.to_period('M')]).agg(n=('r','size'),act=('r','mean'),hold=('hold','mean'),tp2=('tp2','mean'),p2=('maxx',lambda v:(v>=2).mean())).round(2))
print(g.sort_values('hold',ascending=False)[['m','order_symbol','e0','cost','r','hold','maxx','ent','xt','why']].head(25).to_string())
