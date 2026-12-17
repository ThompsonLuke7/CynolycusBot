"""Independent check of ATR exit reasons against daily trade ranges, never hypothetical option marks."""
from contextlib import redirect_stdout
from io import StringIO
import re
import pandas as pd
from exits import exits, prices

if __name__=="__main__":
    with redirect_stdout(StringIO()):
        a=exits()
    x=a[a.exit_reason.eq("underlying_stop_-1.5atr")].copy()
    x["symbol"]=x.sym.str.replace(r"\d{6}[CP]\d{8}$","",regex=True)
    x["date"]=x["first"].dt.strftime("%F")
    x["stop"]=x.u_entry-1.5*x.u_atr
    raw=pd.read_parquet("Data/research/bars_1m_ext_sip_adj/daily_raw",columns=["symbol","timestamp","low","close"],
        filters=[("symbol","in",x.symbol.unique().tolist()),("timestamp",">=",pd.Timestamp("2026-09-14",tz="UTC")),
                 ("timestamp","<",pd.Timestamp("2026-12-01",tz="UTC"))])
    raw["date"]=raw.timestamp.dt.strftime("%F")
    assert not raw.duplicated(["date","symbol"]).any()
    x=x.merge(raw,on=["date","symbol"],how="left",validate="m:1")
    x["above"]=x.low>x.stop
    x["fast"]=x.hours.lt(1)
    rows=[]
    for v in x.itertuples():
        p=prices(v.symbol)
        future=p[p.index>v.date].head(5)
        if len(future)==5 and v.date in p.index:
            rows.append((v.fast,v.above,p.at[v.date,"close"],future.close.iloc[-1],v.u_entry))
    print("ATR stops",len(x),"matched day lows",(x.low.notna()&x.stop.notna()).sum(),
          "low above computed stop",x.above.sum())
    print(x[x.fast|x.above][["symbol","date","hours","u_entry","stop","low","above"]].round(3).to_string(index=False))
    z=pd.DataFrame(rows,columns=["fast","above","exit_close","after","basis"])
    z["r"]=z.after/z.exit_close-1
    z["recovered"]=z.after>=z.basis
    print(z.groupby("fast").agg(n=("r","size"),recovered=("recovered","sum"),median=("r","median")))
