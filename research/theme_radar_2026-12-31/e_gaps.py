"""Part E: what is left after a stock gaps up 8%+, and when big winners made their gains."""
import json, warnings
import numpy as np, pandas as pd
import common as C
warnings.filterwarnings("ignore")
P = C.prices(); c = P["close"]; days = c.index[c.SPY.notna()]; o, c = P["open"].reindex(days), c.reindex(days); pc = c.shift(1)
gap, day = o / pc - 1, c / o - 1; U = C.universe(); X = []
e = pd.read_parquet(C.R / "signals/news/data/processed/yahoo_earnings_events.parquet"); e = e[e.reported_eps.notna()]; rep = set(zip(e.ticker.str.replace("-", "."), pd.to_datetime(e.available_date)))
cum = (1 + c.pct_change(fill_method=None).fillna(0)).cumprod(); mo = days.to_period("M")
for m, g in U.groupby("mo"):
    i = np.where(mo == m)[0]
    if len(i) == 0: continue
    s = [x for x in g.symbol if x in c]; z = gap.iloc[i][s].stack(); z = z[(z >= .08) & (z < 1.5)]
    for (d, k), v in z.items():
        j = days.get_loc(d); r = dict(d=d, s=k, gap=v, rep=(k, d) in rep, day=day.at[d, k] - day.at[d, "SPY"])
        for h in (5, 20, 60): r[f"h{h}"] = (cum[k].iloc[j + h] / cum[k].iloc[j]) * c.at[d, k] / o.at[d, k] - (cum.SPY.iloc[j + h] / cum.SPY.iloc[j]) * c.at[d, "SPY"] / o.at[d, "SPY"] if j + h < len(days) else np.nan
        X.append(r)
X = pd.DataFrame(X); X.to_parquet(C.O / "gaps.parquet"); X["mo"] = X.d.dt.strftime("%Y-%m"); out = {}
for nm, y in (("report day", X[X.rep]), ("other news or no news", X[~X.rep]), ("report, 2024+", X[X.rep & (X.d >= "2024")]), ("other, 2024+", X[~X.rep & (X.d >= "2024")])):
    out[nm] = dict(n=len(y), **{k: [round(y[k].mean(), 4), C.ci(y[k], y.mo), round((y[k] > 0).mean(), 3)] for k in ("day", "h5", "h20", "h60")})
W = {}
for yr in range(2017, 2027):
    q = days[days.year == yr]; s = [x for x in U[U.mo.dt.year == yr].symbol.unique() if x in c]; lo, ld = np.log(o[s].loc[q] / pc[s].loc[q]), np.log(c[s].loc[q] / o[s].loc[q]); t = (lo + ld).sum(); w = t[(t > np.log(2)) & ((lo + ld).count() > 150)].index
    big = lo[w].where((lo[w] >= np.log(1.08))).sum(); W[yr] = dict(doubled=len(w), overnight_share=round((lo[w].sum() / t[w]).median(), 2), share_from_8pct_gaps=round((big / t[w]).median(), 2))
out["doubled names"] = W; json.dump(out, open(C.O / "e.json", "w"), indent=1); [print(k, v) for k, v in out.items()]
