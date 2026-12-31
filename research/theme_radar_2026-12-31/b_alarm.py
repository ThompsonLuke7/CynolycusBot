"""Part B: theme price alarms on the curated list and on lookalike groups rebuilt from past prices."""
import json, sys, warnings
import numpy as np, pandas as pd
import common as C
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
warnings.filterwarnings("ignore")
P = C.prices(); c, v = P["close"], P["volume"]
days = c.index[c.SPY.notna()]; c, v = c.reindex(days), v.reindex(days)
r = c.pct_change(fill_method=None).clip(-.8, 3); spy = r.SPY
liq = ((c * v).rolling(60, min_periods=40).median().shift(1) >= 1e7)
U = {m: list(g.symbol) for m, g in C.universe().groupby("mo")}
H = (20, 60, 120)
cum = (1 + r.fillna(0)).cumprod(); alive = c.ffill(limit=5).notna()


def fwd(sy, i, h):
    """Equal money in each member at the close after day i, held h sessions, minus SPY. Delisted: last price kept as cash."""
    if i + 1 + h >= len(days): return np.nan
    a, b = cum.iloc[i + 1][sy], cum.iloc[i + 1 + h][sy]
    return (b / a).mean() - cum.SPY.iloc[i + 1 + h] / cum.SPY.iloc[i + 1]


def clusters(d):
    s = [x for x in U.get(d.to_period("M"), []) if x in r]
    w = r.loc[:d].iloc[:-1].tail(250); s = [x for x in s if w[x].notna().sum() >= 225 and liq.at[d, x]]
    x = np.log1p(w[s].fillna(0)); m = np.log1p(w.SPY.fillna(0)); x = x - x.mean(); m = m - m.mean()
    e = x.values - np.outer(m, x.values.T @ m / (m @ m)); k = np.corrcoef(e.T); np.fill_diagonal(k, 1)
    z = fcluster(linkage(squareform(1 - k, checks=False), "average"), 80, "maxclust")
    # average linkage leaves one catch-all; Ward on the same distances splits evenly
    z = fcluster(linkage(squareform(np.sqrt(np.clip(2 * (1 - k), 0, None)), checks=False), "ward"), 80, "maxclust")
    return [[s[j] for j in np.where(z == q)[0]] for q in np.unique(z) if (z == q).sum() >= 5]


def scan(kind):
    out, base, recent = [], [], []
    v4 = pd.read_csv(C.R / "themes/theme_expansion_legacy/data/theme_map_v4.csv")
    v4 = v4[(v4.asset_type == "stock")].melt("ticker", ["theme_1", "theme_2", "theme_3"], value_name="th").dropna()
    fixed = {t: [s for s in g.ticker.unique() if s in r] for t, g in v4.groupby("th")}
    for q, dd in pd.Series(days, index=days).groupby(days.to_period("Q")):
        if q < pd.Period("2017Q1"): continue
        G = dict(enumerate(clusters(dd.iloc[0]))) if kind == "honest" else fixed
        lo = days.get_loc(dd.iloc[0]); R60, HI, M = {}, {}, {}
        for n, s in G.items():
            ok = [x for x in s if liq.at[dd.iloc[0], x]]
            if len(ok) < 4: continue
            i = (1 + r[ok].iloc[max(0, lo - 125):lo + len(dd)].mean(axis=1)).cumprod()
            R60[n], HI[n], M[n] = i / i.shift(60) - 1, i / i.rolling(120, min_periods=100).max(), ok
        R60, HI = pd.DataFrame(R60).reindex(dd), pd.DataFrame(HI).reindex(dd)
        hot = (R60.rank(axis=1, pct=True) > .9) & (HI >= .98)
        for d in dd:
            i = days.get_loc(d)
            if i % 5 == 0:
                for n in M: base.append(dict(d=d, **{f"f{h}": fwd(M[n], i, h) for h in H}))
            for n in hot.columns[hot.loc[d]]:
                m = set(M[n]); seen = any(i - j < 60 and len(m & o) >= .5 * min(len(m), len(o)) for j, o in recent)
                recent = [(j, o) for j, o in recent if i - j < 60] + [(i, m)]       # condition still on = still armed off
                if seen: continue
                g = (cum[M[n]].iloc[i] / cum[M[n]].iloc[i - 60]).sort_values(ascending=False).index
                k = max(1, len(g) // 3)
                out.append(dict(d=d, theme=str(n), n=len(g), r60=R60.at[d, n], members=",".join(g), **{f"f{h}": fwd(M[n], i, h) for h in H},
                                **{f"top1_{h}": fwd(list(g[:1]), i, h) for h in H}, **{f"top_{h}": fwd(list(g[:k]), i, h) for h in H}, **{f"bot_{h}": fwd(list(g[-k:]), i, h) for h in H}))
    a, b = pd.DataFrame(out), pd.DataFrame(base); a.to_parquet(C.O / f"alarms_{kind}.parquet"); b.to_parquet(C.O / f"base_{kind}.parquet")
    res = {}
    for h in H:
        k = f"f{h}"; bm = b.groupby(b.d.dt.to_period("M"))[k].mean(); mo = a.d.dt.to_period("M"); x = a[k] - mo.map(bm).values
        res[h] = dict(alarms=int(a[k].notna().sum()), after=round(a[k].mean(), 4), all_days=round(b[k].mean(), 4), edge=round(x.mean(), 4), edge_ci=C.ci(x, mo.astype(str)), win=round((a[k] > 0).mean(), 3),
                      up20=round((a[k] > .2).mean(), 3), up20_base=round((b[k] > .2).mean(), 3), strongest1=round(a[f"top1_{h}"].mean(), 4), strongest=round(a[f"top_{h}"].mean(), 4), weakest=round(a[f"bot_{h}"].mean(), 4),
                      top_minus_bot_ci=C.ci(a[f"top_{h}"] - a[f"bot_{h}"], mo.astype(str)))
    res["by_year_60"] = (a.groupby(a.d.dt.year).f60.mean()).round(3).to_dict()
    json.dump(res, open(C.O / f"b_{kind}.json", "w"), indent=1); print(kind, json.dumps(res, indent=0))


scan(sys.argv[1])
