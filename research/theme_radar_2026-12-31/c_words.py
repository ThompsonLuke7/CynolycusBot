"""Part C: words that suddenly spread through company earnings releases, and what those companies' stocks did next."""
import gzip, json, re, sys, zlib, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import common as C
warnings.filterwarnings("ignore")
REL = C.R / "Data/raw/sec_earnings_releases"
STOP = set("""a an and are as at be been but by for from has have had he her his i if in into is it its may more most not of on or our she so such than that the their them then there these they this to us was we were what when which who will with would you your
january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday quarter first second third fourth fiscal year years month months ended full half inc corp ltd llc nyse nasdaq today also over under during within million billion thousand percent""".split())
TOK = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*"); BAD = re.compile(r"^(fy|q|h|cy|ex)\d")


def terms(text):
    t = [w for w in TOK.findall(text[:12000].lower())]
    g = [w for w in t if len(w) > 1 and w not in STOP and not BAD.match(w)]
    ok = lambda w: len(w) > 1 and w not in STOP and not BAD.match(w)
    return set(g) | {a + " " + b for a, b in zip(t, t[1:]) if ok(a) and ok(b)}


def one(a):
    t, acc = a
    try: s = gzip.open(REL / t / f"{acc}.txt.gz", "rt", errors="ignore").read()
    except OSError: return np.array([], dtype=np.uint32)
    return np.unique(np.fromiter((zlib.crc32(w.encode()) for w in terms(s)), dtype=np.uint32))


def names(a):
    t, acc, want = a
    s = gzip.open(REL / t / f"{acc}.txt.gz", "rt", errors="ignore").read()
    return {h: w for w in terms(s) if (h := zlib.crc32(w.encode())) in want}


def main():
    m = pd.read_parquet(REL / "_manifest.parquet"); m = m[(m.status == "ok") & (m.chars > 1500)].sort_values("acceptance_ts").reset_index(drop=True)
    m["at"] = m.acceptance_ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    with Pool(5) as p: H = p.map(one, list(zip(m.ticker, m.accession)), chunksize=200)
    P = C.prices(); c = P["close"]; days = c.index[c.SPY.notna()]; c = c.reindex(days); r = c.pct_change(fill_method=None); vol = r.rolling(60, min_periods=48).std(); cum = (1 + r.fillna(0)).cumprod()
    U = {k: set(g.symbol) for k, g in C.universe().groupby("mo")}
    me = pd.Series(days, index=days).groupby(days.to_period("M")).max(); me = me[(me >= "2017-01-01") & (me <= "2026-09-24")]
    def window(d):
        now = d + pd.Timedelta(hours=16); w = m[(m["at"] <= now) & (m["at"] > now - pd.Timedelta(days=100))].drop_duplicates("ticker", keep="last"); return w
    def shares(w):
        h, k = np.unique(np.concatenate([H[i] for i in w.index]), return_counts=True); return h, k / len(w), k
    last, E, rows = {}, [], []
    for d in me:
        w, w0 = window(d), window(d - pd.DateOffset(years=1)); h, s, k = shares(w); h0, s0, _ = shares(w0)
        j = np.searchsorted(h0, h); j[j == len(h0)] = 0; old = np.where(h0[j] == h, s0[j], 0.); new = (k >= 12) & (s >= 2.5 * np.maximum(old, 1 / len(w0)))
        hit = [(x, a, b, n) for x, a, b, n in zip(h[new], s[new], old[new], k[new]) if x not in last or (d - last[x]).days > 365]
        for x, a, b, n in hit: last[x] = d; E.append(dict(d=d, h=int(x), share=a, before=b, n=int(n)))
        i = days.get_loc(d); u = [x for x in U[d.to_period("M")] if x in c and i + 1 < len(days)]
        z = pd.DataFrame(dict(symbol=u)); z["d"] = d; z["vol"] = z.symbol.map(vol.loc[d]); z = z.dropna(); z["vb"] = pd.qcut(z.vol, 10, labels=False)
        for q in (20, 60, 120): z[f"f{q}"] = (z.symbol.map(cum.iloc[i + 1 + q] / cum.iloc[i + 1]) - cum.SPY.iloc[i + 1 + q] / cum.SPY.iloc[i + 1]) if i + 1 + q < len(days) else np.nan
        H1 = set(x[0] for x in hit); T = w.set_index(w.ticker.str.replace("-", ".")).pipe(lambda q: pd.Series(w.index, index=q.index)); idx = z.symbol.map(T[~T.index.duplicated()])
        z["has"] = idx.notna(); arr = np.array(sorted(H1), dtype=np.uint32)
        z["emerging"] = [int(np.isin(arr, H[int(t)]).sum()) if t == t else 0 for t in idx]; rows.append(z)
    E, X = pd.DataFrame(E), pd.concat(rows); want = set(E.h); g = m.sample(min(12000, len(m)), random_state=0); D = {}
    with Pool(5) as p:
        for o in p.imap_unordered(names, [(t, a, want) for t, a in zip(g.ticker, g.accession)], chunksize=100): D.update(o)
    E["term"] = E.h.map(D); E.to_parquet(C.O / "emerging_terms.parquet"); X.to_parquet(C.O / "word_panel.parquet")
    X = X[X.has]; X["mo"] = X.d.dt.strftime("%Y-%m"); out = {}
    print("terms per month", E.groupby("d").size().describe().round(1).to_dict())
    for nm, sel in (("any", X.emerging >= 1), ("3+", X.emerging >= 3), ("top tenth by count", X.groupby("d").emerging.rank(pct=True) > .9)):
        for q in (20, 60, 120):
            y = X[X[f"f{q}"].notna()]; s = sel.reindex(y.index) if False else sel[X[f"f{q}"].notna().values]; ctl = y[~s.values].groupby(["d", "vb"])[f"f{q}"].mean(); a = y[s.values]
            e = a[f"f{q}"].values - pd.MultiIndex.from_arrays([a.d, a.vb]).map(ctl.to_dict()).values.astype(float); out[f"{nm}|{q}"] = dict(n=len(a), vs_spy=round(a[f"f{q}"].mean(), 4), edge=round(np.nanmean(e), 4), ci=C.ci(e, a.mo))
    json.dump(out, open(C.O / "c.json", "w"), indent=1); [print(k, v) for k, v in out.items()]


if __name__ == "__main__": main()
