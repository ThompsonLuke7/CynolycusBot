"""Part D: calls on stocks with a story, split by whether their closest lookalikes also have one."""
import importlib.util, inspect, json, warnings
import numpy as np, pandas as pd
import common as C
warnings.filterwarnings("ignore")
S = C.R / "research/big_win_runners_2026-12-30"; sp = importlib.util.spec_from_file_location("u", S / "12_unseen.py"); U = importlib.util.module_from_spec(sp); sp.loader.exec_module(U)


def full_plan():
    """The study's own plan code, stopped before it samples, so every stock's story flag is available."""
    src = inspect.getsource(U.plan); head, _ = src.split("    x['arm']=", 1); assert "g[['d','symbol','g_r60']]" in head
    head = head.replace("g[['d','symbol','g_r60']]", "g[['d','symbol','g_r60','peers']]"); ns = U.__dict__; exec(head + "    return x\n", ns); return ns["plan"]()


def peer_story(x):
    k = x.drop_duplicates(["d", "symbol"]); m = {d: g.set_index("symbol").story.astype(float).to_dict() for d, g in k.groupby("d")}
    return k.assign(gs=[np.nan if not isinstance(p, str) else np.nanmean([m[d].get(s, np.nan) for s in p.split(",")]) for d, p in zip(k.d, k.peers)])[["d", "symbol", "gs"]]


new = pd.read_parquet(C.R / "Data/research/big_win_runners/trades.parquet"); new = new[new.hold.notna()]; ctx = pd.read_parquet(C.R / "Data/research/big_win_runners/context.parquet")
ctx["story"] = (ctx.surp > 0) & (ctx.revg >= .2); new = new.drop(columns=[k for k in ("gs",) if k in new]).merge(peer_story(ctx), on=["d", "symbol"], how="left"); new["mo"] = new.d.dt.strftime("%Y-%m")
f = full_plan(); g = peer_story(f); old = pd.read_parquet(U.O / "trades.parquet"); old = old[(old.delta == .35) & old.hold.notna()].merge(g, on=["d", "symbol"], how="left")
chk = old.drop(columns="story").merge(f[["d", "symbol", "story"]], on=["d", "symbol"]); assert ((chk.arm != "control") == chk.story).all()
g.to_parquet(C.O / "gs_old.parquet"); new[["d", "symbol", "delta", "gs"]].to_parquet(C.O / "gs_new.parquet"); out = {}
for nm, x in (("2017-23", old[old.arm != "control"]), ("2024-26", new[(new.delta == .35) & new.story])):
    # arms: 'rule' rows are the hot leaders, kept in full; other story names are a random 40 a week
    for k in ("hold", "trail"):
        y = x[x[k].notna()]; a, b = y[y.gs >= .4], y[y.gs < .4]; bm = b.groupby("mo")[k].mean(); dif = a[k] - a.mo.map(bm)
        out[f"{nm}|{k}"] = dict(narrative_n=len(a), narrative=round(a[k].mean() - 1, 3), narrative_ci=C.ci(a[k] - 1, a.mo), lone_n=len(b), lone=round(b[k].mean() - 1, 3), diff=round(dif.mean(), 3), diff_ci=C.ci(dif, a.mo),
                                by_year=(a.groupby(a.d.dt.year)[k].mean() - 1).round(2).to_dict(), lone_by_year=(b.groupby(b.d.dt.year)[k].mean() - 1).round(2).to_dict(), x5=[round((a[k] >= 5).mean(), 3), round((b[k] >= 5).mean(), 3)],
                                by_share=(y.groupby(pd.cut(y.gs, [-.01, .05, .15, .25, .35, .45, 1]))[k].agg(["mean", "size"])).round(2).astype(str).agg("/".join, axis=1).rename(str).to_dict())
json.dump(out, open(C.O / "d.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
