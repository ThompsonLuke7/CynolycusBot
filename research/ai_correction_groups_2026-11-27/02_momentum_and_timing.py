"""Was the correction a momentum crash, and did the worst groups top before QQQ? (DESCRIPTIVE)

Same universe and v4 themes as 01. (a) Rank correlation between each stock's/theme's pre-peak
momentum (close 2026-07-01 -> 2026-10-02) and its correction return (10-06 -> 11-20).
(b) For each v4 theme with >= 8 names: an equal-weight index (daily mean return, from 08-01),
its peak date, how far it had already fallen from that peak by the QQQ peak (10-06), and its
breadth (share of members above their own 20-day mean) on 09-15, 10-06 and 10-20.
One episode, sealed test window: description, not a test.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
D = REPO / "Data/shared/bars/1d"


def closes(path):
    d = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
    d.index = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d.index >= "2026-05-01"]


u = pd.read_csv(OUT / "v4_theme_correction.csv")  # theme table from 01 (for theme list only)
v4 = pd.read_csv(REPO / "themes/theme_expansion_legacy/data/theme_map_v4.csv").set_index("ticker")["theme_1"]
px, dv = {}, {}
for p in glob.glob(str(D / "*.parquet")):
    t = Path(p).stem
    if t not in v4.index and t != "QQQ":
        continue
    d = closes(p)
    if len(d) < 120 or pd.Timestamp("2026-11-20") not in d.index:
        continue
    if np.log(d["close"]).diff().abs().max() > np.log(1.45):
        continue
    pre = d.loc["2026-07-01":"2026-09-30"]
    if d["close"].loc[:"2026-10-02"].iloc[-1] < 5 or len(pre) < 50:
        continue
    px[t] = d["close"]; dv[t] = float((pre["close"] * pre["volume"]).median())
P = pd.DataFrame(px).sort_index()
qqq = P.pop("QQQ")
keep = pd.Series(dv).drop("QQQ", errors="ignore").sort_values(ascending=False).head(1000).index
P = P[keep]
mom = P.loc["2026-10-02"] / P.loc["2026-07-01"] - 1
cor = P.loc["2026-11-20"] / P.loc["2026-10-06"] - 1
theme = v4.reindex(P.columns)
res = {"n": int(P.shape[1]),
       "stock_rank_corr_mom_vs_correction": float(mom.rank().corr(cor.rank())),
       "momentum_quintile_median_correction": cor.groupby(pd.qcut(mom.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])).median().round(3).to_dict()}
tm = pd.DataFrame({"mom": mom, "cor": cor, "theme": theme}).groupby("theme").agg(n=("cor", "size"), mom=("mom", "median"), cor=("cor", "median"))
tm = tm[tm["n"] >= 5]
res["theme_rank_corr_mom_vs_correction"] = float(tm["mom"].rank().corr(tm["cor"].rank()))
rows = []
R = P.pct_change().loc["2026-08-01":]
above = P > P.rolling(20).mean()
for th, g in theme.groupby(theme):
    cols = g.index.tolist()
    if len(cols) < 8:
        continue
    idx = (1 + R[cols].mean(axis=1)).cumprod()
    peak = idx.loc[:"2026-11-20"].idxmax()
    rows.append({"theme": th, "n": len(cols), "peak": str(peak.date()),
                 "dd_at_qqq_peak": round(float(idx.loc["2026-10-06"] / idx.loc[:"2026-10-06"].max() - 1), 3),
                 "corr_10_06_to_11_20": round(float(idx.loc["2026-11-20"] / idx.loc["2026-10-06"] - 1), 3),
                 "breadth_09_15": round(float(above.loc["2026-09-15", cols].mean()), 2),
                 "breadth_10_06": round(float(above.loc["2026-10-06", cols].mean()), 2),
                 "breadth_10_20": round(float(above.loc["2026-10-20", cols].mean()), 2)})
q = (1 + qqq.pct_change().loc["2026-08-01":]).cumprod()
res["qqq_peak"] = str(q.loc[:"2026-11-20"].idxmax().date())
tl = pd.DataFrame(rows).sort_values("corr_10_06_to_11_20")
tl.to_csv(OUT / "02_theme_timing.csv", index=False)
res["themes"] = tl.to_dict(orient="records")
(OUT / "02_summary.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps({k: v for k, v in res.items() if k != "themes"}, indent=2, default=str))
print(tl.to_string(index=False))
