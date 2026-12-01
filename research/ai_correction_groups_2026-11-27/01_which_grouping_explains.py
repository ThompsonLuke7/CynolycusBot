"""Which pre-defined grouping explains the 2026-10/11 correction? (DESCRIPTIVE, in-sample episode)

The question (user, 2026-11-27): the worst losers of the last two months were "all the AI trade" but
span sectors. How should a group like that be modelled: hand themes, correlation sectors, dynamic
themes, or return exposures? Every grouping/exposure here is fixed from data available BEFORE the
2026-10-06 QQQ peak, so this asks "which ex-ante definition captures the move", not "what fits it".

Universe: shared 1d cache; close >= $5 on 2026-10-02; top 1,500 by median dollar volume Jul-Sep;
names with any |daily move| > 45% from 2026-05-01 dropped (the cache is mostly unadjusted).
Target: close 2026-10-06 -> 2026-11-20 (QQQ peak -> trough), also -> 2026-11-25.
Groupings (as of ~2026-10-01):
  v4        hand-curated theme_1 (themes/theme_expansion_legacy/data/theme_map_v4.csv, file dated 06-03)
  corr_sec  correlation sector, snapshot 2026-10-01 (Data/shared/market_regime/sector_assignments.parquet)
  dyn       dynamic theme primary, as_of 2026-09-28 (top membership_score), available before 10-03
  betas     OLS betas to SPY, QQQ, SMH, IGV, XLU on daily returns 2026-05-01..2026-09-30
Score: cross-sectional R^2 out of sample, 2-fold over random halves of the stocks (group means /
betas fitted on one half, scored on the other), averaged over 50 random splits.
This is one episode inside the sealed test window: description only, nothing is selected on it.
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
PEAK, TROUGH, LAST = pd.Timestamp("2026-10-06"), pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-25")
BETA_START, BETA_END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-09-30")
FACTORS = ["SPY", "QQQ", "SMH", "IGV", "XLU"]


def closes(path: str) -> pd.Series | None:
    d = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
    idx = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    d.index = idx
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[d.index >= BETA_START]


def main() -> int:
    OUT.mkdir(exist_ok=True)
    fac = {f: closes(str(D / f"{f}.parquet"))["close"] for f in FACTORS}
    rows, rets = [], {}
    for p in glob.glob(str(D / "*.parquet")):
        t = Path(p).stem
        d = closes(p)
        if d is None or len(d) < 120 or PEAK not in d.index or TROUGH not in d.index or LAST not in d.index:
            continue
        r = np.log(d["close"]).diff()
        if r.abs().max() > np.log(1.45):
            continue
        pre = d.loc["2026-07-01":"2026-09-30"]
        px = d["close"].loc[:"2026-10-02"].iloc[-1]
        if px < 5 or len(pre) < 50:
            continue
        rows.append({"ticker": t, "dv": float((pre["close"] * pre["volume"]).median()),
                     "ret_corr": d.at[TROUGH, "close"] / d.at[PEAK, "close"] - 1,
                     "ret_last": d.at[LAST, "close"] / d.at[PEAK, "close"] - 1})
        rets[t] = r.loc[BETA_START:BETA_END]
    u = pd.DataFrame(rows)
    u = u[~u["ticker"].isin(FACTORS)].sort_values("dv", ascending=False).head(1500).set_index("ticker")

    # betas (pre-period only)
    F = pd.DataFrame({f: np.log(s).diff() for f, s in fac.items()}).loc[BETA_START:BETA_END].dropna()
    B = {}
    for t in u.index:
        y = rets[t].reindex(F.index)
        ok = y.notna()
        if ok.sum() < 80:
            continue
        X = np.column_stack([np.ones(ok.sum()), F[ok].to_numpy()])
        B[t] = np.linalg.lstsq(X, y[ok].to_numpy(), rcond=None)[0][1:]
    betas = pd.DataFrame(B, index=[f"b_{f}" for f in FACTORS]).T
    u = u.join(betas, how="inner")

    # groupings
    v4 = pd.read_csv(REPO / "themes/theme_expansion_legacy/data/theme_map_v4.csv").set_index("ticker")["theme_1"]
    sa = pd.read_parquet(REPO / "Data/shared/market_regime/sector_assignments.parquet")
    sa = sa[pd.to_datetime(sa["snapshot_month"]) == "2026-10-01"].set_index("ticker")["sector_etf"]
    h = pd.read_parquet(REPO / "themes/dynamic_theme/outputs/ticker_theme_membership_history.parquet",
                        columns=["as_of", "available_at", "ticker", "theme", "membership_score"])
    h = h[(pd.to_datetime(h["as_of"]) == "2026-09-28") & (pd.to_datetime(h["available_at"], utc=True) < "2026-10-03")]
    dyn = h.sort_values("membership_score", ascending=False).drop_duplicates("ticker").set_index("ticker")["theme"]
    u["v4"], u["corr_sec"], u["dyn"] = v4.reindex(u.index), sa.reindex(u.index), dyn.reindex(u.index)

    rng = np.random.default_rng(0)

    def cv_r2(target: str, kind: str, col=None, sub=None) -> float:
        df = u if sub is None else u.loc[sub]
        y = df[target].clip(df[target].quantile(0.01), df[target].quantile(0.99))
        scores = []
        for _ in range(50):
            half = rng.random(len(df)) < 0.5
            for a, b in ((half, ~half), (~half, half)):
                ya, yb = y[a], y[b]
                if kind == "group":
                    g = df[col].fillna("_none")
                    means = ya.groupby(g[a]).mean()
                    pred = g[b].map(means).fillna(ya.mean())
                elif kind == "betas":
                    Xa = np.column_stack([np.ones(a.sum()), df.loc[a, betas.columns]])
                    coef = np.linalg.lstsq(Xa, ya, rcond=None)[0]
                    pred = np.column_stack([np.ones(b.sum()), df.loc[b, betas.columns]]) @ coef
                else:  # betas + v4 group residual means
                    Xa = np.column_stack([np.ones(a.sum()), df.loc[a, betas.columns]])
                    coef = np.linalg.lstsq(Xa, ya, rcond=None)[0]
                    res = ya - Xa @ coef
                    g = df[col].fillna("_none")
                    gm = res.groupby(g[a]).mean()
                    pred = np.column_stack([np.ones(b.sum()), df.loc[b, betas.columns]]) @ coef + g[b].map(gm).fillna(0).to_numpy()
                scores.append(1 - np.sum((yb - pred) ** 2) / np.sum((yb - yb.mean()) ** 2))
        return float(np.mean(scores))

    res = {"n_stocks": int(len(u)), "coverage": {c: float(u[c].notna().mean()) for c in ["v4", "corr_sec", "dyn"]},
           "n_groups": {c: int(u[c].nunique()) for c in ["v4", "corr_sec", "dyn"]}, "oos_r2": {}}
    covered = u.index[u["v4"].notna()]
    for target in ["ret_corr", "ret_last"]:
        res["oos_r2"][target] = {
            "all_1500": {"corr_sec": cv_r2(target, "group", "corr_sec"), "dyn": cv_r2(target, "group", "dyn"),
                         "betas": cv_r2(target, "betas")},
            "v4_covered": {"v4": cv_r2(target, "group", "v4", covered), "corr_sec": cv_r2(target, "group", "corr_sec", covered),
                           "dyn": cv_r2(target, "group", "dyn", covered), "betas": cv_r2(target, "betas", sub=covered),
                           "betas+v4": cv_r2(target, "both", "v4", covered)},
        }
    # who were the worst? spread of the worst decile across groupings
    worst = u[u["ret_corr"] <= u["ret_corr"].quantile(0.10)]
    res["worst_decile"] = {"n": int(len(worst)), "cutoff": float(u["ret_corr"].quantile(0.10)),
                           "median_ret": float(worst["ret_corr"].median()),
                           "corr_sec_counts": worst["corr_sec"].value_counts().to_dict(),
                           "v4_top": worst["v4"].value_counts().head(12).to_dict(),
                           "v4_share_covered": float(worst["v4"].notna().mean()),
                           "median_beta_SMH_worst_vs_all": [float(worst["b_SMH"].median()), float(u["b_SMH"].median())]}
    g = (u.groupby("v4")["ret_corr"].agg(n="size", median="median", share_down_20=lambda s: (s < -0.20).mean())
         .query("n >= 5").sort_values("median"))
    g.to_csv(OUT / "v4_theme_correction.csv")
    res["v4_worst_themes"] = g.head(12).round(3).reset_index().to_dict(orient="records")
    res["v4_best_themes"] = g.tail(6).round(3).reset_index().to_dict(orient="records")
    (OUT / "01_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
