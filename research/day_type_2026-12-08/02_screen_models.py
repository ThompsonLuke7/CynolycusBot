"""Screen, models, spread bridge and intraday update for the chop-vs-trend question (plan in README.md).

    PYTHONPATH=. .venv/bin/python -W ignore research/day_type_2026-12-08/02_screen_models.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
OUTD = HERE / "outputs"
PANEL = REPO / "Data" / "research" / "day_type" / "panel_clock.parquet"
X3 = REPO / "research" / "level_confluence_trades_2026-12-07"

_spec = importlib.util.spec_from_file_location("x1", X3 / "01_spy_trades.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

CORE = ["abs_gap", "abs_ret_open", "abs_vwap", "abs_or_break", "s_range_atr", "early_tr", "s_rv_ratio", "s_vixy",
        "d_log_rv20", "d_log_rv5", "d_prev_range", "d_atr_pct", "forecast_rest_range_atr",
        "vix", "vix_chg1", "vix9d_vix", "vix_vix3m", "vvix", "iv_rv", "add_z", "abs_add_z", "trin",
        "abs_spx_ret1", "spx_range1", "abs_dxy_ret1", "abs_wti_ret1", "abs_ust10y_chg1", "abs_hyg_ief_ret1",
        "rsp_spx_ret1", "rsp_spx_ret5", "sector_disp1", "pm_range_atr", "prev_day_tr", "prev_chop",
        "fomc", "fomc_post14", "nfp", "opex", "monday", "friday", "month_end", "megacap_earnings"]
REGIME = ["reg_breadth_z", "reg_sector_dispersion_z", "reg_risk_appetite_z", "reg_liquidity_stress_z",
          "reg_credit_risk_z", "reg_spy_trend_state"]


def load() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    for c in ("s_gap", "s_ret_open", "s_vwap", "s_or_break", "add_z", "spx_ret1", "dxy_ret1", "wti_ret1",
              "ust10y_chg1", "hyg_ief_ret1"):
        p["abs_" + c.replace("s_", "", 1) if c.startswith("s_") else "abs_" + c] = p[c].abs()
    so_far = p["s_range_atr"] * p["atr20"]
    p["early_tr"] = (p["close"] - p["day_open"]).abs() / so_far.where(so_far > 0)
    p["log_move"] = np.log(p["rest_move_atr"] + 0.05)
    return p


def auc_ci(y: np.ndarray, s: np.ndarray, sess: np.ndarray, n_boot: int = 500) -> tuple[float, float, float]:
    """AUC with a session-block bootstrap 95% range."""
    ok = ~np.isnan(s)
    y, s, sess = y[ok], s[ok], sess[ok]
    base = roc_auc_score(y, s)
    rng = np.random.default_rng(20261208)
    uniq = np.unique(sess)
    idx = pd.Series(np.arange(len(y))).groupby(sess).indices
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[pick])) == 2:
            boots.append(roc_auc_score(y[pick], s[pick]))
    return float(base), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def screen(p: pd.DataFrame) -> pd.DataFrame:
    d = p[p.clock_min == 600]
    rows = []
    for f in CORE + REGIME:
        r = {"feature": f}
        for per in ("train", "val", "test"):
            g = d[d.period == per][[f, "rest_tr", "rest_move_atr"]].dropna()
            r[f"n_{per}"] = len(g)
            r[f"tr_{per}"] = spearmanr(g[f], g["rest_tr"]).statistic if len(g) > 30 and g[f].nunique() > 1 else np.nan
            r[f"mv_{per}"] = spearmanr(g[f], g["rest_move_atr"]).statistic if len(g) > 30 and g[f].nunique() > 1 else np.nan
        for t in ("tr", "mv"):
            s = np.sign([r[f"{t}_train"], r[f"{t}_val"], r[f"{t}_test"]])
            r[f"{t}_holds"] = bool(np.all(s == s[0]) and abs(r[f"{t}_val"]) >= 0.05)
        rows.append(r)
    return pd.DataFrame(rows)


def fit_models(p: pd.DataFrame, feats: list[str], train_mask: pd.Series) -> tuple[pd.Series, pd.Series]:
    X_cols = feats + ["log_mins_left"]
    q1, q2 = p.loc[train_mask & (p.clock_min == 600), "rest_tr"].quantile([1 / 3, 2 / 3])
    tr = p[train_mask].dropna(subset=X_cols + ["log_move", "rest_tr"])
    med = tr[X_cols].median()
    sc = StandardScaler().fit(tr[X_cols])
    Xall = sc.transform(p[X_cols].fillna(med))
    ridge = Ridge(alpha=1.0).fit(sc.transform(tr[X_cols]), tr["log_move"])
    cls = tr[(tr.rest_tr <= q1) | (tr.rest_tr >= q2)]
    logit = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(cls[X_cols]), (cls.rest_tr <= q1).astype(int))
    pred_move = pd.Series(np.exp(ridge.predict(Xall)) - 0.05, index=p.index)
    p_chop = pd.Series(logit.predict_proba(Xall)[:, 1], index=p.index)
    coefs = pd.Series(logit.coef_[0], index=X_cols).sort_values()
    print("  logistic chop coefficients (standardised; + = more chop): most negative / most positive")
    print("   ", coefs.head(6).round(2).to_dict())
    print("   ", coefs.tail(6).round(2).to_dict())
    return pred_move, p_chop, (q1, q2)


def evaluate(p: pd.DataFrame, name: str, pred_move: pd.Series, p_chop: pd.Series | None, q: tuple[float, float]) -> dict:
    out = {}
    for per in ("val", "test"):
        for clock in (600, 720, 840):
            g = p[(p.period == per) & (p.clock_min == clock)]
            rho = spearmanr(pred_move[g.index], g["rest_move_atr"], nan_policy="omit").statistic
            line = f"  {name:4s} {per:4s} {clock // 60:02d}:{clock % 60:02d}  move rho {rho:+.3f}"
            res = {"move_rho": float(rho)}
            if p_chop is not None:
                c = g[(g.rest_tr <= q[0]) | (g.rest_tr >= q[1])]
                a = auc_ci((c.rest_tr <= q[0]).astype(int).to_numpy(), p_chop[c.index].to_numpy(), c.session.to_numpy())
                line += f"  chop-vs-trend AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] (n={len(c)})"
                res["auc"] = a
            print(line)
            out[f"{per}_{clock}"] = res
    return out


def clustered_diff(y, d, g):
    X = np.column_stack([np.ones(len(y)), d.astype(float)])
    xtx = np.linalg.inv(X.T @ X)
    b = xtx @ X.T @ y
    e = y - X @ b
    meat = np.zeros((2, 2))
    for idx in pd.Series(range(len(y))).groupby(g).indices.values():
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    k = len(np.unique(g))
    se = math.sqrt((xtx @ meat @ xtx)[1, 1] * k / (k - 1))
    return float(b[1]), float(b[1] - 1.96 * se), float(b[1] + 1.96 * se)


def bridge(p: pd.DataFrame, pred_move: pd.Series, p_chop: pd.Series) -> dict:
    sp = pd.read_parquet(X3 / "outputs" / "x4_spreads_annotated.parquet")
    keyed = p.assign(pred_move=pred_move, p_chop=p_chop).set_index(["session", "clock_min"])
    rows = []
    for r in sp.itertuples():
        at = pd.Timestamp(f"{r.session} {r.t}", tz=x1.ET)
        m = at.hour * 60 + at.minute
        clocks = [c for c in range(600, 931, 30) if c <= m]
        key = (pd.Timestamp(r.session), clocks[-1]) if clocks else None
        if key is None or key not in keyed.index:
            rows.append(None)
            continue
        k = keyed.loc[key]
        bars = x1.spy_bars(r.session)
        px = float(bars.loc[bars.index <= at - pd.Timedelta(minutes=1), "close"].iloc[-1])
        cushion = abs(r.k_short - px) / float(k["atr20"])
        rows.append({"cushion_atr": cushion, "pred_move": float(k["pred_move"]), "p_chop": float(k["p_chop"])})
    ok = [i for i, v in enumerate(rows) if v is not None]
    sp = sp.iloc[ok].reset_index(drop=True).join(pd.DataFrame([rows[i] for i in ok]))
    sp["cushion_ratio"] = sp["cushion_atr"] / sp["pred_move"].clip(lower=0.02)
    res = {"n": int(len(sp)), "sessions": int(sp.session.nunique())}
    for name, col in (("primary: cushion ratio", "cushion_ratio"), ("secondary: chop probability", "p_chop")):
        hi = (sp[col] > sp[col].median()).to_numpy()
        d = clustered_diff(sp.pnl.to_numpy(float), hi, sp.session.to_numpy())
        a, b = x1.clustered(sp.pnl[hi], sp.session[hi]), x1.clustered(sp.pnl[~hi], sp.session[~hi])
        print(f"  {name}: above median ${a[0]:+.1f} [{a[1]:+.1f},{a[2]:+.1f}] n={hi.sum()}, below ${b[0]:+.1f} "
              f"[{b[1]:+.1f},{b[2]:+.1f}] n={(~hi).sum()}; difference {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")
        res[name] = {"above": a, "below": b, "diff": d}
    sp.to_parquet(OUTD / "bridge_spreads.parquet")
    return res


def intraday(p: pd.DataFrame) -> dict:
    res = {}
    at14 = p[p.clock_min == 840]
    at10 = p[p.clock_min == 600]
    morning = (p[p.clock_min == 840].set_index("session")["s_range_atr"])
    for name, g in (("FOMC days", at14[at14.fomc == 1]), ("other days", at14[at14.fomc == 0])):
        s = g.session
        r = {"n": int(len(g)), "morning_range_atr": float(morning.reindex(s).mean()),
             "rest_range_atr_from_14": float(g.rest_range_atr.mean()), "rest_tr_from_14": float(g.rest_tr.mean()),
             "rest_move_atr_from_14": float(g.rest_move_atr.mean())}
        res[name] = r
        print(f"  {name:10s} n={r['n']:4d}  09:30-14:00 range {r['morning_range_atr']:.2f} ATR | after 14:00: range "
              f"{r['rest_range_atr_from_14']:.2f} ATR, net move {r['rest_move_atr_from_14']:.2f} ATR, trend ratio {r['rest_tr_from_14']:.2f}")
    fomc_sess = set(at10[at10.fomc == 1].session)
    m = p[p.session.isin(fomc_sess)]
    chop_morning = m[(m.clock_min == 840)].assign(early_tr=lambda x: (x.close - x.day_open).abs() / (x.s_range_atr * x.atr20))
    calm = chop_morning[chop_morning.early_tr < 0.30]
    print(f"  FOMC days with a choppy morning (10:00-14:00 trend ratio < 0.30): {len(calm)}; after 14:00 their trend ratio "
          f"{calm.rest_tr.mean():.2f}, net move {calm.rest_move_atr.mean():.2f} ATR (other days after 14:00: "
          f"{at14[at14.fomc == 0].rest_move_atr.mean():.2f} ATR)")
    res["fomc_choppy_morning"] = {"n": int(len(calm)), "rest_tr": float(calm.rest_tr.mean()), "rest_move": float(calm.rest_move_atr.mean())}
    sp = pd.read_parquet(X3 / "outputs" / "x4_spreads_annotated.parquet")
    sp["hour"] = pd.cut(sp.t.str[:2].astype(int) + sp.t.str[3:].astype(int) / 60, [10, 11, 12, 13, 14, 15.6],
                        right=False, labels=["10-11", "11-12", "12-13", "13-14", "14-15:30"])
    tab = sp.groupby(["day_type", "hour"], observed=True)["pnl"].agg(["count", "mean"]).round(1).unstack("day_type")
    print("  X3 spreads by entry hour x day type ($ per spread):\n" + tab.to_string())
    res["spreads_hour_daytype"] = json.loads(tab.to_json())
    return res


def main() -> None:
    OUTD.mkdir(parents=True, exist_ok=True)
    p = load()
    print("=== 1. screen at 10:00 (Spearman; tr = rest-of-day trend ratio, mv = rest-of-day net move) ===")
    s = screen(p)
    s.to_csv(OUTD / "screen_10am.csv", index=False)
    show = s[s.tr_holds | s.mv_holds].sort_values("mv_val", key=abs, ascending=False)
    print(show[["feature", "tr_train", "tr_val", "tr_test", "tr_holds", "mv_train", "mv_val", "mv_test", "mv_holds"]].round(3).to_string(index=False))
    print(f"  holds up: trend ratio {int(s.tr_holds.sum())} of {len(s)}, net move {int(s.mv_holds.sum())} of {len(s)}")
    res = {"screen": s.to_dict("records")}
    print("\n=== 2. models ===")
    m0 = p["forecast_rest_range_atr"]
    res["M0"] = evaluate(p, "M0", m0, None, (0, 0))
    print(" M1 (features since 2016):")
    pm1, pc1, q = fit_models(p, CORE, p.period == "train")
    res["M1"] = evaluate(p, "M1", pm1, pc1, q)
    print(" M2 (+ regime z-scores, fit 2020-07..2023):")
    pm2, pc2, q2 = fit_models(p, CORE + REGIME, (p.period == "train") & (p.session >= "2020-07-27"))
    res["M2"] = evaluate(p, "M2", pm2, pc2, q2)
    print("\n=== 3. spread bridge (X3 spreads, all in the 2026 test period) ===")
    res["bridge"] = bridge(p, pm1, pc1)
    print("\n=== 4. intraday update ===")
    res["intraday"] = intraday(p)
    p.assign(pred_move_m1=pm1, p_chop_m1=pc1)[["session", "clock_min", "period", "pred_move_m1", "p_chop_m1", "rest_tr",
                                                 "rest_move_atr", "day_type"]].to_parquet(OUTD / "predictions.parquet")
    (OUTD / "summary.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
