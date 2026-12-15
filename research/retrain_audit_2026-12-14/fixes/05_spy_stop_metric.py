"""Which early-stopping metric fits SPY's pooled binary labels? (retrain audit 2026-12-14, diagnostic only)

SPY's policy ranks scores (trailing percentile), so only the ORDER of scores matters. Logloss also penalizes a
base-rate shift between the inner-train and inner-validation periods, which can stop training early even when the
ranking still improves. For selection-window folds only (never the holdout), fit up to MAX trees on the fold's inner
split and record where inner logloss bottoms and where inner AUC peaks, plus the fold's test AUC at each count.
Usage: PYTHONPATH=. .venv/bin/python research/retrain_audit_2026-12-14/fixes/05_spy_stop_metric.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from strategies.model_training.retrain import spy
from strategies.model_training.retrain.common import inner_split, walk_forward_folds
from strategies.model_training.training_report import auc

MAX, FOLDS, LABELS = 400, (1, 3, 5, 7), ("b_long", "b_short")       # folds 1-7 lie in the selection window
cfg = spy.CONFIG
b = Path("Data/retrain_kit/cynolycus_retrain/bundles/spy_daytrader")
meta = json.loads((b / "bundle_manifest.json").read_text())
df, X = spy.load_bundle(b, meta["features"], [], cfg)
sessions = df["session"].astype(str).to_numpy()
folds = {f.k: f for f in walk_forward_folds(df["timestamp"], sessions, cfg["folds"]["starts"], cfg["folds"]["end"],
                                            cfg["folds"]["embargo_sessions"])}
rows = []
for lab in LABELS:
    spec = cfg["labels"][lab]
    net = spy.post_entry_net_bp(df["px_fill"].to_numpy(float), df[f"px_exit_h{spec['horizon_min']}"].to_numpy(float),
                                df["can_enter"].to_numpy(bool), sign=1 if spec["side"] == "long" else -1, cost_bp=cfg["cost_bp"])
    y = np.where(np.isfinite(net), (net > 0).astype(float), np.nan)
    for k in FOLDS:
        f = folds[k]
        tr = f.train & np.isfinite(y)
        te = f.test & np.isfinite(y)
        a, v = inner_split(tr, sessions, inner_share=0.15, embargo_sessions=cfg["folds"]["embargo_sessions"])
        p = spy._xgb_params(cfg, None, "cpu", "binary:logistic")
        m = xgb.XGBClassifier(**p, n_estimators=MAX, random_state=cfg["seeds"][spec["side"]], eval_metric=["logloss", "auc"])
        m.fit(X[a], y[a].astype(int), eval_set=[(X[v], y[v].astype(int))], verbose=False)
        ev = m.evals_result()["validation_0"]
        ll, au = np.array(ev["logloss"]), np.array(ev["auc"])
        n_ll, n_au = int(ll.argmin()) + 1, int(au.argmax()) + 1
        out = {"label": lab, "fold": k, "test_start": str(f.test_start.date()), "inner_rate_train": float(y[a].mean()),
               "inner_rate_val": float(y[v].mean()), "n_logloss": n_ll, "n_auc": n_au,
               "inner_auc_at_logloss_stop": float(au[n_ll - 1]), "inner_auc_best": float(au.max())}
        for tag, n in (("logloss", n_ll), ("auc", n_au), ("max", MAX)):
            out[f"test_auc_{tag}"] = float(auc(y[te], m.predict_proba(X[te], iteration_range=(0, n))[:, 1]))
        rows.append(out)
        print(out, flush=True)
res = pd.DataFrame(rows)
res.to_csv(Path(__file__).with_suffix(".csv"), index=False)
print(res.round(4).to_string())
