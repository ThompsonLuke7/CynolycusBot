"""SPY daytrader: honest walk-forward entry scores for a regime replay.

WHY. The SPY daytrader has never been replayed by regime because its live entry models have no honest
history (checked 2026-11-29):
  * long  = competition_20260619 xgb ranker (seed 43): its seed was picked on the 2025-06..2026-04 test
            period, so scores before 2026-04-02 are selection-contaminated;
  * short = swing_support_single: a full-fit run; its .npy OOF array is all NaN and its parquet "oof"
            columns equal the full-fit (in-sample) predictions exactly.
Only 2026-04-02..06-18 has honest frozen-model scores (backtests/20260619_spy_competition).

This refits the LIVE LONG recipe walk-forward (expanding window, half-year test folds 2022H1..2026Q1,
2-session embargo; labels resolve within 20 bars) so every score is out of sample. The short side
uses the same recipe for short_swing_label (the competition short ranker, seed 45) as a STAND-IN for
the live short model, whose multiclass swing_support label pipeline was not rebuilt here.

Recipe (competition_meta.json + spy_daytrader_train_colab.py): XGBRanker rank:ndcg, group by local
date, learning_rate 0.035, max_depth 5, subsample/colsample 0.85, tree_method hist, graded relevance
(positives split into 4 grades by mfe_up_atr / mfe_down_atr quantile), n_estimators = the winner's
best_iteration + 1 (181 long, 272 short), seeds 43 / 45.

Features: the 1,645-column training manifest MINUS every spyopt_* option feature, the dealer and the
bid/ask features. Leak screen 2026-11-29: spyopt_oiw_*_dual_gamma correlates 0.45-0.54 with the
10:00/12:00 -> close SPY return (intraday direction is otherwise ~unpredictable, E5): the options file
was joined by SAME trading day and carries end-of-day information. The June review also found these
features empty in live trading, so removing them is both leak-free and closer to what live sees.

Parity check first: the full-feature recipe refit on the original 70% train split must reproduce the
saved winner's test-period scores (Spearman reported); otherwise the walk-forward scores do not
represent the live model.

Output: Data/research/spy_regime_replay/oof_scores.parquet (timestamp, score_long, score_short, fold).

    OMP_NUM_THREADS=6 PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/01_walkforward_oof.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
MATRIX = REPO / "Data/processed/spy/training_export/spy_daytrader_context_matrix.parquet"
MANIFEST = REPO / "Data/processed/spy/training_export/spy_daytrader_context_manifest.json"
WINNERS = REPO / "Data/models/ga_xgboost/10min/competition_20260619"
OUT_DIR = REPO / "Data/research/spy_regime_replay"
SIDES = {"long": ("long_swing_label", "mfe_up_atr", 43, 180), "short": ("short_swing_label", "mfe_down_atr", 45, 271)}
PARAMS = dict(objective="rank:ndcg", tree_method="hist", learning_rate=0.035, max_depth=5, subsample=0.85,
              colsample_bytree=0.85, n_jobs=-1, verbosity=0)
EMBARGO_SESSIONS = 2
FOLD_STARTS = [pd.Timestamp(s, tz="UTC") for s in (
    "2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01",
    "2025-01-01", "2025-07-01", "2026-01-01", "2026-04-02")]


def excluded(feature: str) -> bool:
    f = feature.lower()
    return f.startswith("spyopt") or "dealer" in f or "bid_ask" in f or "bidask" in f


def graded(label: np.ndarray, mag: np.ndarray, bins: int = 4) -> np.ndarray:
    pos = label == 1
    g = np.zeros(len(label), np.float32)
    if pos.any():
        pct = pd.Series(mag[pos]).rank(pct=True).to_numpy()
        g[pos] = np.clip(np.ceil(np.nan_to_num(pct, nan=1.0 / bins) * bins), 1, bins)
    return g


def fit_rank(X: np.ndarray, rel: np.ndarray, dates: np.ndarray, seed: int, n_trees: int) -> xgb.XGBRanker:
    order = np.argsort(dates, kind="stable")  # rows are chronological, so this keeps time order in groups
    _, sizes = np.unique(dates[order], return_counts=True)
    m = xgb.XGBRanker(**PARAMS, random_state=seed, n_estimators=n_trees)
    m.fit(X[order], rel[order], group=sizes)
    return m


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    feats_all = manifest["feature_columns"]
    feats = [f for f in feats_all if not excluded(f)]
    labels = [v[0] for v in SIDES.values()] + [v[1] for v in SIDES.values()]
    df = pd.read_parquet(MATRIX, columns=["timestamp", "bar_date"] + labels + feats_all)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if not df["timestamp"].is_monotonic_increasing:
        raise RuntimeError("matrix rows must be chronological")
    dates = pd.to_datetime(df["bar_date"]).to_numpy()
    X_all = df[feats_all].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    keep_idx = np.array([feats_all.index(f) for f in feats])
    X = X_all[:, keep_idx]
    report = {"features_all": len(feats_all), "features_used": len(feats), "excluded": len(feats_all) - len(feats)}
    print(report, flush=True)

    # ---- parity: full features, original 70% split, n_trees = best_iteration + 1
    stamps = np.sort(df["timestamp"].unique())
    cut = stamps[int(len(stamps) * 0.70)]
    test_cut = stamps[int(len(stamps) * 0.85)]
    tr, te = (df["timestamp"] < cut).to_numpy(), (df["timestamp"] >= test_cut).to_numpy()
    for side, (lab, mag, seed, best_it) in SIDES.items():
        t0 = time.time()
        y = df[lab].to_numpy()
        m = fit_rank(X_all[tr], graded(y[tr], df[mag].to_numpy()[tr]), dates[tr], seed, best_it + 1)
        b = xgb.Booster()
        b.load_model(str(WINNERS / lab / "winner_model.ubj"))
        saved = b.predict(xgb.DMatrix(X_all[te]), iteration_range=(0, best_it + 1))
        mine = m.predict(X_all[te])
        rho = spearmanr(saved, mine).statistic
        top_saved, top_mine = saved >= np.quantile(saved, 0.85), mine >= np.quantile(mine, 0.85)
        report[f"parity_{side}"] = {"spearman_test": float(rho), "top15pct_overlap": float((top_saved & top_mine).sum() / top_saved.sum()),
                                    "seconds": round(time.time() - t0, 1)}
        print(side, "parity", report[f"parity_{side}"], flush=True)

    # ---- walk-forward, leak-free features
    out = pd.DataFrame({"timestamp": df["timestamp"], "score_long": np.nan, "score_short": np.nan, "fold": -1})
    sessions = np.unique(dates)
    for k in range(len(FOLD_STARTS) - 1):
        lo, hi = FOLD_STARTS[k], FOLD_STARTS[k + 1]
        te = ((df["timestamp"] >= lo) & (df["timestamp"] < hi)).to_numpy()
        if not te.any():
            continue
        first_test_session = dates[te].min()
        si = np.searchsorted(sessions, first_test_session)
        train_end_session = sessions[max(0, si - EMBARGO_SESSIONS)]
        tr = dates < train_end_session
        for side, (lab, mag, seed, best_it) in SIDES.items():
            t0 = time.time()
            y = df[lab].to_numpy()
            m = fit_rank(X[tr], graded(y[tr], df[mag].to_numpy()[tr]), dates[tr], seed, best_it + 1)
            out.loc[te, f"score_{side}"] = m.predict(X[te])
            print(f"fold {k} {lo.date()}..{hi.date()} {side}: train {int(tr.sum())} test {int(te.sum())} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        out.loc[te, "fold"] = k
    out = out[out["fold"] >= 0]
    out.to_parquet(OUT_DIR / "oof_scores.parquet")
    report["oof_rows"] = int(len(out))
    report["oof_span"] = [str(out["timestamp"].min()), str(out["timestamp"].max())]
    (OUT_DIR / "oof_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
