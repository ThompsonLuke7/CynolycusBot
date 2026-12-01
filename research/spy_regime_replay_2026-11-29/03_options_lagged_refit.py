"""Do the option features help the SPY daytrader once they are timed correctly?

Pre-registered 2026-11-30, before any result was computed. 01 excluded every spyopt_* feature because
the daily options file was joined by SAME trading day: all 67 are constant within each day, and
spyopt_oiw_call_dual_gamma correlates +0.45 with that day's open->close move but only -0.13 when the
previous day's value is used (verified 2026-11-30). This refit keeps the 67 option features but uses the
PREVIOUS session's values (known at the open), with everything else identical to 01: same folds,
embargo, recipe, seeds and the same dealer / bid-ask exclusions.

Compared with 01 (no option features) on identical OOF rows: AUC per year per side, and the replay of
the live policy (02's P0) on each score set. Option data exist from 2023 only, so the comparison that
can differ is 2023-2026Q1.
Decision (fixed now): correctly timed option features "help" only if both sides' OOF AUC improves in at
least 3 of the 4 years 2023-2026 AND P0's Sharpe on 2023-2026 improves.

    OMP_NUM_THREADS=6 PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/03_options_lagged_refit.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load("wf", "01_walkforward_oof.py")
R = _load("rp", "02_regime_replay.py")
OUT_SCORES = W.OUT_DIR / "oof_scores_options_lagged.parquet"


def main() -> int:
    manifest = json.loads(W.MANIFEST.read_text())
    feats_all = manifest["feature_columns"]
    opt = [f for f in feats_all if f.startswith("spyopt")]
    feats = [f for f in feats_all if not W.excluded(f)] + opt
    labels = [v[0] for v in W.SIDES.values()] + [v[1] for v in W.SIDES.values()]
    df = pd.read_parquet(W.MATRIX, columns=["timestamp", "bar_date"] + labels + feats)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    dates = pd.to_datetime(df["bar_date"]).to_numpy()
    # previous session's option values: one value per day (verified constant within day), shifted one session
    daily = df.groupby("bar_date")[opt].first().shift(1)
    lagged = daily.reindex(df["bar_date"]).to_numpy(np.float32)
    df[opt] = lagged
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    out = pd.DataFrame({"timestamp": df["timestamp"], "score_long": np.nan, "score_short": np.nan, "fold": -1})
    sessions = np.unique(dates)
    for k in range(len(W.FOLD_STARTS) - 1):
        lo, hi = W.FOLD_STARTS[k], W.FOLD_STARTS[k + 1]
        te = ((df["timestamp"] >= lo) & (df["timestamp"] < hi)).to_numpy()
        si = np.searchsorted(sessions, dates[te].min())
        tr = dates < sessions[max(0, si - W.EMBARGO_SESSIONS)]
        for side, (lab, mag, seed, best_it) in W.SIDES.items():
            y = df[lab].to_numpy()
            m = W.fit_rank(X[tr], W.graded(y[tr], df[mag].to_numpy()[tr]), dates[tr], seed, best_it + 1)
            out.loc[te, f"score_{side}"] = m.predict(X[te])
        out.loc[te, "fold"] = k
        print(f"fold {k} done", flush=True)
    out = out[out["fold"] >= 0]
    out.to_parquet(OUT_SCORES)

    base = pd.read_parquet(W.OUT_DIR / "oof_scores.parquet")
    lab = df[["timestamp", "long_swing_label", "short_swing_label"]]
    res = {"auc": {}, "replay_2023_2026": {}}
    for name, sc in (("no_options", base), ("options_prev_day", out)):
        sc = sc.copy()
        sc["timestamp"] = pd.to_datetime(sc["timestamp"], utc=True)
        m = sc.merge(lab, on="timestamp")
        res["auc"][name] = {int(y): {side: float(roc_auc_score(g[f"{side}_swing_label"], g[f"score_{side}"]))
                                     for side in ("long", "short")}
                            for y, g in m.groupby(m["timestamp"].dt.year)}
        bars = R.load_bars()
        ctx = R.session_context(bars)
        f = R.build_frame(sc[["timestamp", "score_long", "score_short"]], bars, ctx, percentile=True)
        f = f[f["session"] >= pd.Timestamp("2023-01-01")].dropna(subset=["pct_long", "pct_short"]).reset_index(drop=True)
        sessions_ = pd.unique(f["session"])
        votes = R.prior_votes(pd.Index(sessions_))
        t = R.replay(f, "P0", dict(zip(sessions_, votes.to_numpy())), np.ones(len(f)), np.zeros(len(f), bool))
        res["replay_2023_2026"][name] = R.summarize(t, sessions_)
    yrs = [2023, 2024, 2025, 2026]
    better = {side: sum(res["auc"]["options_prev_day"][y][side] > res["auc"]["no_options"][y][side] for y in yrs) for side in ("long", "short")}
    res["years_auc_better"] = better
    res["HELPS"] = bool(all(v >= 3 for v in better.values()) and
                        res["replay_2023_2026"]["options_prev_day"]["sharpe"] > res["replay_2023_2026"]["no_options"]["sharpe"])
    (HERE / "out" / "03_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
