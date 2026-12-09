"""Is the SPY pivot label's skill mechanical? Same label code on a random walk vs on SPY.

Pre-registered 2026-12-01 before the result. While building the retrain notebook, label (b)'s model
showed a mean within-day rank IC of 0.25, and a check showed why: ranking bars WITHIN a day compares each
bar with that day's whole path, which includes the future. A causal "price vs today's open" feature has
within-day IC -0.43 on a pure random walk (-0.48 on SPY) but pooled IC +0.02 (+0.035 on SPY). The pivot
label may have the same problem in another form: a bar that price just fell into is, on ANY path, likely
to become a fractal low, so a model can "find swing lows" (AUC 0.77 walk-forward) with no tradable edge,
which is exactly what the replay shows (-1.34 bp/trade).

Test: SPY-like random walk (10-minute bars built from 1-minute Gaussian steps with SPY's median
1-minute volatility, RTH sessions of 39 bars, volume i.i.d.), labelled with the SAME code
(custom_indicators.add_fractal_pivots + label_generations.add_atr_pivot_swing_labels, live parameters).
Features: one small CAUSAL set for both (returns over 1-12 bars, distance from rolling highs/lows over
3-24 bars, close position in the candle, range/ATR), an XGBoost classifier trained on the first 70% of
sessions and scored on the last 30%. Same pipeline on real SPY with the matrix's long_swing_label.

Read (fixed now): if the random walk's AUC is within 0.05 of SPY's, the pivot label's skill is mostly
mechanical (shape of the path, not a forecast) and label (a) should be judged only on its trading replay,
never on AUC. If SPY clearly exceeds the walk (> 0.05), the excess is the part worth trading.

    OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/05_pivot_label_random_walk.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from strategies.model_training.training_report import auc  # noqa: E402

BUNDLE = REPO / "Data/retrain_kit/cynolycus_retrain/bundles/spy_daytrader/spy_matrix.parquet"
OUT = Path(__file__).resolve().parent / "out"
SEED = 20261201
SESSIONS, BARS, STEPS = 1300, 39, 10


def causal_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f = {}
    for k in (1, 2, 3, 6, 12):
        f[f"ret_{k}"] = (c / c.shift(k) - 1) / (atr / c)
    for w in (3, 6, 12, 24):
        f[f"from_high_{w}"] = (c - h.rolling(w).max()) / atr
        f[f"from_low_{w}"] = (c - l.rolling(w).min()) / atr
        f[f"is_low_{w}"] = (l <= l.rolling(w).min()).astype(float)
    f["close_pos"] = (c - l) / (h - l).replace(0, np.nan)
    f["range_atr"] = (h - l) / atr
    f["body_atr"] = (c - o) / atr
    return pd.DataFrame(f, index=df.index)


def label(df: pd.DataFrame) -> pd.Series:
    from strategies.spy_intraday.Features.feature_sets.custom_indicators import add_fractal_pivots
    from strategies.spy_intraday.Features.label_generations import add_atr_pivot_swing_labels

    d = add_fractal_pivots(df.copy())
    d = add_atr_pivot_swing_labels(d)
    return d["long_swing_label"].astype(float)


def random_walk(sigma_1m: float, price: float, rng) -> pd.DataFrame:
    steps = rng.normal(scale=sigma_1m, size=(SESSIONS, BARS, STEPS))
    gap = rng.normal(scale=sigma_1m * 6, size=(SESSIONS, 1, 1))           # overnight move
    lp = np.log(price) + np.cumsum((steps + np.pad(gap, ((0, 0), (0, BARS - 1), (0, STEPS - 1)))).reshape(-1))
    path = np.exp(lp).reshape(SESSIONS * BARS, STEPS)
    prev = np.r_[price, path[:-1, -1]]
    o = prev
    return pd.DataFrame({"open": o, "high": np.maximum(path.max(1), o), "low": np.minimum(path.min(1), o),
                         "close": path[:, -1], "volume": rng.lognormal(10, 0.5, len(o)),
                         "session": np.repeat(np.arange(SESSIONS), BARS)})


def fit_auc(X: pd.DataFrame, y: pd.Series, session: np.ndarray) -> dict:
    ok = (X.notna().all(axis=1) & y.notna()).to_numpy()
    X, y, session = X[ok], y[ok], session[ok]
    u = np.unique(session)
    cut = u[int(len(u) * 0.7)]
    tr, te = session < cut, session >= cut
    m = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85,
                          colsample_bytree=0.85, n_jobs=2, random_state=SEED, verbosity=0)
    m.fit(X[tr], y[tr])
    s = m.predict_proba(X[te])[:, 1]
    yt = y[te].to_numpy()
    top = s >= np.quantile(s, 0.85)
    return {"rows_test": int(te.sum()), "base_rate": float(yt.mean()), "auc": float(auc(yt, s)),
            "precision_top15": float(yt[top].mean())}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    spy = pd.read_parquet(BUNDLE, columns=["bar_date", "raw_open", "raw_high", "raw_low", "raw_close",
                                           "long_swing_label"])
    spy = spy.rename(columns={"raw_open": "open", "raw_high": "high", "raw_low": "low", "raw_close": "close"})
    lr = np.log(spy["close"]).diff()
    same = spy["bar_date"].eq(spy["bar_date"].shift())
    sigma_1m = float(lr[same].std() / np.sqrt(STEPS))
    res = {"sigma_1m": sigma_1m}
    res["spy"] = fit_auc(causal_features(spy), spy["long_swing_label"].astype(float),
                         pd.factorize(spy["bar_date"])[0])
    rng = np.random.default_rng(SEED)
    walks = []
    for k in range(2):
        rw = random_walk(sigma_1m, float(spy["close"].iloc[0]), rng)
        y = label(rw)
        walks.append(fit_auc(causal_features(rw), y, rw["session"].to_numpy()))
    res["random_walk"] = walks
    res["auc_gap_spy_minus_walk"] = res["spy"]["auc"] - float(np.mean([w["auc"] for w in walks]))
    (OUT / "05_pivot_label_random_walk.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
