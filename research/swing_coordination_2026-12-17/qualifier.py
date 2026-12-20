"""Closing-clock qualifier feasibility on the previously inspected pre-seal sample."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "swing_verification_2026-12-16"))
from refit import RUN, fit

fit.OUT = RUN / "1"
import judge

FEATURES = ["base_m_pct", "base_p_pct", "adv20_lag", "daily_atr_pct",
            "rs_spy_5", "ctx_mkt_regime_votes", "ctx_stk_above_sma20"]


def run():
    d, close, days, positions, entities = judge.panel()
    scores = judge.scores(d, ["M", "P", "Q"])
    targets = pd.concat([
        pd.read_parquet(f, columns=judge.KEY + ["session", "exit_session_20", "features_asof"],
                        filters=[("session", ">=", "2019-07-01")])
        for f in sorted(fit.OUT.glob("matrix_*.parquet"))
    ], ignore_index=True)
    assert targets[judge.KEY].equals(d[judge.KEY])
    assert (targets.features_asof <= d.timestamp).all()
    assert d.session.max() < "2026-05-15"
    features = d[FEATURES[2:]].assign(
        base_m_pct=judge.rank(scores["M"]).ravel(),
        base_p_pct=judge.rank(scores["P"]).ravel(),
    ).loc[:, FEATURES].astype("float32")
    predicted = np.full(len(d), np.nan, dtype="float32")
    fold_starts = fit.meta.CONFIG["folds"]["starts"]
    for start, end in zip(fold_starts, fold_starts[1:] + [judge.END]):
        boundary = np.searchsorted(days, start)
        embargo = days[boundary - 21]
        train = (d.session.lt(embargo) & targets.exit_session_20.lt(start)
                 & d.fret_20.notna() & d.entry_px.gt(0))
        test = d.session.ge(start) & d.session.lt(end)
        assert not (train & test).any()
        # Pre-set depth, tree count and seed. No search on any evaluation date.
        model = XGBRegressor(device="cpu", n_jobs=4, tree_method="hist", n_estimators=64,
                             max_depth=3, learning_rate=.05, random_state=20261217)
        model.fit(features[train], d.loc[train, "fret_20"] - .002)
        predicted[test] = model.predict(features[test])
        print("fold", start, end, "train rows", int(train.sum()),
              "last train label", targets.loc[train,"exit_session_20"].max(),
              "scored", int(test.sum()), flush=True)

    arms = {"blend": judge.rank(scores["M"]) + judge.rank(scores["P"]),
            "quality": scores["Q"], "qualifier": predicted.reshape(-1, judge.N)}
    for start, end in ((judge.START, judge.CUT), (judge.CUT, judge.END)):
        ix = np.flatnonzero((days >= start) & (positions + 20 < close.index.searchsorted(end)))
        assert len(ix)
        print("period", start, days[ix[-1]], len(ix), flush=True)
        outcome = judge.outcomes(d, close, positions, entities, ix)
        for pool in ("all", "liq"):
            local = np.arange(len(ix))[:, None]
            mask = judge.pools(d)[pool][ix] if pool == "liq" else np.ones_like(outcome[:,:,0], bool)
            results = {}
            for key, score in arms.items():
                assert np.isfinite(score[ix]).all()
                selected = judge.top(np.where(mask, score[ix], -np.inf), 10)
                assert mask[local, selected].all()
                results[key] = outcome[local, selected].mean(1)
            for key, result in results.items():
                diff = judge.paired(result[:,0] - results["blend"][:,0])
                print(pool, key, "net%, hit20%, early loss%",
                      np.round(100 * result.mean(0)[:3], 4),
                      "paired delta, low, high, MDE pp", np.round(100*np.array(diff),4), flush=True)


if __name__ == "__main__":
    run()
