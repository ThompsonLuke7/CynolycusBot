"""Guards for the spy_levels unit (research/level_scope_2026-12-09/08_ml_preregistration.md)."""
import numpy as np
import pandas as pd

from strategies.model_training.retrain import levels


def test_threshold_uses_only_earlier_folds():
    oof = pd.DataFrame({"fold": [0] * 5 + [1] * 5 + [2] * 5,
                        "pred": [0.1, 0.2, 0.3, 0.4, 0.5] + [0.9] * 5 + [0.0] * 5})
    th = levels.thresholds(oof, 0.8)
    assert 0 not in th                                   # the first fold has no earlier folds: skill only
    assert th[1] == oof.loc[oof.fold == 0, "pred"].quantile(0.8)
    assert th[2] == oof.loc[oof.fold < 2, "pred"].quantile(0.8)
    # a change in a LATER fold's predictions never moves an earlier fold's threshold
    later = oof.copy()
    later.loc[later.fold == 2, "pred"] = 1.0
    assert levels.thresholds(later, 0.8)[2] == th[2]


def test_features_exclude_identity_and_outcome_columns():
    feats = set(levels.BASE_FEATURES + levels.MARKET_FEATURES)
    assert not feats & levels.NEVER
    assert {f"kind_{k}" for k in levels.KINDS} <= feats
    assert "real" not in feats and "copy" not in feats


def test_holdout_is_the_last_fold_and_after_selection_end():
    cfg = levels.CONFIG
    starts = pd.to_datetime(cfg["folds"]["starts"])
    assert starts[-1] == pd.Timestamp(cfg["selection_end"])
    assert (starts[:-1] < pd.Timestamp(cfg["selection_end"])).all()
    assert cfg["folds"]["embargo_sessions"] >= 1
    assert pd.Timestamp(cfg["folds"]["end"]) <= pd.Timestamp("2026-10-01")       # sealed window starts in October


def test_verdict_follows_the_frozen_rules():
    pos = {"lo": 0.01, "hi": 0.05}
    assert levels.verdict(pos, {"lo": 0.005, "hi": 0.03}, 0.02, 0.03).startswith("Works: levels")
    assert levels.verdict(pos, {"lo": -0.01, "hi": 0.02}, 0.02, 0.03).startswith("Works as context only")
    assert levels.verdict({"lo": -0.05, "hi": 0.02}, {"lo": -0.1, "hi": 0.1}, -0.01, 0.03) == "Doesn't work"
    assert levels.verdict({"lo": -0.01, "hi": 0.06}, {"lo": -0.1, "hi": 0.1}, 0.01, 0.03) == "Can't tell yet"
    # positive development but a negative holdout is not "Works"
    assert not levels.verdict(pos, {"lo": 0.005, "hi": 0.03}, -0.01, 0.03).startswith("Works: levels")


def test_auc_matches_a_direct_count():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    pos, neg = p[y == 1], p[y == 0]
    direct = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    assert abs(levels.auc(y, p) - direct) < 1e-12
