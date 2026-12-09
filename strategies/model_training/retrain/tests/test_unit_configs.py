"""Config guards for every retrain unit (research/retrain_mishap_checklist_2026-12-01.md)."""
import importlib

import pandas as pd
import pytest

from strategies.model_training.retrain.units import UNITS

MODULES = {u["name"]: importlib.import_module(u["module"]) for u in UNITS}


def test_every_unit_is_ready_and_has_config_export_and_run():
    for name, mod in MODULES.items():
        assert {"unit", "version", "labels", "folds", "data_end", "arms"} <= set(mod.CONFIG), name
        assert callable(mod.export_bundle) and callable(mod.run), name


@pytest.mark.parametrize("name", [u["name"] for u in UNITS])
def test_folds_stop_at_or_before_the_sealed_window(name):
    cfg = MODULES[name].CONFIG
    assert pd.Timestamp(cfg["folds"]["end"]) <= pd.Timestamp(cfg["data_end"])
    assert pd.Timestamp(cfg["selection_end"]) < pd.Timestamp(cfg["folds"]["end"])


def test_embargo_covers_the_label_horizon():
    for name in ("momentum_htf_1h", "meta_ranker"):
        cfg = MODULES[name].CONFIG
        longest = max(v.get("hold_sessions", 0) for v in cfg["labels"].values())
        assert cfg["folds"]["embargo_sessions"] > longest, name
    s30 = MODULES["swing_30m"].CONFIG
    assert s30["folds"]["embargo_sessions"] * 13 > s30["hold_bars"]            # 13 bars per session
    assert MODULES["spy_daytrader"].CONFIG["folds"]["embargo_sessions"] >= 1  # 40-minute label, same session


def test_momentum_htf_meta_respect_the_stage3_sealed_test():
    from strategies.momentum_expansion.ablation.export_stage2 import FINAL_TEST_START

    for name in ("momentum_htf_1h", "meta_ranker"):
        assert pd.Timestamp(MODULES[name].CONFIG["data_end"]) <= pd.Timestamp(FINAL_TEST_START), name


def test_context_columns_match_the_shared_table():
    from signals.group_state.feature_block import MARKET_FEATURES, STOCK_FEATURES

    from strategies.model_training.retrain.momentum_htf import CONTEXT_FEATURES

    assert CONTEXT_FEATURES == STOCK_FEATURES + MARKET_FEATURES
    assert MODULES["spy_daytrader"].CONFIG["arms"]["X"] == ["ctx_mkt_breadth20", "ctx_mkt_sectors_weak",
                                                            "ctx_mkt_sectors_breakdown", "ctx_mkt_regime_votes"]
    for name in ("swing_30m", "momentum_htf_1h", "meta_ranker"):
        assert MODULES[name].CONFIG["arms"]["X"] == CONTEXT_FEATURES, name


def test_meta_never_uses_news_theme_or_forward_columns():
    from strategies.model_training.retrain.meta import OWN_FEATURES, STACK_FEATURES

    from strategies.model_training.retrain.meta import DAY_EXCLUDE, DAY_EXCLUDE_SUFFIX

    banned = ("theme", "news", "fg_", "fwd_", "trend_persistence", "membership")
    assert not [f for f in OWN_FEATURES + STACK_FEATURES if any(b in f for b in banned)]
    assert {"treasury_10y", "credit_risk_ratio"} <= DAY_EXCLUDE and "_stale_days" in DAY_EXCLUDE_SUFFIX
