"""Config guards for every retrain unit (research/retrain_mishap_checklist_2026-12-01.md)."""
import importlib
import json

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


def test_units_use_the_current_context_block():
    """2026-12-14: context-block@2 (history from 2017, votes from the training regime panel); 2026-12-15:
    @3 (identity sectors: no blank 2020 sector run). A unit that still names an older block would ship
    arm X with a gap a later block removed."""
    from signals.group_state.feature_block import BLOCK_VERSION, MARKET_FILE, REPO
    from strategies.momentum_expansion.ablation.build_1h_clock import VERSION as MATRIX_VERSION

    for name in ("spy_daytrader", "spy_levels"):
        block = MODULES[name].CONFIG["context_block"]
        assert block["version"] == BLOCK_VERSION, name
        assert REPO / block["file"] == MARKET_FILE, name
    assert MODULES["swing_30m"].CONFIG["context_block"] == BLOCK_VERSION
    assert MATRIX_VERSION == "momentum-htf-1h@3"
    for name in ("momentum_htf_1h", "meta_ranker"):
        assert MODULES[name].CONFIG["matrix_version"] == MATRIX_VERSION, name


def test_meta_trains_on_the_backfilled_regime_panel():
    from signals.market_regime.training_panel import OUT, REPO

    cfg = MODULES["meta_ranker"].CONFIG
    assert REPO / cfg["regime_panel"] == OUT
    assert "shared/market_regime" not in cfg["regime_panel"]          # the live panel starts mid-2021


def test_meta_never_uses_news_theme_or_forward_columns():
    from strategies.model_training.retrain.meta import OWN_FEATURES, STACK_FEATURES

    from strategies.model_training.retrain.meta import DAY_EXCLUDE, DAY_EXCLUDE_SUFFIX

    banned = ("theme", "news", "fg_", "fwd_", "trend_persistence", "membership")
    assert not [f for f in OWN_FEATURES + STACK_FEATURES if any(b in f for b in banned)]
    assert {"treasury_10y", "credit_risk_ratio"} <= DAY_EXCLUDE and "_stale_days" in DAY_EXCLUDE_SUFFIX


def test_kit_manifest_keeps_its_history_and_other_units(tmp_path, monkeypatch):
    """A partial kit build used to rewrite kit_manifest.json from scratch (update log and other units lost)."""
    import json

    from strategies.model_training.retrain import kit

    monkeypatch.setattr(kit, "UNITS", [])                  # no bundle export: manifest logic only
    (tmp_path / "kit_manifest.json").write_text(json.dumps({
        "units": {"swing_30m": {"config_hash": "abc"}}, "config_hashes": {"swing_30m": "abc"},
        "updates": [{"at_utc": "2026-12-10T00:00:00+00:00", "unit": "meta_ranker", "change": "@3"}],
        "notes": ["keep me"]}))
    m = kit.build(out=tmp_path, note="backfill")
    assert m["units"] == {"swing_30m": {"config_hash": "abc"}} and m["config_hashes"] == {"swing_30m": "abc"}
    assert [u["change"] for u in m["updates"]] == ["@3", "backfill"] and m["notes"] == ["keep me"]
    assert json.loads((tmp_path / "kit_manifest.json").read_text())["updates"][-1]["change"] == "backfill"


TRAINED = ("spy_daytrader", "swing_30m", "momentum_htf_1h", "meta_ranker")   # spy_levels: pre-registered recipe


@pytest.mark.parametrize("name", TRAINED)
def test_trained_units_early_stop_and_screen_features(name):
    """Retrain audit 2026-12-14: no inherited tree counts; label-free hygiene decided at export."""
    from strategies.model_training.retrain.common import HYGIENE_RULE

    cfg = MODULES[name].CONFIG
    es = cfg["early_stopping"]
    assert "n_trees" not in cfg                     # a leftover count would read as if it were used
    assert 0 < es["inner_share"] < 0.5 and es["rounds"] >= 20 and es["max_trees"] >= 500
    assert {k: cfg["hygiene"][k] for k in HYGIENE_RULE} == HYGIENE_RULE


def test_swing30_uses_the_sip_matrix_and_drops_the_placeholders():
    """@5 (2026-12-18): the gap-fixed pipeline rebuilt on SIP bars; replay prices from the same SIP store."""
    cfg = MODULES["swing_30m"].CONFIG
    assert cfg["source"] == "Data/research/swing_30m_sip_20261218"
    assert cfg["raw_30m_dir"] == "Data/research/bars_30m_sip_split"
    assert set(cfg["hygiene"]["always_drop"]) == {"sector_id", "market_cap_bucket"}


def test_swing30_export_refuses_a_matrix_from_another_bar_store(tmp_path):
    """Features (matrix) and replay prices (raw bars) must come from the same 30m store."""
    cfg = dict(MODULES["swing_30m"].CONFIG)
    src = tmp_path / cfg["source"]
    src.mkdir(parents=True)
    (src / "manifest.json").write_text(json.dumps({"raw_30m_dir": "strategies/multi_ticker_swing/data/raw/30m"}))
    with pytest.raises(RuntimeError, match="same bars"):
        MODULES["swing_30m"].export_bundle(tmp_path, tmp_path / "bundle", cfg=cfg)
