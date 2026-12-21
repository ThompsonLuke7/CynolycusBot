"""Runner: a unit that already finished is never trained again (Colab credits, 2026-12-21)."""
import json

from strategies.model_training.retrain import runner


def _kit(tmp_path, index_entry, bundle_hash="abc", tar=True):
    kit = tmp_path / "kit"
    (kit / "bundles" / "spy_daytrader").mkdir(parents=True)
    (kit / "bundles" / "spy_daytrader" / "bundle_manifest.json").write_text(json.dumps({"config_hash": bundle_hash}))
    (kit / "bundles" / "swing_30m").mkdir(parents=True)
    (kit / "bundles" / "swing_30m" / "bundle_manifest.json").write_text(json.dumps({"config_hash": "s"}))
    (kit / "results").mkdir()
    if tar:
        (kit / "results" / "results_spy_daytrader.tar").write_bytes(b"x")
    (kit / "results" / "index.json").write_text(json.dumps({"units": {"spy_daytrader": index_entry}}))
    return kit


DONE = {"last_status": "done", "config_hash": "abc", "tar": "results_spy_daytrader.tar", "headline": [1]}


def _state(kit, unit, enabled=("spy_daytrader", "swing_30m")):
    return next(r["state"] for r in runner.status_table(kit, list(enabled)) if r["unit"] == unit)


def test_done_unit_is_kept_even_when_enabled(tmp_path):
    kit = _kit(tmp_path, DONE)
    assert _state(kit, "spy_daytrader").startswith("done already")
    assert _state(kit, "swing_30m") == "will run"
    assert _state(kit, "spy_daytrader", enabled=()).startswith("done already")   # not clobbered to "skip"


def test_done_unit_reruns_when_recipe_changed_or_tar_missing(tmp_path):
    assert _state(_kit(tmp_path / "a", DONE, bundle_hash="new"), "spy_daytrader") == "will run"
    assert _state(_kit(tmp_path / "b", DONE, tar=False), "spy_daytrader") == "will run"
    assert _state(_kit(tmp_path / "c", {**DONE, "last_status": "FAILED: x"}), "spy_daytrader") == "will run"


def test_run_all_leaves_a_done_units_entry_alone(tmp_path):
    kit = _kit(tmp_path, DONE)
    index = runner.run_all(kit, enabled=["spy_daytrader"], log=lambda *_: None)
    assert index["units"]["spy_daytrader"] == DONE
    on_disk = json.loads((kit / "results" / "index.json").read_text())
    assert on_disk["units"]["spy_daytrader"] == DONE
