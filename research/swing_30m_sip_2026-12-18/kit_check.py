"""Pre-upload kit check: every unit's bundle config hash matches the kit's code, and the notebook will run it.

    .venv/bin/python -I research/swing_30m_sip_2026-12-18/kit_check.py Data/retrain_kit/cynolycus_retrain
"""
import importlib
import json
import sys
from pathlib import Path

KIT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(KIT / "code"))
from strategies.model_training.retrain.common import config_hash  # noqa: E402
from strategies.model_training.retrain.runner import status_table  # noqa: E402
from strategies.model_training.retrain.units import UNITS  # noqa: E402

ok = True
for r in status_table(KIT, [u["name"] for u in UNITS]):
    print(r)
    ok &= r["state"] == "will run"
for u in UNITS:
    cfg = importlib.import_module(u["module"]).CONFIG
    m = json.loads((KIT / "bundles" / u["name"] / "bundle_manifest.json").read_text())
    same = config_hash(cfg) == m["config_hash"]
    ok &= same
    print(f'{u["name"]:16s} {cfg["version"]:28s} code={config_hash(cfg)} bundle={m["config_hash"]} match={same}')
print("results/ present (old checkpoints):", (KIT / "results").exists())
print("KIT OK" if ok else "KIT NOT READY")
sys.exit(0 if ok else 1)
