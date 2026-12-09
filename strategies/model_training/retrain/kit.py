"""Build the folder to upload to Google Drive for the unified retrain notebook.

    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit            # all ready units
    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit --units spy_daytrader

Writes Data/retrain_kit/cynolycus_retrain/ :
    retrain_all.ipynb   the notebook (open it in Colab from Drive)
    code/               copies of this package, training_report.py and core/shared_plotting
    bundles/<unit>/     each unit's data, from the unit's export_bundle()
    kit_manifest.json   git commit, sha256 of every code file, each unit's config hash
Upload the whole `cynolycus_retrain` folder to `MyDrive/` (keep the name). Re-running the kit
overwrites code/ and the notebook but keeps any results/ already on Drive (they live only there).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from strategies.model_training.retrain.common import config_hash, write_json
from strategies.model_training.retrain.units import UNITS

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "Data" / "retrain_kit" / "cynolycus_retrain"
CODE_FILES = [
    "strategies/__init__.py",
    "strategies/model_training/training_report.py",
    "strategies/model_training/retrain/__init__.py",
    "strategies/model_training/retrain/common.py",
    "strategies/model_training/retrain/units.py",
    "strategies/model_training/retrain/runner.py",
    "strategies/model_training/retrain/spy.py",
    "strategies/model_training/retrain/xsec.py",
    "strategies/model_training/retrain/momentum_htf.py",
    "strategies/model_training/retrain/meta.py",
    "strategies/model_training/retrain/swing30.py",
    "core/shared_plotting/__init__.py",
    "core/shared_plotting/candles.py",
    "core/shared_plotting/figures.py",
    "core/shared_plotting/theme.py",
    "core/shared_plotting/time_axis.py",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build(units: list[str] | None = None, out: Path = OUT, *, reexport: bool = False) -> dict:
    from strategies.model_training.retrain.build_notebook import build_notebook

    out.mkdir(parents=True, exist_ok=True)
    code = out / "code"
    if code.exists():
        shutil.rmtree(code)
    hashes = {}
    for rel in CODE_FILES:
        src = REPO / rel
        dst = code / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[rel] = _sha(src)
    (code / "core" / "__init__.py").write_text("")          # the repo's core/__init__ is not needed in Colab
    ready = [u for u in UNITS if u["status"] == "ready" and (not units or u["name"] in units)]
    bundles = {}
    for u in ready:
        mod = importlib.import_module(u["module"])
        bdir = out / "bundles" / u["name"]
        mpath = bdir / "bundle_manifest.json"
        fresh = (mpath.exists() and json.loads(mpath.read_text()).get("config_hash") == config_hash(mod.CONFIG)
                 and not reexport)
        if fresh:
            print(f"{u['name']}: bundle already exported for this config, reused (pass --reexport to rebuild)")
        else:
            mod.export_bundle(REPO, bdir)
        b = json.loads(mpath.read_text())
        bundles[u["name"]] = {"config_hash": b["config_hash"], "rows": b.get("rows"),
                              "features": len(b.get("features", [])), "span": b.get("span"),
                              "size_mb": round(sum(f.stat().st_size for f in bdir.glob("*") if f.is_file()) / 1e6)}
    build_notebook(out / "retrain_all.ipynb")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--"] + CODE_FILES, cwd=REPO,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "unknown", True
    manifest = {"built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
                "code_uncommitted_changes": dirty, "code_sha256": hashes,
                "units": bundles,
                "config_hashes": {u["name"]: config_hash(importlib.import_module(u["module"]).CONFIG) for u in ready}}
    write_json(out / "kit_manifest.json", manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--reexport", action="store_true", help="re-export bundles even when their config hash matches")
    args = ap.parse_args()
    m = build(args.units, args.out, reexport=args.reexport)
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 1e6
    print(json.dumps(m, indent=1))
    print(f"\nKit ready: {args.out} ({size:.0f} MB). Upload the folder to MyDrive/ and open retrain_all.ipynb in Colab.")


if __name__ == "__main__":
    main()
