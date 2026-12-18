"""Import a downloaded results_<unit>.tar from the retrain notebook.

    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.import_results ~/Downloads/results_spy_daytrader.tar

Extracts into Data/research/retrain_results/<unit>/<imported_at>/ (never over an earlier import),
refuses a result whose config hash differs from this repo's unit config (the run used other parameters),
and prints the headline table. Nothing is deployed: deployment goes through the module's own import,
parity check and replay.
"""
from __future__ import annotations

import argparse
import importlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from strategies.model_training.retrain.common import config_hash
from strategies.model_training.retrain.units import by_name

REPO = Path(__file__).resolve().parents[3]
DEST = REPO / "Data" / "research" / "retrain_results"


def _safe_members(tf: tarfile.TarFile, root: Path):
    for m in tf.getmembers():
        target = (root / m.name).resolve()
        if not str(target).startswith(str(root.resolve())) or m.issym() or m.islnk():
            raise RuntimeError(f"refusing unsafe tar member {m.name!r}")
        yield m


def import_tar(tar_path: Path, dest_root: Path = DEST, *, allow_config_mismatch: bool = False) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmp = dest_root / f"_incoming_{stamp}"
    tmp.mkdir(parents=True, exist_ok=False)
    with tarfile.open(tar_path) as tf:
        tf.extractall(tmp, members=list(_safe_members(tf, tmp)))
    roots = [p for p in tmp.iterdir() if p.is_dir()]
    if len(roots) != 1 or not (roots[0] / "results.json").exists():
        raise RuntimeError(f"{tar_path} is not a unit results tar (no <unit>/results.json)")
    res = json.loads((roots[0] / "results.json").read_text())
    unit = res["unit"]
    mod = importlib.import_module(by_name(unit)["module"])
    local = config_hash(mod.CONFIG)
    if res["config_hash"] != local and not allow_config_mismatch:
        raise RuntimeError(f"{unit}: results were trained with config {res['config_hash']}, this repo's is {local}")
    if res.get("smoke", {}).get("max_folds") or res.get("smoke", {}).get("n_trees_override"):
        print(f"WARNING: smoke-test run {res['smoke']}; not a result")
    final = dest_root / unit / stamp
    if unit == "meta_ranker":
        from signals.meta_context.meta_ranker.compatibility import check_import
        check = check_import(roots[0], res["variants"])
        with (roots[0] / "quality_preflight.json").open("x") as stream:
            json.dump(check, stream, indent=2)
        if check["incompatible"]:
            print(f"WARNING: raw Meta quality floor incompatible with {check['incompatible']}. "
                  "Preserving research results. Review quality_preflight.json before model replacement.")
    final.parent.mkdir(parents=True, exist_ok=True)
    roots[0].rename(final)
    tmp.rmdir()
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tar", type=Path)
    ap.add_argument("--allow-config-mismatch", action="store_true")
    args = ap.parse_args()
    path = import_tar(args.tar, allow_config_mismatch=args.allow_config_mismatch)
    res = json.loads((path / "results.json").read_text())
    print(f"imported {res['unit']} -> {path}")
    if res.get("headline"):
        print(pd.DataFrame(res["headline"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
