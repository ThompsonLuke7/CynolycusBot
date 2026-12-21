"""Run every enabled, ready unit in order; pack one results tar per unit and an index for download.

Layout on Drive (the uploaded kit):
    cynolycus_retrain/
      code/                       this package + training_report + core/shared_plotting (copied by kit.py)
      bundles/<unit>/             each unit's data + bundle_manifest.json
      results/<unit>/             working dir: checkpoints (per fold, resumable), reports, replays, models
      results/results_<unit>.tar  what to download
      results/index.json          every unit's status and headline numbers

A unit already done (index says done, same config hash as its bundle, its tar on Drive) is never trained
again, whatever the settings list: delete results/results_<unit>.tar to train it again.
"""
from __future__ import annotations

import gc
import importlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from strategies.model_training.retrain.common import pack, write_json
from strategies.model_training.retrain.units import UNITS


def _load_index(kit: Path) -> dict:
    p = Path(kit) / "results" / "index.json"
    return json.loads(p.read_text()) if p.exists() else {"units": {}}


def done_tar(kit: Path, index: dict, unit: str) -> str | None:
    """The unit's results tar when it already finished with the recipe its bundle was built for."""
    e = index.get("units", {}).get(unit) or {}
    if e.get("last_status") != "done" or not e.get("tar"):
        return None
    try:
        want = json.loads((Path(kit) / "bundles" / unit / "bundle_manifest.json").read_text())["config_hash"]
    except (OSError, ValueError, KeyError):
        return None
    return e["tar"] if e.get("config_hash") == want and (Path(kit) / "results" / e["tar"]).is_file() else None


def status_table(kit: Path, enabled: list[str]) -> list[dict]:
    rows = []
    index = _load_index(kit)
    for u in sorted(UNITS, key=lambda x: x["order"]):
        bundle = kit / "bundles" / u["name"]
        has_bundle = (bundle / "bundle_manifest.json").exists()
        tar = done_tar(kit, index, u["name"])
        if u["status"] != "ready":
            state = f"skip ({u['status']}): {u.get('reason', '')}"
        elif tar:
            state = f"done already ({tar}), not trained again"
        elif u["name"] not in enabled:
            state = "skip (not enabled in settings)"
        elif not has_bundle:
            state = f"skip: no bundle at {bundle}"
        else:
            state = "will run"
        rows.append({"order": u["order"], "unit": u["name"], "state": state})
    return rows


def run_all(kit: Path, *, enabled: list[str], device: str = "cpu", hp_search: bool = False,
            n_examples: int = 2, log=print) -> dict:
    kit = Path(kit)
    results_root = kit / "results"
    index_path = results_root / "index.json"
    index = _load_index(kit)
    for row in status_table(kit, enabled):
        log(f"[{row['order']}] {row['unit']}: {row['state']}")
        if row["state"].startswith("done already"):
            continue                      # keep its index entry (status, headline, tar) as it is
        if row["state"] != "will run":
            index["units"].setdefault(row["unit"], {})["last_status"] = row["state"]
            continue
        u = next(x for x in UNITS if x["name"] == row["unit"])
        mod = importlib.import_module(u["module"])
        out = results_root / u["name"]
        t0 = time.time()
        try:
            res = mod.run(kit / "bundles" / u["name"], out, device=device, hp_search=hp_search,
                          n_examples=n_examples, log=log)
            tar = pack(out, results_root / f"results_{u['name']}.tar")
            index["units"][u["name"]] = {"last_status": "done", "finished_utc": datetime.now(timezone.utc).isoformat(),
                                         "seconds": round(time.time() - t0, 1), "config_hash": res["config_hash"],
                                         "tar": tar.name, "headline": res.get("headline")}
            log(f"{u['name']}: done in {time.time() - t0:.0f}s -> download {tar}")
        except Exception as exc:  # noqa: BLE001 - one unit failing must not hide the others' results
            index["units"][u["name"]] = {"last_status": f"FAILED: {exc}", "traceback": traceback.format_exc()[-4000:]}
            log(f"{u['name']}: FAILED: {exc}")
        write_json(index_path, index)
        gc.collect()                      # each unit's feature array is several GB; free it before the next
    write_json(index_path, index)
    return index
