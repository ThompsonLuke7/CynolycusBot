"""Meta @3 bundle vs the archived @2 bundle: only the two earnings day counts should be gone.

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/compare_meta_bundles.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEW = Path("Data/retrain_kit/cynolycus_retrain/bundles/meta_ranker")
OLD = Path("Data/retrain_kit/_archive/meta_ranker_v2_20261203")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {"files": {}}
    for f in sorted(OLD.glob("meta_20*.parquet")):
        a, b = pd.read_parquet(f), pd.read_parquet(NEW / f.name)
        gone, added = sorted(set(a.columns) - set(b.columns)), sorted(set(b.columns) - set(a.columns))
        same_keys = len(a) == len(b) and (a["entity"].to_numpy() == b["entity"].to_numpy()).all() \
            and (pd.to_datetime(a["timestamp"]).to_numpy() == pd.to_datetime(b["timestamp"]).to_numpy()).all()
        diff = {}
        if same_keys:
            for c in sorted(set(a.columns) & set(b.columns)):
                x, y = a[c], b[c]
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                    x, y = x.astype(float).to_numpy(), y.astype(float).to_numpy()
                    bad = ~((x == y) | (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True))
                else:
                    bad = ~((x.astype(str) == y.astype(str)).to_numpy())
                if bad.any():
                    diff[c] = int(bad.sum())
        res["files"][f.name] = {"rows_old": len(a), "rows_new": len(b), "same_row_keys": bool(same_keys),
                                "columns_gone": gone, "columns_added": added, "cells_differing": diff}
        print(f.name, json.dumps(res["files"][f.name]), flush=True)
    mo, mn = (json.loads((p / "bundle_manifest.json").read_text()) for p in (OLD, NEW))
    res["features_gone"] = sorted(set(mo["features"]) - set(mn["features"]))
    res["features_added"] = sorted(set(mn["features"]) - set(mo["features"]))
    res["n_features"] = {"old": len(mo["features"]), "new": len(mn["features"])}
    res["config_hash"] = {"old": mo["config_hash"], "new": mn["config_hash"]}
    print(json.dumps({k: v for k, v in res.items() if k != "files"}), flush=True)
    (args.out / "meta_bundle_v2_vs_v3.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
