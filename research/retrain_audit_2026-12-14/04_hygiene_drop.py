"""Columns a mechanical hygiene rule would drop per unit (pre-retrain audit 2026-12-14). Proposal only.

Rule: constant, or one value on >= 99% of rows (near-constant), or a rank-duplicate (|Spearman| >= 0.99) of a
column that is kept (greedy, keeping the first in the unit's feature order). Same row sample as 01. Read-only.
Usage: .venv/bin/python research/retrain_audit_2026-12-14/04_hygiene_drop.py --unit spy_daytrader
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fq", HERE / "01_feature_quality.py")
fq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fq)

ap = argparse.ArgumentParser()
ap.add_argument("--unit", required=True)
unit = ap.parse_args().unit
df, feats, arm, _ = fq.load(unit)
X = df[feats].apply(pd.to_numeric, errors="coerce")
top = X.apply(lambda s: s.value_counts(normalize=True).iloc[0] if s.notna().any() else 1.0)
const = [c for c in feats if X[c].nunique() <= 1]
near = [c for c in feats if c not in const and top[c] >= 0.99]
rest = [c for c in feats if c not in const and c not in near]
r = X[rest].sample(min(20_000, len(X)), random_state=0).rank()
r = r.fillna(r.mean())
a = np.abs(np.nan_to_num(np.corrcoef(r.to_numpy(float), rowvar=False)))
dup, kept = [], []
for i, c in enumerate(rest):
    j = [k for k in kept if a[i, rest.index(k)] >= 0.99]
    (dup if j else kept).append(c if not j else (c, j[0]))
out = {"unit": unit, "features": len(feats), "constant": const, "near_constant_99": near,
       "duplicate_of": {c: k for c, k in dup}, "drop_total": len(const) + len(near) + len(dup),
       "keep": len(feats) - len(const) - len(near) - len(dup)}
(HERE / "outputs" / f"{unit}_hygiene_drop.json").write_text(json.dumps(out, indent=1))
print({k: (v if not isinstance(v, (list, dict)) else len(v)) for k, v in out.items()})
print("duplicates:", list(out["duplicate_of"].items())[:25])
