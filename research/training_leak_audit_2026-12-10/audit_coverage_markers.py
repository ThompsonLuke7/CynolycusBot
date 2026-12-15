"""Does a feature's missingness name the era? (checklist #4: "missing marks the calendar")

For every kit bundle, the non-null share of each model feature (and arm X context feature) per calendar year.
A feature present in some years and absent in others lets a tree split on "which era is this", which fits
era base rates instead of the market. Flags a feature when its coverage spans > 0.5 between years with at
least 2% of the unit's rows. Streams the parquet files in batches (the bundles are 0.2-8 GB).

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_coverage_markers.py --out <dir> [--units ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KIT = Path("Data/retrain_kit/cynolycus_retrain/bundles")
UNITS = ["meta_ranker", "momentum_htf_1h", "swing_30m", "spy_daytrader"]
TIME_COLS = ("session", "timestamp", "ts", "__index_level_0__")


def unit_features(unit: str) -> list[str]:
    m = json.loads((KIT / unit / "bundle_manifest.json").read_text())
    feats = list(m["features"]) if isinstance(m["features"], list) else []
    if unit == "meta_ranker":
        feats = list(m["own_features"])  # stack features are added in the notebook
    arms = m.get("arm_features", {})
    for v in arms.values() if isinstance(arms, dict) else []:
        feats += list(v)
    return list(dict.fromkeys(feats))


def coverage(unit: str) -> pd.DataFrame:
    files = sorted(p for p in (KIT / unit).glob("*.parquet") if p.name != "closes.parquet")
    feats = unit_features(unit)
    nn, n = {}, {}
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        tcol = next(c for c in TIME_COLS if c in names)
        cols = [c for c in feats if c in names]
        missing = set(feats) - set(names)
        if missing and f == files[0]:
            print(f"{unit}: {len(missing)} features not in {f.name}: {sorted(missing)[:5]}", flush=True)
        for b in pf.iter_batches(batch_size=20_000, columns=[tcol, *cols]):
            d = b.to_pandas()
            yr = pd.to_datetime(d[tcol], utc=True).dt.year.to_numpy()
            for y in np.unique(yr):
                m = yr == y
                n[y] = n.get(y, 0) + int(m.sum())
                cnt = d.loc[m, cols].notna().sum()
                nn[y] = cnt if y not in nn else nn[y].add(cnt, fill_value=0)
        print(f"{unit}: {f.name} done", flush=True)
    years = sorted(n)
    cov = pd.DataFrame({y: nn[y] / n[y] for y in years})
    cov.loc["__rows__"] = [n[y] for y in years]
    return cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", nargs="*", default=UNITS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = {}
    for u in args.units:
        cov = coverage(u)
        cov.to_csv(args.out / f"coverage_by_year_{u}.csv")
        rows = cov.loc["__rows__"]
        big = rows.index[rows / rows.sum() >= 0.02]
        c = cov.drop(index="__rows__")[big]
        span = c.max(axis=1) - c.min(axis=1)
        flagged = span[span > 0.5].sort_values(ascending=False)
        res[u] = {"features": int(len(c)), "years": [int(y) for y in big], "flagged": int(len(flagged)),
                  "flagged_coverage": {f: {int(y): round(float(v), 3) for y, v in c.loc[f].items()} for f in flagged.index}}
        print(u, json.dumps({k: res[u][k] for k in ("features", "years", "flagged")}), flush=True)
        (args.out / "coverage_markers_summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
