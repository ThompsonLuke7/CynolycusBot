"""After the backfill: does any model or arm-X feature still mark the era (present in some years, missing in others)?

Same per-year non-null share as research/training_leak_audit_2026-12-10/audit_coverage_markers.py, over the kit
bundles, with two fixes to that scan:
  * SPY: only the decision-grid files (spy_grid_phase*.parquet). The audit also read spy_minutes.parquet, which has
    no arm-X columns, so SPY's coverage topped out at ~0.49 and its 2020-21 vote gap stayed under the 0.5 flag.
  * a stricter flag: coverage spread > 0.10 between years holding >= 2% of the unit's rows (was 0.5).

    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/check_coverage.py --out research/history_backfill_2026-12-14/out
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
SKIP = {"closes.parquet", "spy_minutes.parquet"}
TIME_COLS = ("session", "timestamp", "ts", "__index_level_0__")
SPREAD = 0.10


def unit_features(unit: str) -> list[str]:
    m = json.loads((KIT / unit / "bundle_manifest.json").read_text())
    feats = list(m["own_features"]) if unit == "meta_ranker" else list(m["features"])
    for v in (m.get("arm_features") or {}).values():
        feats += list(v)
    return list(dict.fromkeys(feats))


def coverage(unit: str) -> pd.DataFrame:
    feats = unit_features(unit)
    nn, n = {}, {}
    for f in sorted(p for p in (KIT / unit).glob("*.parquet") if p.name not in SKIP):
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        tcol = next(c for c in TIME_COLS if c in names)
        cols = [c for c in feats if c in names]
        if len(cols) != len(feats):
            raise RuntimeError(f"{unit}/{f.name} lacks {sorted(set(feats) - set(cols))[:5]}")
        for b in pf.iter_batches(batch_size=50_000, columns=[tcol, *cols]):
            d = b.to_pandas()
            yr = pd.to_datetime(d[tcol], utc=True).dt.year.to_numpy()
            for y in np.unique(yr):
                m = yr == y
                n[y] = n.get(y, 0) + int(m.sum())
                cnt = d.loc[m, cols].notna().sum()
                nn[y] = cnt if y not in nn else nn[y].add(cnt, fill_value=0)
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
    summary = args.out / "coverage_summary.json"
    res = json.loads(summary.read_text()) if summary.exists() else {}     # keep units not re-checked
    for u in args.units:
        cov = coverage(u)
        cov.to_csv(args.out / f"coverage_by_year_{u}.csv")
        rows = cov.loc["__rows__"]
        big = rows.index[rows / rows.sum() >= 0.02]
        c = cov.drop(index="__rows__")[big]
        span = c.max(axis=1) - c.min(axis=1)
        flagged = span[span > SPREAD].sort_values(ascending=False)
        watch = [f for f in c.index if f.startswith("ctx_") or f.endswith(("_z", "_raw")) or "macro" in f]
        res[u] = {"features": int(len(c)), "years": [int(y) for y in big], "flagged": int(len(flagged)),
                  "flagged_coverage": {f: {int(y): round(float(v), 3) for y, v in c.loc[f].items()}
                                       for f in flagged.index},
                  "min_coverage_watched": {f: round(float(c.loc[f].min()), 3) for f in watch}}
        print(u, json.dumps({k: res[u][k] for k in ("features", "years", "flagged")}), flush=True)
        for f, v in res[u]["flagged_coverage"].items():
            print("   ", f, v, flush=True)
        summary.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
