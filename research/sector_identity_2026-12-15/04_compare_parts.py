"""context-block@3 adoption check: a rebuilt part (block file, 1h matrix year, kit bundle part) vs the one it replaces.

Passes only if the rows are the same and in the same order, no column outside the allowed prefixes (``ctx_``) changed,
and the only missing columns are the ones @3 dropped (``ctx_sector_margin``). Reads a few columns at a time, so two
~0.7 GB matrix years never sit in memory together. Generalises research/history_backfill_2026-12-14/compare_matrices.py
(which refuses any schema change) to a dropped column.

    PYTHONPATH=. .venv/bin/python research/sector_identity_2026-12-15/04_compare_parts.py OLD NEW --glob 'matrix_*.parquet' \
        --key timestamp entity --out research/sector_identity_2026-12-15/out/compare_matrix.json
    # two single files (names may differ):
    PYTHONPATH=. .venv/bin/python research/sector_identity_2026-12-15/04_compare_parts.py OLD.parquet NEW.parquet \
        --key sec_id session --out ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DROPPED = ("ctx_sector_margin",)
BATCH = 16


def same(a: pd.Series, b: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = a.to_numpy(float), b.to_numpy(float)
        return (x == y) | (np.isnan(x) & np.isnan(y))
    return (a.astype(str).to_numpy() == b.astype(str).to_numpy()) | (a.isna().to_numpy() & b.isna().to_numpy())


def compare_file(old: Path, new: Path, key: list[str], allowed: tuple[str, ...], dropped: tuple[str, ...]) -> dict:
    ca, cb = pq.ParquetFile(old).schema_arrow.names, pq.ParquetFile(new).schema_arrow.names
    extra_new, gone = set(cb) - set(ca), set(ca) - set(cb)
    if extra_new or not gone <= set(dropped):
        raise RuntimeError(f"{new.name}: columns differ beyond {dropped}: only old {gone}, only new {extra_new}")
    ka, kb = pd.read_parquet(old, columns=key), pd.read_parquet(new, columns=key)
    if len(ka) != len(kb) or not all(same(ka[k], kb[k]).all() for k in key):
        raise RuntimeError(f"{new.name}: rows differ ({len(ka)} vs {len(kb)}) or are in another order")
    del ka, kb
    common = [c for c in ca if c in set(cb) and c not in key]
    diff, cov_old, cov_new = {}, {}, {}
    for i in range(0, len(common), BATCH):
        cols = common[i:i + BATCH]
        a, b = pd.read_parquet(old, columns=cols), pd.read_parquet(new, columns=cols)
        for c in cols:
            diff[c] = int((~same(a[c], b[c])).sum())
            if c.startswith(allowed):
                cov_old[c], cov_new[c] = round(float(a[c].notna().mean()), 4), round(float(b[c].notna().mean()), 4)
        del a, b
    bad = {c: n for c, n in diff.items() if n and not c.startswith(allowed)}
    return {"rows": int(pq.ParquetFile(new).metadata.num_rows), "dropped": sorted(gone),
            "changed_outside_allowed": bad, "changed_allowed_cols": {c: n for c, n in diff.items() if n and c in cov_old},
            "coverage_old": cov_old, "coverage_new": cov_new}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--glob", help="part files to pair by name (folders); omit for two files")
    ap.add_argument("--key", nargs="+", required=True)
    ap.add_argument("--allowed", nargs="+", default=["ctx_"], help="column prefixes allowed to change")
    ap.add_argument("--dropped", nargs="*", default=list(DROPPED), help="columns allowed to be missing in NEW")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.glob:
        names = sorted(p.name for p in args.old.glob(args.glob))
        if not names or names != sorted(p.name for p in args.new.glob(args.glob)):
            raise RuntimeError(f"part files differ: {names} vs {sorted(p.name for p in args.new.glob(args.glob))}")
        pairs = [(args.old / n, args.new / n) for n in names]
    else:
        pairs = [(args.old, args.new)]
    res = {}
    for o, n in pairs:
        r = compare_file(o, n, args.key, tuple(args.allowed), tuple(args.dropped))
        res[n.name] = r
        print(n.name, r["rows"], "dropped", r["dropped"], "| changed outside allowed:",
              r["changed_outside_allowed"] or "none", "| allowed cols changed:", len(r["changed_allowed_cols"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    bad = {k: v["changed_outside_allowed"] for k, v in res.items() if v["changed_outside_allowed"]}
    print("RESULT:", "only allowed columns changed" if not bad else f"UNEXPECTED CHANGES {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
