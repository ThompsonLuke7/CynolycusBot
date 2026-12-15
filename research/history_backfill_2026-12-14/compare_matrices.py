"""Rebuilt 1h-clock matrix (context-block@2) vs the one in use: only the ctx_* columns may differ.

Same rows in the same order, every other column identical (NaN == NaN), and per-year ctx coverage before/after.
Generic: also compares two kit bundle folders (any parquet parts with the same names).

    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/compare_matrices.py OLD_DIR NEW_DIR --glob 'matrix_*.parquet' \
        --key timestamp entity --out research/history_backfill_2026-12-14/out/compare_momentum.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def same(a: pd.Series, b: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = a.to_numpy(float), b.to_numpy(float)
        return (x == y) | (np.isnan(x) & np.isnan(y))
    return (a.astype(str).to_numpy() == b.astype(str).to_numpy()) | (a.isna().to_numpy() & b.isna().to_numpy())


def compare(old: Path, new: Path, glob: str, key: list[str], allowed_prefixes: tuple[str, ...]) -> dict:
    res = {}
    names = sorted(p.name for p in old.glob(glob))
    if names != sorted(p.name for p in new.glob(glob)):
        raise RuntimeError(f"part files differ: {names} vs {sorted(p.name for p in new.glob(glob))}")
    for name in names:
        ca, cb = pq.ParquetFile(old / name).schema_arrow.names, pq.ParquetFile(new / name).schema_arrow.names
        if ca != cb:
            raise RuntimeError(f"{name}: columns differ: only old {set(ca) - set(cb)}, only new {set(cb) - set(ca)}")
        a, b = pd.read_parquet(old / name), pd.read_parquet(new / name)
        if len(a) != len(b) or not all(same(a[k], b[k]).all() for k in key):
            raise RuntimeError(f"{name}: rows differ ({len(a)} vs {len(b)}) or are in another order")
        diff = {c: int((~same(a[c], b[c])).sum()) for c in ca}
        bad = {c: n for c, n in diff.items() if n and not c.startswith(allowed_prefixes)}
        ctx = [c for c in ca if c.startswith(allowed_prefixes)]
        res[name] = {"rows": len(a), "changed_outside_allowed": bad,
                     "changed_allowed_cols": {c: n for c, n in diff.items() if n and c in ctx},
                     "coverage_old": {c: round(float(a[c].notna().mean()), 4) for c in ctx},
                     "coverage_new": {c: round(float(b[c].notna().mean()), 4) for c in ctx}}
        print(name, len(a), "changed outside allowed:", bad or "none",
              "| first allowed col coverage", res[name]["coverage_old"].get(ctx[0]) if ctx else None,
              "->", res[name]["coverage_new"].get(ctx[0]) if ctx else None, flush=True)
        del a, b
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--glob", required=True)
    ap.add_argument("--key", nargs="+", required=True)
    ap.add_argument("--allowed", nargs="+", default=["ctx_"], help="column prefixes allowed to change")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = compare(args.old, args.new, args.glob, args.key, tuple(args.allowed))
    args.out.write_text(json.dumps(res, indent=1))
    bad = {k: v["changed_outside_allowed"] for k, v in res.items() if v["changed_outside_allowed"]}
    print("RESULT:", "only allowed columns changed" if not bad else f"UNEXPECTED CHANGES {bad}")


if __name__ == "__main__":
    main()
