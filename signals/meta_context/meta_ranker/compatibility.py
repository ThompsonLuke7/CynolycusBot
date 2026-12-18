"""Preflight for transporting a raw Meta quality floor across model versions."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_QUALITY_FLOOR = 0.4


def quality_coverage(oof: pd.DataFrame, floor: float = DEFAULT_QUALITY_FLOOR) -> list[dict]:
    """Necessary condition only. Other eligibility filters can further reduce entries."""
    if not math.isfinite(floor) or oof.empty:
        raise ValueError("quality preflight requires a finite floor and nonempty scores")
    keys = ["timestamp", "entity"]
    if oof[keys + ["fold"]].isna().any().any() or oof.duplicated(keys).any():
        raise ValueError("invalid out-of-fold identifiers")
    if not np.isfinite(oof.score).all() or oof.groupby("timestamp").fold.nunique().max() != 1:
        raise ValueError("missing scores or overlapping folds")
    rows = []
    for k, block in oof.groupby("fold"):
        per_date = block.score.ge(floor).groupby(block.timestamp).sum()
        rows.append(dict(fold=int(k), floor=floor, decisions=len(per_date), rows=len(block),
                         passing_rows=int(per_date.sum()), passing_dates=int((per_date > 0).sum()),
                         minimum=float(block.score.min()), median=float(block.score.median()),
                         p99=float(block.score.quantile(.99)), maximum=float(block.score.max())))
    return rows


def check_import(folder: Path, variants: dict) -> dict:
    checks = {}
    for name in variants:
        if name in {"meta_L2_20", "meta_L2_20__X"}:
            frame = pd.read_parquet(folder / name / "oof.parquet",
                                    columns=["timestamp", "entity", "score", "fold"])
            checks[name] = quality_coverage(frame)
    blocked = [name for name, rows in checks.items() if any(r["passing_dates"] == 0 for r in rows)]
    if "meta_L2_20" not in checks:
        blocked.append("missing base quality predictions")
    return {"incompatible": blocked, "coverage": checks}
