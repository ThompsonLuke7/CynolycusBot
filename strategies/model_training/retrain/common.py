"""Shared pieces of the unified retrain: folds, per-fold checkpoints, the shuffled-label twin, the leak
screen, the optional nested hyperparameter search, config hashing and packaging.

Everything here runs both locally and in Colab (numpy / pandas / xgboost only). Each module's unit
(e.g. `spy.py`) owns its data, labels and judging; this file only holds what every unit repeats.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


def config_hash(cfg: dict) -> str:
    """Stable hash of a unit config: written into every artifact and checked on import."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fold:
    k: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train: np.ndarray        # boolean masks over the frame's rows
    test: np.ndarray


def walk_forward_folds(timestamps: pd.Series, sessions: np.ndarray, starts: list[str], end: str,
                       embargo_sessions: int) -> list[Fold]:
    """Expanding-window folds: test [starts[k], starts[k+1]) (the last ends at `end`); training is every
    row from a session at least `embargo_sessions` sessions before the first test session."""
    ts = pd.to_datetime(timestamps, utc=True)
    bounds = [pd.Timestamp(s, tz="UTC") for s in starts] + [pd.Timestamp(end, tz="UTC")]
    uniq = np.unique(sessions)
    folds = []
    for k in range(len(bounds) - 1):
        lo, hi = bounds[k], bounds[k + 1]
        test = ((ts >= lo) & (ts < hi)).to_numpy()
        if not test.any():
            continue
        si = np.searchsorted(uniq, sessions[test].min())
        if si - embargo_sessions <= 0:
            continue
        train = sessions < uniq[si - embargo_sessions]
        folds.append(Fold(k, lo, hi, train, test))
    return folds


# ---------------------------------------------------------------------------
# Checkpoints (Colab disconnects: every finished fold is on Drive at once)
# ---------------------------------------------------------------------------

class FoldStore:
    """Per-fold checkpoints. `stamp` names what produced them (config hash plus any setting that changes
    a fold's model, e.g. a smoke run's tree count); a folder stamped differently, or holding unstamped
    checkpoints, is refused instead of resumed (a resumed fold from another recipe would be silently
    mixed into the results)."""

    STAMP_FILE = "_stamp.json"

    def __init__(self, root: Path, stamp: dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if stamp is None:
            return
        f = self.root / self.STAMP_FILE
        have = json.loads(f.read_text()) if f.exists() else None
        if have is None and any(self.root.glob("*.parquet")):
            raise RuntimeError(f"{self.root} holds unstamped checkpoints; delete it or use a fresh results folder")
        if have is not None and have != stamp:
            raise RuntimeError(f"{self.root} was made with {have}, this run is {stamp}; delete it or use a fresh "
                               "results folder")
        if have is None:
            f.write_text(json.dumps(stamp, sort_keys=True))

    def path(self, name: str, k: int) -> Path:
        return self.root / f"{name}__fold{k}.parquet"

    def has(self, name: str, k: int) -> bool:
        return self.path(name, k).exists()

    def save(self, name: str, k: int, frame: pd.DataFrame) -> None:
        p = self.path(name, k)
        tmp = p.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(p)

    def load_all(self, name: str) -> pd.DataFrame:
        parts = sorted(self.root.glob(f"{name}__fold*.parquet"))
        return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


# ---------------------------------------------------------------------------
# Controls and screens
# ---------------------------------------------------------------------------

def shuffle_within(values: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Permute `values` inside each group (session): the shuffled-label twin keeps each day's label mix."""
    rng = np.random.default_rng(seed)
    out = values.copy()
    for idx in pd.Series(np.arange(len(values))).groupby(groups).indices.values():
        out[idx] = values[rng.permutation(idx)]
    return out


def leak_screen(X: pd.DataFrame, target: pd.Series, *, threshold: float, counter_rho: float = 0.98,
                ) -> dict[str, Any]:
    """Each feature's Spearman correlation with a rest-of-period return measured at fixed clocks.

    Direction from mid-session to the close is close to unpredictable for an index (E5), so any
    feature above `threshold` is carrying information from after the decision (the SPY option leak
    was 0.45-0.54). Also flags ever-increasing counters (|rho with row order| >= counter_rho), which
    let a tree learn the calendar (the old `day_id`). Returns the table; the caller decides to stop.
    """
    t = target.rank().to_numpy()
    order = np.arange(len(X), dtype=float)
    rows = []
    for c in X.columns:
        v = X[c]
        ok = v.notna().to_numpy() & np.isfinite(t)
        if ok.sum() < 50 or v[ok].nunique() < 2:
            continue
        r = v[ok].rank().to_numpy()
        rho = np.corrcoef(r, t[ok])[0, 1]
        trend = np.corrcoef(r, order[ok])[0, 1]
        rows.append((c, float(rho), float(trend)))
    tab = pd.DataFrame(rows, columns=["feature", "rho_rest_of_day", "rho_row_order"])
    leaks = tab[tab["rho_rest_of_day"].abs() >= threshold]
    counters = tab[tab["rho_row_order"].abs() >= counter_rho]
    return {"n_checked": int(len(tab)), "threshold": threshold, "leaks": leaks.to_dict("records"),
            "counters": counters.to_dict("records"),
            "top": tab.reindex(tab["rho_rest_of_day"].abs().sort_values(ascending=False).index).head(15).to_dict("records")}


# ---------------------------------------------------------------------------
# Optional nested hyperparameter search (inside the training rows of each fold only)
# ---------------------------------------------------------------------------

HP_SPACE = {
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.02, 0.035, 0.05, 0.08],
    "min_child_weight": [1, 5, 20, 50],
    "subsample": [0.6, 0.75, 0.85, 1.0],
    "colsample_bytree": [0.4, 0.6, 0.85, 1.0],
}


def nested_hp_search(train_idx: np.ndarray, sessions: np.ndarray, fit_score: Callable[[dict, np.ndarray, np.ndarray], float],
                     *, trials: int, seed: int, inner_share: float = 0.2, embargo_sessions: int = 2) -> dict[str, Any]:
    """Random search on an inner split of the fold's TRAINING rows (last `inner_share` of its sessions,
    embargoed). `fit_score(params, inner_train_idx, inner_val_idx)` fits and returns the unit's inner
    metric (higher is better). The test fold is never seen. Returns the best params and every trial."""
    rng = np.random.default_rng(seed)
    tr_sessions = np.unique(sessions[train_idx])
    cut = int(len(tr_sessions) * (1 - inner_share))
    inner_val = train_idx[np.isin(sessions[train_idx], tr_sessions[cut:])]
    inner_tr = train_idx[np.isin(sessions[train_idx], tr_sessions[:max(1, cut - embargo_sessions)])]
    log = []
    for t in range(trials):
        params = {k: v[rng.integers(len(v))] for k, v in HP_SPACE.items()}
        t0 = time.time()
        score = float(fit_score(params, inner_tr, inner_val))
        log.append({"trial": t, **params, "inner_score": score, "seconds": round(time.time() - t0, 1)})
    best = max(log, key=lambda r: r["inner_score"])
    return {"best": {k: best[k] for k in HP_SPACE}, "trials": log}


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------

def pack(out_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    tmp.replace(tar_path)
    return tar_path


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
