"""Momentum + HTF unit of the unified retrain, on the 1h decision clock (one matrix, two labels).

User decisions 2026-12-01: train every module in one notebook; momentum and HTF decide on 1h bars
("9:30 am to 4 split using 1hr"); every module gets the shared context table as a with/without arm.
Matrix: `strategies/momentum_expansion/ablation/build_1h_clock.py` (momentum-htf-1h@3): point-in-time
universe (delisted names included), top 1,500 by lagged dollar volume per decision, decisions at the end of
each 1h session bar, today's 4H features as of the last complete 4H bar plus the hourly block.

  momentum_L2_20  Stage 2/3 vol-neutral label: top quintile of the SPY-excess 20-session return within the
                  decision's vol decile (entry at the next 1h open, exit at the close 20 sessions later).
                  Replay: 10 slots, 20-session hold.
  htf_PIV         HTF's all-rows swing-low zone from 4H pivots (never only confirmed swings: HTF's old OOF
                  covered only the 48.8% of rows inside future-confirmed zones). Judged on its own trade:
                  10 slots, 10-session hold (HTF's forward window is 5-15 sessions).

Recipe: `xsec.run` (pooled binary:logistic as Stage 3, twin trained on labels shuffled within each decision
time, ranking report, slot replay marked daily at every decision cadence: every hour, 2h, 4h, daily).
Sealed: the Stage 3 final test starts 2026-05-15 and stays sealed until ~2027-06; the matrix has no row on
or after it and blanks every label whose window reaches it.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from strategies.model_training.retrain import xsec
from strategies.model_training.retrain.common import (EARLY_STOPPING, HYGIENE_RULE, config_hash, feature_hygiene,
                                                       write_json)

UNIT = "momentum_htf_1h"
# context-block@3 columns (signals.group_state.feature_block STOCK_FEATURES + MARKET_FEATURES); copied here
# because the Colab kit does not ship `signals`; a test keeps the two lists equal. @3 dropped ctx_sector_margin.
CONTEXT_FEATURES = [
    "ctx_stk_rel_vs_sma50", "ctx_stk_rel_slope20", "ctx_stk_rel_ret_60", "ctx_stk_above_sma20",
    "ctx_stk_capture_asym20", "ctx_stk_lower_high", "ctx_stk_n_flags", "ctx_stk_vs_sec_slope20",
    "ctx_stk_vs_sec_vs_sma50", "ctx_sec_rel_vs_sma50", "ctx_sec_rel_slope20", "ctx_sec_breadth20",
    "ctx_sec_capture_asym20", "ctx_sec_lower_high_share", "ctx_sec_n_flags", "ctx_sector_code",
    "ctx_mkt_breadth20", "ctx_mkt_sectors_weak", "ctx_mkt_sectors_breakdown", "ctx_mkt_regime_votes",
]
CONFIG: dict[str, Any] = {
    "unit": UNIT,
    # @2 (retrain audit 2026-12-14): feature hygiene at export + per-fold early stopping (the fixed 400 trees
    # were 3-4x the 108-143 Stage 3's early stopping chose at the same learning rate)
    # @3 (user 2026-12-15, checklist #51): matrix @3 = context-block@3, identity sectors (SEC SIC as of each
    # filing) instead of the monthly correlation pick; no blank 2020 sector run, ctx_sector_margin gone
    "version": "momentum-htf-1h-retrain@3",
    "matrix_version": "momentum-htf-1h@3",       # @2: context-block@2 (2017-01 start); @3: context-block@3
    "source": "strategies/momentum_expansion/data/training_export_1h_clock",
    "bundle_glob": "matrix_*.parquet",
    "closes_file": "closes.parquet",
    "data_end": "2026-05-15",
    "labels": {
        "momentum_L2_20": {"column": "y_L2_20", "outcome": "fret_20", "report_label": "L2_20",
                           "exit_col": "exit_ts_20", "hold_sessions": 20},
        "htf_PIV": {"column": "y_PIV", "outcome": "fret_10", "report_label": "L2_10",
                    "exit_col": "exit_ts_10", "hold_sessions": 10},
    },
    "model": {"objective": "binary:logistic", "tree_method": "hist", "learning_rate": 0.04, "max_depth": 5,
              "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 50},
    "early_stopping": dict(EARLY_STOPPING),
    "hygiene": {**HYGIENE_RULE, "always_drop": []},
    "seeds": {"momentum_L2_20": 42, "htf_PIV": 43},
    # expanding windows, yearly test blocks (~24M rows: half-year blocks would double a ~6 h training);
    # embargo 21 sessions > the 20-session label horizon; the last block (2025-07..2026-05-15) is the holdout
    "folds": {"starts": ["2019-07-01", "2020-07-01", "2021-07-01", "2022-07-01", "2023-07-01", "2024-07-01",
                         "2025-07-01"], "end": "2026-05-15", "embargo_sessions": 21},
    "selection_end": "2025-07-01",
    "policy": {"k": 10, "cost_bp": 20.0,
               "cadences": {"every_1h": None, "every_2h": ["12:00", "14:00", "16:00"],
                            "every_4h": ["14:00", "16:00"], "daily_close": ["16:00"]}},
    "leak_screen": {"clocks": ["10:00", "14:00"], "threshold": 0.25, "max_rows": 200_000},
    "report": {"top_frac": 0.01, "n_examples": 2, "example_bars": 70},
    "arms": {"base": [], "X": CONTEXT_FEATURES},
    "arm_rule": "keep X only if its IC beats base with a week-block bootstrap CI clear of 0, beats its twin, "
                "and gains in >= 2/3 of selection years (retraining plan, fixed before any run)",
}


def export_bundle(repo: Path, out_dir: Path, cfg: dict = CONFIG) -> dict:
    src = repo / cfg["source"]
    m = json.loads((src / "manifest.json").read_text())
    if m["version"] != cfg["matrix_version"]:
        raise RuntimeError(f"matrix is {m['version']}, the unit expects {cfg['matrix_version']}: rebuild it")
    if sorted(m["context_features"]) != sorted(CONTEXT_FEATURES):
        raise RuntimeError("matrix context columns differ from the unit's CONTEXT_FEATURES")
    if m["sealed_from"] > cfg["data_end"]:
        raise RuntimeError(f"matrix runs to {m['sealed_from']}, past the unit's data_end {cfg['data_end']}")
    # label sanity gate (2026-12-01: a merge collision once left the HTF label silently empty)
    bands = {"y_L2_20_rate": (0.15, 0.25), "y_PIV_rate": (0.10, 0.40)}
    bad = {f"{y}:{k}": v[k] for y, v in m["years"].items() for k, (lo, hi) in bands.items()
           if not (lo <= (v.get(k) if v.get(k) == v.get(k) else -1) <= hi)}
    if bad:
        raise RuntimeError(f"implausible label rates (empty or broken labels): {bad}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    files = sorted(src.glob(cfg["bundle_glob"])) + [src / cfg["closes_file"]]
    for f in files:
        shutil.copy2(f, out_dir / f.name)
    hygiene = feature_hygiene(_hygiene_sample(sorted(src.glob(cfg["bundle_glob"])), m, cfg), m["features"], cfg["hygiene"])
    meta = {"unit": UNIT, "features": hygiene["kept"], "hygiene": hygiene, "arm_features": cfg["arms"],
            "config_hash": config_hash(cfg),
            "matrix_manifest": m, "files": [f.name for f in files]}
    write_json(out_dir / "bundle_manifest.json", meta)
    return {"rows": sum(y["rows"] for y in m["years"].values()), "features": len(meta["features"]),
            "span": [min(m["years"]), max(m["years"])]}


def _hygiene_sample(files: list[Path], m: dict, cfg: dict):
    """~`sample_rows` random rows (features + timestamp) from before selection_end, read in row batches."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    total = sum(y["rows"] for y in m["years"].values())
    frac = min(1.0, 1.5 * cfg["hygiene"]["sample_rows"] / max(total, 1))
    rng, cut, parts = np.random.default_rng(0), pd.Timestamp(cfg["selection_end"], tz="UTC"), []
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=500_000, columns=["timestamp", *m["features"]]):
            d = b.to_pandas()
            d = d[(pd.to_datetime(d["timestamp"], utc=True) < cut).to_numpy() & (rng.random(len(d)) < frac)]
            parts.append(d)
    s = pd.concat(parts, ignore_index=True)
    return s.sample(min(len(s), cfg["hygiene"]["sample_rows"]), random_state=0)


def run(bundle_dir: Path, out_dir: Path, **kw) -> dict[str, Any]:
    return xsec.run(bundle_dir, out_dir, cfg=CONFIG, **kw)
