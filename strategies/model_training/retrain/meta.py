"""Meta ranker unit of the unified retrain: stacks momentum and HTF, trained in the SAME notebook run.

User 2026-12-01: run every retrain in one go. Meta's inputs include momentum's and HTF's scores, which only
exist after those train, so this unit runs after `momentum_htf_1h` and joins that run's OUT-OF-FOLD scores
(each score comes from a fold model that never saw the row's period) onto its own rows. Never the final
models' in-sample scores: that was the leak the old Meta export warned about.

Rows: the 16:00 decisions of the 1h-clock matrix (one per ticker per day, the same point-in-time 1,500-name
universe), from 2019-07-01 (where momentum/HTF out-of-fold scores start) to the sealed 2026-05-15.
Features:
  * momentum and HTF scores as within-decision ranks, and their product (agreement). Ranks, not raw
    scores: each fold's model has its own score scale, so raw scores would drift by fold;
  * Meta's own day-level inputs, joined strictly as of the PRIOR day by the existing Meta builder helpers:
    economic-calendar / treasury context and the market-regime panel; @4: the regime panel is the TRAINING
    panel (signals.market_regime.training_panel: the live formulas on SIP history from 2016, so the 17 regime
    features exist from the first row; the live panel starts mid-2021) and the economic calendar runs from
    2015 (its FOMC list started 2022), so neither block marks the era; earnings proximity is joined AS OF
    the 16:00 decision from Yahoo report times (@2): an after-close report that day is still pending, a
    before-open one has happened. Live Meta must use earnings_mode="asof" for a model trained on @2+.
    @3 keeps only the +-3-day flags (is_earnings_today / is_pre_ / is_post_earnings_3d): days_to_earnings
    used the REALIZED next report date up to 120 days ahead (its unannounced part, realized minus last
    year's date + 364, has IC -0.02 / t -8..-14 with the labels at 29-120 days), and both day counts are
    NaN for names Yahoo dropped, which are the later-delisted ones (72% vs 11% stopped trading).
    research/training_leak_audit_2026-12-10;
  * liquidity and risk: adv_rank, daily_atr_pct, beta_spy_60 (from the matrix);
  * arm X: the shared context table (stock, sector, market).
  Not included: theme features (they cost Meta -0.0167 rank correlation and have no hindsight-free history),
  news catalysts and forward guidance (their history starts 2023-01, so "missing" would mark the calendar).
Labels: meta_L2_20 (the vol-neutral SPY-excess quality label) and meta_L1_20 (top quintile of the 20-session
best price within the vol decile: the upside label). Replay: 10 slots, 20-session hold, daily marks.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategies.model_training.retrain import xsec
from strategies.model_training.retrain.common import (EARLY_STOPPING, HYGIENE_RULE, config_hash, feature_hygiene,
                                                       hygiene_rows, write_json)
from strategies.model_training.retrain.momentum_htf import CONTEXT_FEATURES
from strategies.model_training.retrain.momentum_htf import UNIT as BASE_UNIT

UNIT = "meta_ranker"
BASE_SCORES = {"mom": "momentum_L2_20", "htf": "htf_PIV"}
STACK_FEATURES = ["mom_xs_rank", "htf_xs_rank", "signal_agreement"]
# Day-level inputs left out because they mark the calendar instead of the market (checklist #4): staleness
# counters (data-quality metadata), Treasury yield LEVELS (~0% in 2020-21, ~5% in 2023-25: they name the
# year; spreads and 5-day changes stay) and the trending HYG/IEI ratio (its z-score stays).
DAY_EXCLUDE_SUFFIX = ("_stale_days",)
DAY_EXCLUDE = {"treasury_3m", "treasury_2y", "treasury_10y", "treasury_30y", "credit_risk_ratio",
               # @3, leak audit 2026-12-10: the realized report schedule and a delisting marker (docstring)
               "days_to_earnings", "days_since_earnings"}
OWN_FEATURES = ["adv_rank", "daily_atr_pct", "beta_spy_60"]
CONFIG: dict[str, Any] = {
    "unit": UNIT,
    # @4: regime + macro history from the first row (no era marker). @5 (2026-12-14): the calendar's NFP/CPI
    # dates are BLS's published release dates instead of rules that were wrong in 27/114 of 144 months
    # (research/econ_calendar_fix_2026-12-14); only the 8 macro-calendar columns change.
    # @6 (retrain audit 2026-12-14): feature hygiene at export (7 day-level columns were exact copies of
    # others, e.g. credit_risk_z = risk_appetite_hyg_iei_z = liquidity_stress_credit_z) + per-fold early stopping.
    # The stack features are joined in the notebook and never screened.
    # @7 (user 2026-12-15, checklist #51): the 1h matrix @3 = context-block@3 (identity sectors); only arm X's
    # sector columns change and ctx_sector_margin is gone.
    "version": "meta-ranker-retrain@7",
    "earnings_mode": "asof",              # @2: report-time-aware earnings features (was same-day dates)
    "matrix_version": "momentum-htf-1h@3",
    "regime_panel": "Data/research/market_regime_training/daily_regime_training.parquet",
    "economic_calendar_from": "2015-01-01",
    "source": "strategies/momentum_expansion/data/training_export_1h_clock",
    "decision_clock": "16:00",
    "first_session": "2019-07-01",
    "bundle_glob": "meta_*.parquet",
    "closes_file": "closes.parquet",
    "data_end": "2026-05-15",
    "base_unit": BASE_UNIT,
    "labels": {
        "meta_L2_20": {"column": "y_L2_20", "outcome": "fret_20", "report_label": "L2_20", "exit_col": "exit_ts_20",
                       "hold_sessions": 20},
        "meta_L1_20": {"column": "y_L1_20", "outcome": "fret_20", "report_label": "fmfe_20", "exit_col": "exit_ts_20",
                       "hold_sessions": 20},
    },
    "model": {"objective": "binary:logistic", "tree_method": "hist", "learning_rate": 0.04, "max_depth": 4,
              "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 50},
    "early_stopping": dict(EARLY_STOPPING),
    "hygiene": {**HYGIENE_RULE, "always_drop": []},
    "seeds": {"meta_L2_20": 44, "meta_L1_20": 45},
    "folds": {"starts": ["2020-07-01", "2021-07-01", "2022-07-01", "2023-07-01", "2024-07-01", "2025-07-01"],
              "end": "2026-05-15", "embargo_sessions": 21},          # yearly, as momentum/HTF; holdout 2025-07..
    "selection_end": "2025-07-01",
    "policy": {"k": 10, "cost_bp": 20.0, "cadences": {"daily_close": None}},
    "leak_screen": {"clocks": ["16:00"], "threshold": 0.25, "max_rows": 200_000},
    "report": {"top_frac": 0.01, "n_examples": 2, "example_bars": 60},
    "arms": {"base": [], "X": CONTEXT_FEATURES},
}


# ---------------------------------------------------------------------------
# Local export: Meta's rows and day-level features (no base scores yet)
# ---------------------------------------------------------------------------

def export_bundle(repo: Path, out_dir: Path, cfg: dict = CONFIG) -> dict:
    from signals.meta_context.build_meta_ranker_matrix import _join_calendar_macro_features, _join_regime_panel

    src = repo / cfg["source"]
    m = json.loads((src / "manifest.json").read_text())
    if m["version"] != cfg["matrix_version"]:
        raise RuntimeError(f"matrix is {m['version']}, the unit expects {cfg['matrix_version']}")
    regime_panel = repo / cfg["regime_panel"]
    if not regime_panel.exists():           # the join would quietly fill NaN
        raise FileNotFoundError(f"{regime_panel} missing: python -m signals.market_regime.training_panel --build")
    label_cols = sorted({c for v in cfg["labels"].values() for c in (v["column"], v["outcome"], v["report_label"],
                                                                     v["exit_col"])})
    keep = ["timestamp", "entity", "symbol", "session", "entry_session", "entry_px", "can_enter",
            *[c for c in OWN_FEATURES if c in m["features"] or c == "adv_rank"], *label_cols, *CONTEXT_FEATURES]
    keep = list(dict.fromkeys(keep))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    feats, rows, day_cols, samples = None, 0, [], []
    for f in sorted(src.glob("matrix_*.parquet")):
        df = pd.read_parquet(f, columns=keep)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        hhmm = df["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
        df = df[(hhmm == cfg["decision_clock"]).to_numpy() & (df["session"] >= cfg["first_session"]).to_numpy()]
        if df.empty:
            continue
        df = df.reset_index(drop=True)
        spine = pd.DataFrame({"ticker": df["symbol"].astype(str).str.upper(),
                              "date": pd.to_datetime(df["session"]), "timestamp": df["timestamp"]})
        before = set(spine.columns)
        spine, _ = _join_calendar_macro_features(spine, earnings_mode=cfg["earnings_mode"])
        spine, _, _ = _join_regime_panel(spine, regime_panel)
        day_cols = [c for c in spine.columns if c not in before and c not in DAY_EXCLUDE
                    and not c.endswith(DAY_EXCLUDE_SUFFIX)]
        for c in day_cols:
            df[c] = pd.to_numeric(spine[c], errors="coerce").to_numpy("float32")
        df.to_parquet(out_dir / f"meta_{f.stem.split('_')[-1]}.parquet", index=False)
        rows += len(df)
        feats = [c for c in OWN_FEATURES if c in df.columns] + day_cols
        samples.append(hygiene_rows(df[["timestamp", *feats]], before=cfg["selection_end"], n=40_000, seed=rows))
    shutil.copy2(src / cfg["closes_file"], out_dir / cfg["closes_file"])
    sample = pd.concat(samples, ignore_index=True)
    hygiene = feature_hygiene(sample.sample(min(len(sample), cfg["hygiene"]["sample_rows"]), random_state=0), feats,
                              cfg["hygiene"])
    meta = {"unit": UNIT, "own_features": hygiene["kept"], "stack_features": STACK_FEATURES, "hygiene": hygiene,
            "features": STACK_FEATURES + hygiene["kept"], "arm_features": cfg["arms"], "config_hash": config_hash(cfg),
            "earnings_mode": cfg["earnings_mode"],
            "rows": rows, "note": "stack features are joined in the notebook from the base unit's out-of-fold scores"}
    write_json(out_dir / "bundle_manifest.json", meta)
    return {"rows": rows, "features": len(meta["features"])}


# ---------------------------------------------------------------------------
# Notebook: join the base unit's out-of-fold scores, then train with the shared recipe
# ---------------------------------------------------------------------------

def stack_scores(frame: pd.DataFrame, base_results: Path) -> pd.DataFrame:
    """Add within-decision ranks of the base unit's OUT-OF-FOLD scores (and their product)."""
    out = frame.copy()
    for short, variant in BASE_SCORES.items():
        p = base_results / variant / "oof.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: the {BASE_UNIT} unit must finish before Meta (same notebook run)")
        oof = pd.read_parquet(p, columns=["timestamp", "entity", "score"])
        oof["timestamp"] = pd.to_datetime(oof["timestamp"], utc=True)
        oof = oof.drop_duplicates(["timestamp", "entity"])
        out = out.merge(oof.rename(columns={"score": f"{short}_score"}), on=["timestamp", "entity"], how="left")
        out[f"{short}_xs_rank"] = out.groupby("timestamp")[f"{short}_score"].rank(pct=True).astype("float32")
    out["signal_agreement"] = (out["mom_xs_rank"] * out["htf_xs_rank"]).astype("float32")
    return out.drop(columns=[f"{s}_score" for s in BASE_SCORES])


def run(bundle_dir: Path, out_dir: Path, *, cfg: dict = CONFIG, **kw) -> dict[str, Any]:
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    meta = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    if meta["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"bundle built for config {meta['config_hash']}, this code is {config_hash(cfg)}: re-export")
    base_results = out_dir.parent / cfg["base_unit"]
    stacked = out_dir / "stacked_bundle"
    stacked.mkdir(parents=True, exist_ok=True)
    cover = []
    for f in sorted(bundle_dir.glob(cfg["bundle_glob"])):
        df = pd.read_parquet(f)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = stack_scores(df, base_results)
        cover.append(float(df["mom_xs_rank"].notna().mean()))
        df.to_parquet(stacked / f.name, index=False)
    if not cover or np.mean(cover) < 0.5:
        raise RuntimeError(f"base out-of-fold scores cover {np.mean(cover) if cover else 0:.0%} of Meta rows; "
                           f"expected most of them (did {cfg['base_unit']} run on the same folds?)")
    shutil.copy2(bundle_dir / cfg["closes_file"], stacked / cfg["closes_file"])
    write_json(stacked / "bundle_manifest.json", {**meta, "base_score_coverage": float(np.mean(cover))})
    return xsec.run(stacked, out_dir, cfg=cfg, **kw)
