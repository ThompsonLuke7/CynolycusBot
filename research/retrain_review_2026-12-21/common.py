"""Shared paths and loaders for the 2026-12-21 retrain review (imported results, never modified).

Every number in this folder is computed from the imported Colab results under
Data/research/retrain_results/<unit>/<stamp>/ plus local price stores. Nothing here trains or deploys.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RESULTS = REPO / "Data" / "research" / "retrain_results"
RUNS = {
    "spy_daytrader": RESULTS / "spy_daytrader" / "20261222T042229Z",
    "swing_30m": RESULTS / "swing_30m" / "20261222T042231Z",
    "momentum_htf_1h": RESULTS / "momentum_htf_1h" / "20261222T042250Z",
    "meta_ranker": RESULTS / "meta_ranker" / "20261222T042319Z",
    "spy_levels": RESULTS / "spy_levels" / "20261222T042324Z",
}
ET = "America/New_York"

# IC needed just to pay round-trip costs (research/retrain_audit_2026-12-14/ADVICE.md section 1).
# Proposed ship rule (same file, section 5, fixed before the run): holdout IC >= 2 x hurdle and > twin.
IC_HURDLE = {"swing_30m": 0.008, "momentum_L2_20": 0.006, "htf_PIV": 0.008, "meta_L2_20": 0.006,
             "meta_L1_20": 0.006}


def unit_config(unit: str) -> dict:
    from strategies.model_training.retrain.units import by_name
    import importlib
    return importlib.import_module(by_name(unit)["module"]).CONFIG


def load_oof(unit: str, variant: str, columns: list[str], *, start: str | None = None,
             end: str | None = None) -> pd.DataFrame:
    """Out-of-fold rows of one variant, reading only `columns` and (optionally) a UTC timestamp window."""
    path = RUNS[unit] / variant / "oof.parquet"
    dset = ds.dataset(path)
    filt = None
    if start is not None:
        filt = ds.field("timestamp") >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        f2 = ds.field("timestamp") < pd.Timestamp(end, tz="UTC")
        filt = f2 if filt is None else (filt & f2)
    df = dset.to_table(columns=columns, filter=filt).to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def et_clock(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(ET).dt.strftime("%H:%M")


def per_time_ic(df: pd.DataFrame, score: str, label: str, group: str = "timestamp") -> pd.Series:
    """Spearman rank correlation between `score` and `label` within each decision time (>= 5 names)."""
    d = df[[group, score, label]].dropna()
    d = d[d.groupby(group)[score].transform("size") >= 5]
    rs = d.groupby(group)[score].rank()
    rl = d.groupby(group)[label].rank()
    tmp = pd.DataFrame({group: d[group], "a": rs, "b": rl})
    tmp["ab"], tmp["aa"], tmp["bb"] = tmp.a * tmp.b, tmp.a ** 2, tmp.b ** 2
    g = tmp.groupby(group)
    n = g.size()
    sa, sb, sab, saa, sbb = g.a.sum(), g.b.sum(), g.ab.sum(), g.aa.sum(), g.bb.sum()
    cov = sab - sa * sb / n
    var = np.sqrt((saa - sa ** 2 / n) * (sbb - sb ** 2 / n))
    return (cov / var).replace([np.inf, -np.inf], np.nan).dropna()


def week_block_ci(diff: pd.Series, *, boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean of a per-decision series, resampling whole ISO weeks (decisions in a week share
    overlapping 10-20 session outcomes, so rows are not independent)."""
    idx = pd.to_datetime(diff.index, utc=True)
    weeks = idx.tz_convert(ET).strftime("%G-%V")
    sums = diff.groupby(weeks).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    k = len(sums)
    draws = rng.integers(0, k, size=(boot, k))
    s, c = sums["sum"].to_numpy()[draws].sum(1), sums["count"].to_numpy()[draws].sum(1)
    m = s / c
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
