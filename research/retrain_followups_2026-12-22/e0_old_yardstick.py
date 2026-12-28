"""E0 (descriptive): why the old models looked better. Pre-registration: 00_preregistration.md.

The live momentum and HTF boosters are scored on their own matrices (old 4H bars) for decision times from 2025-07-01
(their own test window). Each is measured with the yardstick it was built with, and with the new one; a one-line
volatility rule (atr_pct_14) gets the same treatment. Writes outputs/e0_old_yardstick.csv.

Run: .venv/bin/python -I research/retrain_followups_2026-12-22/e0_old_yardstick.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "retrain_review_2026-12-21"))
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.stats import spearmanr

from common import per_time_ic, week_block_ci

OUT = HERE / "outputs"
START = pd.Timestamp("2025-07-01", tz="UTC")
MODELS = {
    "momentum (live expansion_v1)": dict(
        matrix="strategies/momentum_expansion/data/processed/training_matrix_4h.parquet",
        booster="strategies/momentum_expansion/models/expansion_v1/expansion_xgb.json",
        manifest="strategies/momentum_expansion/models/expansion_v1/feature_manifest.json",
        strong=("fwd_max_return", 0.20)),
    "HTF (live htf_swing)": dict(
        matrix="strategies/multi_ticker_swing_htf/data/processed/training_matrix_4h.parquet",
        booster="strategies/multi_ticker_swing_htf/models/htf_swing_xgb.json",
        manifest="strategies/multi_ticker_swing_htf/models/feature_manifest.json",
        strong=("fwd_best_high_return", 0.15)),
}


def precision_at_10(df: pd.DataFrame, col: str, flag: str) -> float:
    top = df.sort_values(col, ascending=False).groupby("decision", sort=False).head(10)
    return float(top.groupby("decision")[flag].mean().mean())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, spec in MODELS.items():
        man = json.loads((REPO / spec["manifest"]).read_text())
        cols, target = man["feature_columns"], man["target_column"]
        src, thr = spec["strong"]
        need = list(dict.fromkeys(cols + ["timestamp", "ticker", target, "fwd_close_return", src, "atr_pct_14"]))
        df = pq.read_table(REPO / spec["matrix"], columns=need, filters=[("timestamp", ">=", START)]).to_pandas()
        df = df.reset_index() if "timestamp" not in df.columns else df
        booster = xgb.Booster()
        booster.load_model(str(REPO / spec["booster"]))
        if booster.num_features() != len(cols):
            raise RuntimeError(f"{spec['booster']}: {booster.num_features()} features vs manifest {len(cols)}")
        df["model"] = booster.predict(xgb.DMatrix(df[cols].astype(np.float32).to_numpy(), missing=np.nan,
                                                  feature_names=cols))
        et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
        # one decision = session x old 4H slot (illiquid names are stamped at their first print inside the slot)
        df["decision"] = et.dt.strftime("%Y-%m-%d") + np.where(et.dt.hour < 14, " 14:00", " 16:00")
        df["strong"] = (df[src] >= thr).astype(float)
        df = df.dropna(subset=["model", target, "fwd_close_return", "atr_pct_14"])
        dec_ts = pd.to_datetime(df["decision"].str[:10]).dt.tz_localize("UTC") + pd.to_timedelta(
            np.where(df["decision"].str.endswith("14:00"), 19, 21), unit="h")
        df["dts"] = dec_ts.to_numpy()
        for who in ("model", "atr_pct_14"):
            r = {"model": name, "score": "the model" if who == "model" else "volatility rule (atr_pct_14)",
                 "rows": len(df), "decisions": df["decision"].nunique(), "own_target": target,
                 "pooled_spearman_own_target": spearmanr(df[who], df[target]).statistic}
            for lab, key in ((target, "ic_own_target"), ("fwd_close_return", "ic_close_return")):
                ic = per_time_ic(df, who, lab, group="dts")
                lo, hi = week_block_ci(ic)
                r[key], r[key + "_lo"], r[key + "_hi"] = ic.mean(), lo, hi
            r["precision_at_10_strong"] = precision_at_10(df, who, "strong")
            r["base_rate_strong"] = float(df["strong"].mean())
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del df
    pd.DataFrame(rows).to_csv(OUT / "e0_old_yardstick.csv", index=False)
    print("wrote", OUT / "e0_old_yardstick.csv")


if __name__ == "__main__":
    main()
