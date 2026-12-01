"""Standard training report on the SPY walk-forward scores (demo of strategies/model_training/training_report.py).

    PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/04_training_report_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from strategies.model_training.training_report import ReportConfig, build_report  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "training_report"
WINDOWS = [("2022-06-13", "2022-06-17 23:59"), ("2024-08-05", "2024-08-09 23:59"), ("2026-03-09", "2026-03-13 23:59")]


def main() -> int:
    oof = pd.read_parquet(REPO / "Data/research/spy_regime_replay/oof_scores.parquet")
    oof["timestamp"] = pd.to_datetime(oof["timestamp"], utc=True)
    m = pd.read_parquet(REPO / "Data/processed/spy/training_export/spy_daytrader_context_matrix.parquet",
                        columns=["timestamp", "raw_open", "raw_high", "raw_low", "raw_close", "long_swing_label", "short_swing_label"])
    m["timestamp"] = pd.to_datetime(m["timestamp"], utc=True)
    d = oof.merge(m, on="timestamp")
    price = d.set_index(d["timestamp"].dt.tz_convert("America/New_York"))[["raw_open", "raw_high", "raw_low", "raw_close"]]
    price.columns = ["open", "high", "low", "close"]
    price.index = price.index.tz_convert("UTC")
    for side, top in (("long", 0.149), ("short", 0.094)):
        pred = pd.DataFrame({"timestamp": d["timestamp"], "entity": "SPY", "score": d[f"score_{side}"],
                             "label": d[f"{side}_swing_label"].astype(float), "split": "fold" + d["fold"].astype(str)})
        res = build_report(pred, OUT / side, ReportConfig(module=f"spy_{side}_walkforward", top_frac=top),
                           price=price, windows=[(pd.Timestamp(a, tz="America/New_York").tz_convert("UTC"),
                                                  pd.Timestamp(b, tz="America/New_York").tz_convert("UTC")) for a, b in WINDOWS],
                           n_examples=2)
        o = res["overall"]
        print(side, {k: round(v, 3) if isinstance(v, float) else v for k, v in o.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
