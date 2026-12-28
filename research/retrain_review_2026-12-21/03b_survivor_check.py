"""Diagnostic for 03_live_vs_new.py: is the matched (survivor-only) subset representative of the PIT holdout?

The live models' matrices hold only names alive in 2026-06, so 03's join keeps survivors. This prints the new
model's holdout IC and all-names mean outcome on all PIT rows vs matched vs unmatched rows (every-4h clocks).

    .venv/bin/python -I research/retrain_review_2026-12-21/03b_survivor_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

import pandas as pd

from common import OUT, et_clock, load_oof, per_time_ic, unit_config, week_block_ci

lv = importlib.import_module("03_live_vs_new")


def main() -> None:
    cfg = unit_config("momentum_htf_1h")
    rows = []
    for variant in lv.LIVE:
        lab = cfg["labels"][variant]
        cols = ["timestamp", "entity", "session", "can_enter", lab["outcome"], lab["report_label"], "score", "control"]
        new = load_oof("momentum_htf_1h", variant, cols, start=lv.HOLDOUT_START)
        new["slot"] = et_clock(new["timestamp"])
        new = new[new["slot"].isin(["14:00", "16:00"])]
        live = lv.live_scores(lv.LIVE[variant])[["entity", "session", "slot"]].assign(matched=True)
        new = new.merge(live, on=["entity", "session", "slot"], how="left")
        new["matched"] = new["matched"].fillna(False).astype(bool)
        for part, d in (("all PIT rows", new), ("matched (survivors)", new[new.matched]),
                        ("unmatched", new[~new.matched])):
            ic = per_time_ic(d, "score", lab["report_label"])
            tw = per_time_ic(d, "control", lab["report_label"])
            lo, hi = week_block_ci(ic)
            rows.append({"variant": variant, "rows": part, "n": len(d), "names": d.entity.nunique(),
                         "ic_new": ic.mean(), "ic_lo": lo, "ic_hi": hi, "ic_twin": tw.mean(),
                         "all_names_mean_outcome_pct": d[d.can_enter.astype(bool)].groupby("timestamp")[lab["outcome"]].mean().mean() * 100})
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(OUT / "survivor_check.csv", index=False)


if __name__ == "__main__":
    main()
