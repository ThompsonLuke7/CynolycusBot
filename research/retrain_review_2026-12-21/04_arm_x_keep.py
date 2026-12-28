"""Apply the pre-set arm-X keep rule to the cross-sectional units (momentum/HTF, Meta, 30m swing).

The kit states the rule (results.json `arm_rule`, retraining plan, fixed before any run) but only the SPY unit
computes a verdict. Rule, on the SELECTION window only:
  1. mean per-decision IC(X) - IC(base) > 0 with a week-block bootstrap 95% CI clear of 0,
  2. IC(X) > IC(X's shuffled-label twin),
  3. IC(X) > IC(base) in >= 2/3 of selection calendar years.
IC = rank correlation of score with the variant's report label within each decision time, all rows (same as
01_scorecard.py). Writes outputs/arm_x_keep.csv.

Run: .venv/bin/python -I research/retrain_review_2026-12-21/04_arm_x_keep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import pandas as pd

from common import OUT, load_oof, per_time_ic, unit_config, week_block_ci

PAIRS = [("momentum_htf_1h", "momentum_L2_20"), ("momentum_htf_1h", "htf_PIV"), ("meta_ranker", "meta_L2_20"),
         ("meta_ranker", "meta_L1_20"), ("swing_30m", "long"), ("swing_30m", "short")]


def selection_ic(unit: str, variant: str, cfg: dict) -> pd.DataFrame:
    label = cfg["labels"][variant]["report_label"]
    starts = cfg["folds"]["starts"] + [cfg["folds"]["end"]]
    sel = pd.Timestamp(cfg["selection_end"], tz="UTC")
    out = []
    for a, b in zip(starts[:-1], starts[1:]):
        if pd.Timestamp(a, tz="UTC") >= sel:
            break
        b = min(pd.Timestamp(b, tz="UTC"), sel)
        cols = ["timestamp", "entity", "score", "control", label]
        base = load_oof(unit, variant, cols, start=a, end=str(b.date()))
        x = load_oof(unit, f"{variant}__X", ["timestamp", "entity", "score", "control"], start=a, end=str(b.date()))
        x = x.rename(columns={"score": "score_x", "control": "control_x"})
        d = base.merge(x, on=["timestamp", "entity"], how="inner")
        out.append(pd.DataFrame({"base": per_time_ic(d, "score", label), "x": per_time_ic(d, "score_x", label),
                                 "x_twin": per_time_ic(d, "control_x", label)}))
        del base, x, d
    return pd.concat(out).dropna()


def main() -> None:
    rows = []
    for unit, variant in PAIRS:
        cfg = unit_config(unit)
        ic = selection_ic(unit, variant, cfg)
        diff = ic["x"] - ic["base"]
        lo, hi = week_block_ci(diff)
        years = pd.to_datetime(ic.index, utc=True).year
        by_year = ic.groupby(years)[["base", "x"]].mean()
        share = float((by_year["x"] > by_year["base"]).mean())
        r = {"variant": variant, "decisions": len(ic), "ic_base": ic["base"].mean(), "ic_x": ic["x"].mean(),
             "ic_x_twin": ic["x_twin"].mean(), "diff": diff.mean(), "diff_lo": lo, "diff_hi": hi,
             "years": len(by_year), "year_share_x_better": share,
             "rule1_ci": lo > 0, "rule2_twin": ic["x"].mean() > ic["x_twin"].mean(), "rule3_years": share >= 2 / 3}
        r["keep"] = bool(r["rule1_ci"] and r["rule2_twin"] and r["rule3_years"])
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "arm_x_keep.csv", index=False)
    print("wrote", OUT / "arm_x_keep.csv")


if __name__ == "__main__":
    main()
