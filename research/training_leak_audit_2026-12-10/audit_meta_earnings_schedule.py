"""Is the far-off days_to_earnings signal knowable at the decision, or is it the realized schedule?

Report dates are recovered from the bundle itself (session + days_to, session - days_since). A point-in-time
projection of the next report is last year's same-quarter report + 364 days (same weekday; companies keep
their calendar). deviation = realized - projected: the part of days_to that was not knowable before the date
was announced. Within each 16:00 decision, rank IC of deviation vs the labels, by how far off the report is.
Also: no-earnings names vs covered names inside the same decision (stocks only), the survivorship route.

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_earnings_schedule.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE = Path("Data/retrain_kit/cynolycus_retrain/bundles/meta_ranker")
COLS = ["symbol", "session", "days_to_earnings", "days_since_earnings", "y_L1_20", "y_L2_20", "fret_20", "can_enter"]
YS = ("y_L2_20", "y_L1_20", "fret_20")


def ic(df: pd.DataFrame, x: str, y: str, min_n: int = 30) -> dict:
    r = df.groupby("session").apply(lambda g: g[x].rank().corr(g[y].rank()) if len(g) >= min_n else np.nan).dropna()
    return {"mean_ic": round(float(r.mean()), 4), "t": round(float(r.mean() / r.std() * np.sqrt(len(r))), 2), "sessions": int(len(r))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    df = pd.concat([pd.read_parquet(p, columns=COLS) for p in sorted(BUNDLE.glob("meta_20*.parquet"))], ignore_index=True)
    df = df[df["can_enter"].astype(bool) & df["fret_20"].notna()].copy()
    df["session"] = pd.to_datetime(df["session"]).dt.normalize()
    # report dates per symbol, from both sides
    nxt = (df["session"] + pd.to_timedelta(df["days_to_earnings"], unit="D")).where(df["days_to_earnings"].notna())
    prv = (df["session"] - pd.to_timedelta(df["days_since_earnings"], unit="D")).where(df["days_since_earnings"].notna())
    rep = pd.concat([pd.DataFrame({"symbol": df["symbol"], "r": nxt}), pd.DataFrame({"symbol": df["symbol"], "r": prv})]).dropna()
    rep = rep.drop_duplicates().sort_values(["symbol", "r"])
    # last year's report closest to r - 364 within +-21 days
    proj = {}
    for sym, g in rep.groupby("symbol"):
        dates = g["r"].to_numpy()
        for r in dates:
            tgt = r - np.timedelta64(364, "D")
            k = np.argmin(np.abs(dates - tgt))
            if abs((dates[k] - tgt) / np.timedelta64(1, "D")) <= 21:
                proj[(sym, r)] = dates[k] + np.timedelta64(364, "D")
    df["next_date"] = nxt
    keys = list(zip(df["symbol"], df["next_date"]))
    df["projected"] = pd.to_datetime([proj.get(k, pd.NaT) for k in keys])
    df["deviation"] = (df["next_date"] - df["projected"]).dt.days
    df["projected_days_to"] = (df["projected"] - df["session"]).dt.days
    res = {"rows": int(len(df)), "rows_with_next_date": int(df["next_date"].notna().sum()),
           "rows_with_projection": int(df["projected"].notna().sum())}
    for lo, hi in ((0, 7), (8, 14), (15, 28), (29, 56), (57, 120)):
        sub = df[df["days_to_earnings"].between(lo, hi) & df["deviation"].notna()]
        res[f"days_to_{lo}_{hi}"] = {
            "rows": int(len(sub)),
            "abs_deviation_median_days": float(sub["deviation"].abs().median()),
            "share_abs_dev_over_7d": round(float((sub["deviation"].abs() > 7).mean()), 4),
            "deviation_ic": {y: ic(sub, "deviation", y) for y in YS},
            "projected_days_to_ic": {y: ic(sub, "projected_days_to", y) for y in YS},
            "realized_days_to_ic": {y: ic(sub, "days_to_earnings", y) for y in YS},
        }
        print(lo, hi, json.dumps(res[f"days_to_{lo}_{hi}"]), flush=True)
    # survivorship: inside the same decision, names with no earnings value ever vs the rest
    cov = df.groupby("symbol")[["days_to_earnings", "days_since_earnings"]].apply(lambda g: bool(g.notna().any().any()))
    df["no_cov"] = (~df["symbol"].map(cov)).astype(float)
    gaps = {}
    for y in YS:
        per = df.groupby("session").apply(lambda g: g.loc[g["no_cov"] == 1, y].mean() - g.loc[g["no_cov"] == 0, y].mean()
                                          if (g["no_cov"] == 1).sum() >= 5 else np.nan).dropna()
        gaps[y] = {"mean_gap": round(float(per.mean()), 5), "t": round(float(per.mean() / per.std() * np.sqrt(len(per))), 2),
                   "sessions": int(len(per))}
    res["no_coverage_within_session"] = {"share_rows": round(float(df["no_cov"].mean()), 4), "label_gap_vs_covered": gaps}
    print(json.dumps(res["no_coverage_within_session"]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta_earnings_schedule_summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
