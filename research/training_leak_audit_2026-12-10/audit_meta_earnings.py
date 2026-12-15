"""Does Meta's earnings block carry future information through the realized report schedule?

days_to_earnings is the distance to the ACTUAL next report (up to 120 days), and NaN when none follows.
Two routes for future information:
  1. Survivorship: Yahoo's bulk calendar drops delisted names, so a name with no earnings rows at all is
     one that later disappeared. Live, every traded name has rows.
  2. Schedule: days_to + days_since = the realized quarter gap. A gap longer than usual is a report pushed
     back, which is known to precede worse news (Johnson & So 2018), and at a far-off decision it was not
     yet announced.
Reads the kit's Meta bundle only.

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_earnings.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE = Path("Data/retrain_kit/cynolycus_retrain/bundles/meta_ranker")
COLS = ["timestamp", "symbol", "session", "days_to_earnings", "days_since_earnings", "y_L1_20", "y_L2_20", "fret_20", "can_enter"]


def label_stats(d: pd.DataFrame) -> dict:
    return {"rows": int(len(d)), "y_L1_20": round(float(d["y_L1_20"].mean()), 4),
            "y_L2_20": round(float(d["y_L2_20"].mean()), 4), "fret_20_mean": round(float(d["fret_20"].mean()), 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    df = pd.concat([pd.read_parquet(p, columns=COLS) for p in sorted(BUNDLE.glob("meta_20*.parquet"))], ignore_index=True)
    df = df[df["can_enter"].astype(bool) & df["fret_20"].notna()]
    df["session"] = pd.to_datetime(df["session"])
    last = df.groupby("symbol")["session"].max()
    end = df["session"].max()
    gone = set(last[last < end - pd.Timedelta(days=45)].index)  # left the universe or stopped trading well before the end
    has_any = df.groupby("symbol")[["days_to_earnings", "days_since_earnings"]].apply(lambda g: g.notna().any().any())
    no_rows = set(has_any[~has_any].index)
    df["no_earn_name"] = df["symbol"].isin(no_rows)
    df["gone"] = df["symbol"].isin(gone)
    res = {"rows": int(len(df)), "symbols": int(df["symbol"].nunique()),
           "symbols_without_any_earnings_value": len(no_rows),
           "of_those_gone_before_end": len(no_rows & gone),
           "gone_symbols": len(gone), "gone_symbols_without_earnings": len(no_rows & gone)}
    res["by_name_coverage"] = {"no_earnings_names": label_stats(df[df["no_earn_name"]]),
                               "names_with_earnings": label_stats(df[~df["no_earn_name"]])}
    # Rows in names WITH coverage where the next report is missing although one was due (days_since <= 100)
    m = ~df["no_earn_name"]
    stop = m & df["days_to_earnings"].isna() & df["days_since_earnings"].between(0, 100)
    res["next_report_missing_while_due"] = {"share_of_covered_rows": round(float(stop[m].mean()), 4),
                                            "rows": label_stats(df[stop]), "rest": label_stats(df[m & ~stop])}
    # Schedule: realized gap vs labels, split by how far off the next report is
    both = df[m & df["days_to_earnings"].notna() & df["days_since_earnings"].notna()].copy()
    both["gap"] = both["days_to_earnings"] + both["days_since_earnings"]
    out = {}
    for lo, hi in ((0, 14), (15, 34), (35, 120)):
        sub = both[both["days_to_earnings"].between(lo, hi)]
        rho = {}
        for y in ("y_L2_20", "fret_20", "y_L1_20"):
            # per-session rank correlation, averaged (the model ranks within a decision)
            r = sub.groupby("session").apply(lambda g: g["gap"].rank().corr(g[y].rank()) if len(g) > 30 else np.nan)
            rho[y] = {"mean_ic": round(float(r.mean()), 4), "t": round(float(r.mean() / r.std() * np.sqrt(r.notna().sum())), 2),
                      "sessions": int(r.notna().sum())}
        long_gap = sub["gap"] > 98
        out[f"days_to_{lo}_{hi}"] = {"rows": int(len(sub)), "gap_ic": rho, "gap_over_98d_share": round(float(long_gap.mean()), 4),
                                     "gap_over_98d": label_stats(sub[long_gap]), "gap_le_98d": label_stats(sub[~long_gap])}
    res["schedule_gap"] = out
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta_earnings_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
