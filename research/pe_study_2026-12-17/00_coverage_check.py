"""Which universe stocks have no P/E in the point-in-time data, and why (2026-12-17).

    .venv/bin/python research/pe_study_2026-12-17/00_coverage_check.py > research/pe_study_2026-12-17/00_coverage.txt

Reads panel_monthly_v2 (top 1,000 at each month-end 2017-01..2024-12) and classifies every row without an E/P by
the first missing input along the fundamentals-block@1 chain:
  1. no SEC filer mapped (CIK)            security -> filer map has no valid filer
  2. no quarter visible                   filer has no 10-Q/10-K quarter filed in the prior 400 days
                                          (foreign 20-F/40-F filers report half-yearly or yearly)
  3. no trailing-12-month earnings        quarters exist but four consecutive quarters do not line up
                                          (e.g. 16-week first quarters of 52/53-week retailers)
  4. no share count                       earnings exist, but no diluted/basic share count is tagged
                                          (multi-class companies tag shares per class)
  5. no market cap                        share count exists but the price anchor failed
Also: the share of universe dollar volume affected, the largest affected names, and whether the affected rows'
next-month returns differ from the covered rows' (a generalisation check: missing names cannot bias the IC among
covered names, but results only describe covered names).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FD = HERE.parents[1] / "Data" / "research" / "fundamentals"


def main() -> None:
    p = pd.read_parquet(FD / "panel_monthly_v2.parquet",
                        columns=["sec_id", "date", "in_universe", "cik", "row_avail", "ni_ttm", "shares", "mcap", "ep",
                                 "dv63", "xs_1m", "sic"])
    u = p[p["in_universe"] & p["date"].between("2017-01-01", "2024-12-31")].copy()
    miss = u["ep"].isna()
    reason = np.select(
        [u["cik"].isna(), u["row_avail"].isna(), u["ni_ttm"].isna(), u["shares"].isna(), u["mcap"].isna()],
        ["1 no SEC filer mapped", "2 no quarter visible (incl. foreign filers)", "3 no trailing-12m earnings",
         "4 no share count", "5 no market cap"], default="covered")
    u["reason"] = np.where(miss, reason, "covered")
    print(f"universe rows {len(u):,} ({u['date'].nunique()} month-ends); E/P missing on {miss.mean():.1%} of rows, "
          f"{u.loc[miss, 'dv63'].sum() / u['dv63'].sum():.1%} of dollar volume")
    t = u.groupby("reason").agg(rows=("sec_id", "size"), names=("sec_id", "nunique"), dv=("dv63", "sum"))
    t["share_rows"] = t["rows"] / len(u)
    t["share_dv"] = t["dv"] / u["dv63"].sum()
    print(t[["rows", "names", "share_rows", "share_dv"]].to_string(float_format=lambda x: f"{x:.3f}"))
    last = u[u["date"] == u["date"].max()]
    big = last[last["ep"].isna()].sort_values("dv63", ascending=False).head(30)
    print(f"\nlargest names without E/P on {last['date'].max().date()} (by 63-session median dollar volume):")
    print("  " + ", ".join(f"{r.sec_id} ({r.reason[0]})" for r in big.itertuples()))
    cov = u.loc[~miss, "xs_1m"].dropna()
    unc = u.loc[miss, "xs_1m"].dropna()
    print(f"\nnext-month excess return: covered rows mean {100 * cov.mean():+.2f}% (median {100 * cov.median():+.2f}%), "
          f"rows without E/P mean {100 * unc.mean():+.2f}% (median {100 * unc.median():+.2f}%)")


if __name__ == "__main__":
    main()
