"""context-block@2 (correlation sectors) vs the identity-sector candidate: where blanks fall, by year.

    .venv/bin/python research/sector_identity_2026-12-15/03_compare_blocks.py > research/sector_identity_2026-12-15/03_results.txt

Checklist #51 asks WHEN a column's blanks fall, not only its null rate: a regime-driven blank is an era
marker. The stock's own columns must be identical (they do not use sectors).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from signals.group_state import feature_block as FB  # noqa: E402

OLD = FB.OUT                                   # context-block@2 files (this script predates @3)
NEW = FB.OUT / "candidate_identity_sectors"
SECTOR_STOCK = list(FB.SECTOR_COLS.values()) + FB.VS_SECTOR_COLS + ["ctx_sector_code", "ctx_sector_margin"]
OWN = list(FB.STOCK_COLS.values())


def runs(blank: pd.Series) -> list[tuple[str, str, int]]:
    """Runs of >= 5 consecutive blank sessions."""
    b = blank.astype(int)
    grp = (b.diff() != 0).cumsum()
    out = []
    for _, g in b.groupby(grp):
        if g.iloc[0] == 1 and len(g) >= 5:
            out.append((str(g.index[0].date()), str(g.index[-1].date()), len(g)))
    return out


def main() -> None:
    om = pd.read_parquet(OLD / "context_block_v2_market.parquet").set_index("session")
    nm = pd.read_parquet(NEW / "context_block_v2_market.parquet").set_index("session")
    print(f"market rows: @2 {len(om):,}, candidate {len(nm):,}")
    for c in ("ctx_mkt_sectors_weak", "ctx_mkt_sectors_breakdown", "ctx_mkt_breadth20", "ctx_mkt_regime_votes"):
        if c not in om:
            continue
        print(f"\n{c}: blank sessions @2 {int(om[c].isna().sum())}, candidate {int(nm[c].isna().sum())}")
        print("  @2 runs >= 5:", runs(om[c].isna()))
        print("  candidate runs >= 5:", runs(nm[c].isna()))
        both = om[[c]].join(nm[[c]], rsuffix="_new").dropna()
        if len(both) > 10:
            print(f"  corr(@2, candidate) on {len(both):,} common sessions: {both.corr().iloc[0, 1]:+.3f}")
    yr = pd.DataFrame({"@2": om["ctx_mkt_sectors_weak"].isna().groupby(om.index.year).mean(),
                       "cand": nm["ctx_mkt_sectors_weak"].isna().groupby(nm.index.year).mean()})
    print("\nctx_mkt_sectors_weak blank share by year:\n", yr.round(3).T.to_string())

    cols = ["sec_id", "session", *OWN, *SECTOR_STOCK]
    o = pd.read_parquet(OLD / "context_block_v2_stock.parquet", columns=cols)
    n = pd.read_parquet(NEW / "context_block_v2_stock.parquet", columns=cols)
    print(f"\nstock rows: @2 {len(o):,}, candidate {len(n):,}")
    key = ["sec_id", "session"]
    o, n = o.sort_values(key).reset_index(drop=True), n.sort_values(key).reset_index(drop=True)
    same_rows = len(o) == len(n) and (o[key].to_numpy() == n[key].to_numpy()).all()
    own_same = same_rows and all(np.allclose(o[c], n[c], equal_nan=True) for c in OWN)
    print(f"same (sec_id, session) rows: {same_rows}; stock's own columns identical: {own_same}")
    yr_o, yr_n = o["session"].dt.year, n["session"].dt.year
    print("\nnull share by year (stock rows, all securities):")
    for c in SECTOR_STOCK:
        t = pd.DataFrame({"@2": o[c].isna().groupby(yr_o).mean(), "cand": n[c].isna().groupby(yr_n).mean()})
        print(f"  {c}\n", t.round(3).T.to_string())
    print("\nsector code shares (candidate, all rows):")
    inv = {v: k for k, v in FB.SECTOR_CODE.items()}
    print((n["ctx_sector_code"].map(inv).fillna("none").value_counts(normalize=True).round(3)).to_dict())
    xlc = n["ctx_sector_code"] == FB.SECTOR_CODE["XLC"]
    pre = n["session"] < pd.Timestamp("2018-09-01")
    print(f"XLC names before XLC has 50 sessions (to 2018-08): {int((xlc & pre).sum()):,} rows "
          f"({(xlc & pre).mean():.2%} of all); their vs-sector trend blank: "
          f"{n.loc[xlc & pre, 'ctx_stk_vs_sec_vs_sma50'].isna().mean():.0%}")


if __name__ == "__main__":
    main()
