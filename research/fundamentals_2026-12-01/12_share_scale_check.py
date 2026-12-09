"""Experiment 09b: do share-count scale errors change any fundamentals verdict?

    .venv/bin/python research/fundamentals_2026-12-01/12_share_scale_check.py > research/fundamentals_2026-12-01/12_results.txt

Found while answering the user's P/E question (11_results): some SEC filings tag share counts at the wrong scale
(GRMN 2016 10-K: 189,343 diluted shares, so market cap $9.8M not $9.8B, P/E 0.02), and ADRs carry ordinary-share
counts (BABA). Every market-cap ratio (E/P, B/M, FCF yield, EBIT/EV, size) inherits the error, and so does share
issuance (log change in shares). This re-runs the headline verdicts with the flagged rows removed:
  * fstats.share_scale_flag (point-in-time: implied shares > 3x off the security's own trailing-12-month median);
  * a full-sample variant (> 3x off the security's whole-panel median; look-ahead, diagnosis only) that also catches
    errors in a security's first rows;
  * issuance set to NaN where |log share change| > ln(20) in both variants (a 20x share change in a year is a
    data error or a reverse split, not issuance).
Not a new test: same panel, universe, decisions and statistics as experiments 02 (03_*) and 03 (04_*).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date, share_scale_flag

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"
spec = importlib.util.spec_from_file_location("screen04", HERE / "04_quality_value_screen.py")
screen04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen04)

FEATS = ["ep", "bm", "fcfp", "ebit_ev", "sp", "value", "qmj", "roe", "fcf_margin", "issuance", "buffett"]


def screen_ic(u: pd.DataFrame) -> pd.DataFrame:
    u = screen04.add_composites(u.copy())
    rows = []
    for f in FEATS:
        r = {"feature": f}
        for h in ("1m", "12m"):
            st = block_stats(ic_per_date(u, f, f"xs_{h}"), h)
            r[f"ic_{h}"], r[f"t_{h}"] = st["mean"], st["t"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("feature")


def cyclical_ep(u: pd.DataFrame) -> dict:
    pos = u[u["ep"] > 0]
    out = {}
    for h in ("3m", "12m"):
        c = ic_per_date(pos[pos["cyclical_sic"] == 1], "ep", f"xs_{h}")
        o = ic_per_date(pos[pos["cyclical_sic"] == 0], "ep", f"xs_{h}")
        out[h] = block_stats((c - o).dropna(), h)
    return out


def main() -> None:
    p = pd.read_parquet(PANEL)
    p["flag_pit"] = share_scale_flag(p)
    p["flag_full"] = share_scale_flag(p, pit=False)
    base = p["in_universe"] & p["mcap"].notna()
    val = base & p["date"].between("2017-01-01", "2024-12-31")
    print(f"validation universe rows {val.sum():,}")
    for f in ("flag_pit", "flag_full"):
        g = p[val & p[f]]
        print(f"  {f}: {len(g):,} rows ({len(g) / val.sum():.2%}), {g['sec_id'].nunique()} securities; "
              f"top symbols: {', '.join(g['symbol'].astype(str).value_counts().head(12).index)}")
    big_iss = val & (p["issuance"].abs() > np.log(20))
    print(f"  |issuance| > ln 20: {big_iss.sum()} rows")
    pe = p["mcap"] / p["ni_ttm"].where(p["ni_ttm"] > 0)
    for lo, hi in ((0, 3), (0, 5), (100, np.inf)):
        m = val & pe.ge(lo) & pe.lt(hi)
        print(f"  P/E in [{lo}, {hi}): {m.sum()} rows, flagged pit {(m & p['flag_pit']).sum()}, "
              f"full {(m & p['flag_full']).sum()}")

    variants = {"original": p[val].copy()}
    for f in ("flag_pit", "flag_full"):
        c = p[val & ~p[f]].copy()
        c.loc[c["issuance"].abs() > np.log(20), "issuance"] = np.nan
        variants[f"drop {f}"] = c

    print("\n=== Screen ICs (experiment 03 definitions), validation 2017-2024 ===")
    tabs = {k: screen_ic(v) for k, v in variants.items()}
    out = pd.concat(tabs, axis=1)
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        print(out.to_string())

    print("\n=== Cyclical E/P (experiment 02), decisions 2017-01..2025-08, IC cyclical minus other ===")
    full = base & p["date"].between("2017-01-01", "2025-08-31")
    for k, f in (("original", None), ("drop flag_pit", "flag_pit"), ("drop flag_full", "flag_full")):
        u = p[full & ~p[f]] if f else p[full]
        st = cyclical_ep(u)
        print(f"  {k:<16} " + "   ".join(fmt(h, s, 4) for h, s in st.items()))


if __name__ == "__main__":
    main()
