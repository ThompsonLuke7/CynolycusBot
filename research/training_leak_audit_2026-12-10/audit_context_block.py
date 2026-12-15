"""Context block (ctx_* arm of every unit): does a session's row use bars after that session?

Builds `signals.group_state.feature_block.build_block` once on all bars and once per test date on bars that
stop at that date (stocks, ETFs and the regime table); that date's stock rows and market row must match.
Test dates are mid-month, so a monthly membership that peeked inside its own month would show up.
Also compares the full build's rows with the stored block the bundles joined.

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_context_block.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state import feature_block as fb

DATES = ["2024-03-14", "2025-01-22", "2025-08-13", "2026-04-15"]
LOAD_FROM = "2023-03-01"
START = "2024-02-01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bars, etfs, sec = fb.load_research_bars(LOAD_FROM)
    sectors = pd.read_parquet(fb.SECTORS)
    regime = pd.read_parquet(fb.REGIME) if fb.REGIME.exists() else None
    print(f"loaded {len(bars)} stocks", flush=True)
    full_s, full_m = fb.build_block(bars, etfs, sectors, regime, start=START)
    full_s = full_s.set_index(["sec_id", "session"])
    full_m = full_m.set_index("session")
    s_cols, m_cols = fb.STOCK_FEATURES, [c for c in full_m.columns if c.startswith("ctx_")]
    s_scale = full_s[s_cols].astype(float).std()
    m_scale = full_m[m_cols].astype(float).std()
    res = {}
    for d in DATES:
        D = pd.Timestamp(d)
        cut = {k: v.loc[v.index <= D] for k, v in bars.items()}
        cut = {k: v for k, v in cut.items() if len(v) >= 60}
        ecut = {k: v.loc[v.index <= D] for k, v in etfs.items()}
        rcut = regime[pd.to_datetime(regime["date"]).dt.normalize() <= D] if regime is not None else None
        ps, pm = fb.build_block(cut, ecut, sectors, rcut, start=START, end=d)
        ps = ps[ps["session"] == D].set_index("sec_id")
        fs = full_s.xs(D, level="session")
        common = ps.index.intersection(fs.index)
        a, b = ps.loc[common, s_cols].astype(float), fs.loc[common, s_cols].astype(float)
        one_nan = (a.isna() ^ b.isna())
        diff = ((a - b).abs() / s_scale.where(s_scale > 0, 1.0)).where(~(a.isna() & b.isna()), 0.0)
        diff = diff.mask(one_nan, np.inf)
        a_m = pm.set_index("session").loc[D, m_cols].astype(float)
        b_m = full_m.loc[D, m_cols].astype(float)
        dm = ((a_m - b_m).abs() / m_scale.where(m_scale > 0, 1.0)).where(~(a_m.isna() & b_m.isna()), 0.0)
        dm[a_m.isna() ^ b_m.isna()] = np.inf
        res[d] = {"stocks_compared": int(len(common)), "rows_only_in_one": int(len(ps.index.symmetric_difference(fs.index))),
                  "stock_features_differing": {c: {"rows": int((diff[c] > 1e-6).sum()), "worst_sd": float(diff[c].replace(np.inf, 1e9).max())}
                                               for c in s_cols if (diff[c] > 1e-6).any()},
                  "market_features_differing": {c: float(v) for c, v in dm.items() if v > 1e-6}}
        print(d, json.dumps(res[d])[:800], flush=True)
    stored_s = pd.read_parquet(fb.OUT / "context_block_v1_stock.parquet")
    stored_s["session"] = pd.to_datetime(stored_s["session"])
    stored_s = stored_s.set_index(["sec_id", "session"])
    common = stored_s.index.intersection(full_s.index)
    common = common[common.get_level_values("session") < pd.Timestamp("2026-05-15")]
    sd = ((stored_s.loc[common, s_cols].astype(float) - full_s.loc[common, s_cols].astype(float)).abs() / s_scale)
    res["stored_vs_fresh"] = {"rows": int(len(common)), "share_rows_over_0.01sd": {c: float((sd[c] > 0.01).mean()) for c in s_cols}}
    (args.out / "context_block_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["stored_vs_fresh"]), flush=True)


if __name__ == "__main__":
    main()
