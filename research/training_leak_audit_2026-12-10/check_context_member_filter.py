"""Follow-up to audit_context_block 2025-01-22: is the sector difference only the loader's ">= 60 bars" filter?

load_research_bars keeps a stock when it has >= 60 bars from LOAD_FROM through the END of the cache, so a
young stock with < 60 bars at the decision date is still a sector member if it later reaches 60. Re-run the
cut build with the full build's stock set (no as-of filter): if the difference vanishes, that filter is the
only route, and the names below are the young members it let in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state import feature_block as fb

D = pd.Timestamp("2025-01-22")
out = Path(sys.argv[1])
bars, etfs, sec = fb.load_research_bars("2023-03-01")
sectors = pd.read_parquet(fb.SECTORS)
regime = pd.read_parquet(fb.REGIME) if fb.REGIME.exists() else None
full_s, _ = fb.build_block(bars, etfs, sectors, regime, start="2024-02-01", end="2025-02-28")
full_s = full_s[full_s["session"] == D].set_index("sec_id")
cut = {k: v.loc[v.index <= D] for k, v in bars.items()}
cut = {k: v for k, v in cut.items() if len(v)}            # same stock set, no as-of length filter
ecut = {k: v.loc[v.index <= D] for k, v in etfs.items()}
rcut = regime[pd.to_datetime(regime["date"]).dt.normalize() <= D] if regime is not None else None
ps, _ = fb.build_block(cut, ecut, sectors, rcut, start="2024-02-01", end=str(D.date()))
ps = ps[ps["session"] == D].set_index("sec_id")
common = ps.index.intersection(full_s.index)
a, b = ps.loc[common, fb.STOCK_FEATURES].astype(float), full_s.loc[common, fb.STOCK_FEATURES].astype(float)
diff = ((a - b).abs() > 1e-9) & ~(a.isna() & b.isna())
young = [k for k, v in bars.items() if (v.index <= D).sum() < 60 and (v.index <= D).sum() > 0]
res = {"rows_compared": int(len(common)), "rows_only_in_one": int(len(ps.index.symmetric_difference(full_s.index))),
       "cells_differing_without_asof_filter": int(diff.to_numpy().sum()),
       "young_stocks_at_D(<60 bars, in full set)": len(young), "examples": young[:10]}
print(json.dumps(res, indent=1))
(out / "context_member_filter_check.json").write_text(json.dumps(res, indent=1))
