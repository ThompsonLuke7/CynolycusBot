"""H4 rerun after the stock_components coverage fix (2026-12-01; PREREG deviation log).

stock_components counted sessions before a listing (or without a bar) as flat zero-return history, so a
recently listed stock had a full 50-session trend and capture ratios like -195. H4's members only needed
40 of 60 traded sessions before the month, so some had less than 50 sessions of real history. This reruns
H4 exactly as 03_historical_test.py does (same data, groups, outcomes, statistics, placebo, seed), with the
fixed function. Group-level states are unaffected, so the sector rows saved by 03 are reused.

    PYTHONPATH=. .venv/bin/python research/group_state_2026-11-30/06_h4_coverage_fix.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("hist", HERE / "03_historical_test.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
S = H.S


def main() -> int:
    H.log("data (as in 03)")
    bars, spy = H.load_all()
    sessions = spy.loc["2016-01-01":"2026-09-30"].index
    spy_ret = spy["close"].pct_change().reindex(sessions)
    months = pd.date_range("2017-01-01", "2026-05-01", freq="MS")
    liquid = H.monthly_liquid(bars, sessions, months)
    names = sorted(set().union(*liquid.values()))
    bars = {t: bars[t] for t in names}
    panel = {k: v.reindex(sessions) for k, v in S.build_panel(bars).items()}
    fwd, s_fwd = {}, {}
    for h in H.HORIZONS:
        fwd[h], s_fwd[h] = H.forward_returns(bars, sessions, spy, h)
    groups = H.build_groups(panel, liquid, months, sessions, spy_ret)
    rows = pd.read_parquet(H.OUT / "03_group_rows.parquet")
    H.log("H4 with the coverage-fixed stock components")
    res = {"note": "H4 rerun, stock_components coverage fix 2026-12-01; otherwise identical to 03",
           "H4": H.h4(panel, rows, liquid, groups, sessions, spy_ret, fwd, s_fwd)}
    old = json.loads((H.OUT / "03_results.json").read_text())["H4"]
    res["H4_before_fix"] = {k: old[k] for k in ("n_rows", "diff", "ci", "placebo_pct", "by_block", "neg_blocks")}
    (H.OUT / "06_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
