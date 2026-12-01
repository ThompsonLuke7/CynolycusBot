"""Pre-registered next variant after H1's MEASURED null (PREREG.md "If H1 fails"): a state with only
F_trend and F_breadth. BREAKDOWN2 = F_trend AND F_breadth; every other known state = NORMAL.
Same groups, outcomes, statistics and pass rule as H1 (03_historical_test.py), validation only.
If this also fails, the class "price-only group state predicts continuation" is exhausted for the
1-4 week horizon (PREREG).

    PYTHONPATH=. .venv/bin/python research/group_state_2026-11-30/05_variant_trend_breadth.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("hist", HERE / "03_historical_test.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
S = H.S


def group_rows_with_flags(panel, groups, sessions, spy_ret, fwd, s_fwd):
    rows, cache = [], {}
    for (fam, gid, m), mem in groups.items():
        if m not in cache:
            end = m + pd.offsets.MonthBegin(1)
            in_m = sessions[(sessions >= m) & (sessions < end)]
            i0 = max(0, sessions.get_loc(in_m[0]) - H.LOOKBACK) if len(in_m) else 0
            cache[m] = (in_m, sessions[i0: sessions.get_loc(in_m[-1]) + 1] if len(in_m) else in_m)
        in_m, span = cache[m]
        if not len(in_m):
            continue
        sub = {k: v.loc[span, mem] for k, v in panel.items()}
        c = S.group_components(sub, mem, spy_ret.loc[span], min_members=20).loc[in_m]
        for h in H.HORIZONS:
            g = fwd[h].loc[in_m, mem]
            c[f"fwd{h}"] = g.mean(axis=1).where(g.notna().sum(axis=1) >= 20) - s_fwd[h].loc[in_m]
        known = c[["rel_vs_sma50", "rel_slope20", "breadth20"]].notna().all(axis=1)
        c["state"] = np.where(~known, "UNKNOWN", np.where(c["F_trend"] & c["F_breadth"], "BREAKDOWN", "NORMAL"))
        c["family"], c["group_id"], c["month"] = fam, gid, m
        rows.append(c[["family", "group_id", "month", "state", "fwd10", "fwd20"]])
    return pd.concat(rows).rename_axis("session").reset_index()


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
    rows = group_rows_with_flags(panel, groups, sessions, spy_ret, fwd, s_fwd)
    res = {"variant": "BREAKDOWN2 = F_trend & F_breadth (PREREG next variant)"}
    for fam in ("B", "A"):
        H.log(f"H1 variant family {fam}")
        res[f"H1v_{fam}"] = H.h1(rows, sessions, fam)
    (H.OUT / "05_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
