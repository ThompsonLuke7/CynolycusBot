"""Why did 'hyperscalers' flag BREAKDOWN on 10-16 when AMZN barely fell? Per-stock view (description).

Runs group-state@1 on each member alone (min_members=1: breadth and lower-high become 0/1 for the
stock itself) next to the 7-name group, and each stock's drawdown from its 2026 high.
"""
from pathlib import Path

import pandas as pd

from signals.group_state import state as S
from signals.group_state.baskets import build_ai_trade_v1

REPO = Path(__file__).resolve().parents[2]
B = REPO / "Data/shared/bars/1d"
hs = build_ai_trade_v1()["subgroups"]["hyperscalers"]
bars = {t: S.load_bars(B / f"{t}.parquet", start="2024-06-01") for t in hs + ["SPY"]}
panel = S.build_panel(bars)
spy = panel["ret"]["SPY"]
grp = S.group_components(panel, hs, spy, min_members=5)
rows = []
for t in hs:
    c = S.group_components(panel, [t], spy, min_members=1)
    lvl = panel["lvl"][t]
    hi26 = lvl.loc["2026-01-01":"2026-10-06"].max()
    rows.append({"ticker": t,
                 "ret_10_06_to_11_20": lvl["2026-11-20"] / lvl["2026-10-06"] - 1,
                 "max_dd_from_2026_high": lvl.loc["2026-10-06":].min() / hi26 - 1,
                 "last_vs_2026_high": lvl.iloc[-1] / lvl.loc["2026-01-01":].max() - 1,
                 "state_10_16": c.loc["2026-10-16", "state"], "flags_10_16": c.loc["2026-10-16", "n_flags"],
                 "breakdown_days_10_07_on": int((c.loc["2026-10-07":, "state"] == "BREAKDOWN").sum()),
                 "sessions": int(len(c.loc["2026-10-07":]))})
t = pd.DataFrame(rows).set_index("ticker").sort_values("ret_10_06_to_11_20")
print("hyperscalers subgroup members (v4 mega_cap_platforms & AI themes):", hs)
print(t.round(3).to_string())
print("\ngroup (equal-weight of 7):", grp.loc["2026-10-16", ["state", "n_flags", "rel_slope20", "breadth20", "lower_high_share"]].to_dict())
