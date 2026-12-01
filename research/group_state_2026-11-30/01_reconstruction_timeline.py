"""Descriptive look at the reconstructed group-state history (rule frozen before this ran).

NOT evidence: the AI basket is a hand-picked narrative group and the 2026-10/11 episode is inside
the sealed window. It shows how the frozen rule behaved, and catches bugs.
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
h = pd.read_parquet(REPO / "Data/research/group_state_shadow/reconstructed_history.parquet")
h["session"] = pd.to_datetime(h["session"])
core = h[h["group"] == "ai_core"].set_index("session").sort_index()
spy = pd.read_parquet(REPO / "Data/shared/bars/1d/SPY.parquet")
spy.index = pd.to_datetime(spy["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
spy = spy[~spy.index.duplicated(keep="last")]["close"].sort_index()

rel = (1 + core["group_ret"].fillna(0)).cumprod() / (spy.reindex(core.index) / spy.reindex(core.index).iloc[0])
core["fwd20_rel"] = rel.shift(-20) / rel - 1           # description only: realised next-20-session relative move
print("ai_core state counts 2024-06..2026-11:", core["state"].value_counts().to_dict())
print("\nmean next-20-session relative move by state (in-sample, overlapping, hand-picked group):")
print(core.groupby("state")["fwd20_rel"].agg(["count", "mean", "median"]).round(4).to_string())

print("\nai_core weekly snapshot, Aug-Nov 2026:")
w = core.loc["2026-08-01":].resample("W-FRI").last()
print(w[["state", "n_flags", "rel_slope20", "breadth20", "capture_asym20", "lower_high_share", "state_qqq"]].round(3).to_string())

first = {}
for g, d in h[h["session"] >= "2026-08-01"].groupby("group"):
    d = d.set_index("session").sort_index()
    b = d.index[d["state"] == "BREAKDOWN"]
    first[g] = {"state_10_06": d.loc["2026-10-06", "state"] if pd.Timestamp("2026-10-06") in d.index else None,
                "first_breakdown_after_08_01": str(b[0].date()) if len(b) else None,
                "first_breakdown_after_10_06": str(b[b > "2026-10-06"][0].date()) if (b > "2026-10-06").any() else None}
print("\nfirst BREAKDOWN per group:"); print(pd.DataFrame(first).T.to_string())

print("\nearlier AI drawdowns (ai_core weekly state):")
for lo, hi in [("2024-07-05", "2024-08-30"), ("2025-01-17", "2025-02-14"), ("2025-02-21", "2025-04-25")]:
    print(f"  {lo}..{hi}:", core.loc[lo:hi].resample("W-FRI").last()["state"].tolist())
