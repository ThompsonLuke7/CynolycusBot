"""Headline follow-all table for the 2026-12-19 update (frozen R4 and settlement-valued R4s)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.telegram.score_callouts import day_clustered  # noqa: E402

HERE = Path(__file__).resolve().parent
FWD = "2026-12-03"  # first alert day after the 2026-12-02 pre-registration


def stats(g: pd.DataFrame, col: str) -> dict:
    d = day_clustered(g, col)
    v = g[col].dropna().sort_values(ascending=False)
    rng = np.random.default_rng(20261219)
    by_day = {k: x[col].dropna().values for k, x in g.groupby("day")}
    days = list(by_day)
    boots = [np.mean(np.concatenate([by_day[k] for k in rng.choice(days, len(days))])) for _ in range(2000)]
    return {"n": d["n"], "days": d["days"], "mean": d["mean"], "median": d["median"], "win": d["win_rate"],
            "t": d["t"], "mde": d["mde"], "ex_top5": float(v.iloc[5:].mean()),
            "boot95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "cons": float(g[col.replace("_mid", "_cons")].mean())}


out = {}
for run, clock in [("run_03", "VIP clock"), ("run_04_seen", "free-channel clock")]:
    s = pd.read_json(HERE / run / "ideas_settled.jsonl", lines=True, convert_dates=False)
    s["day"] = pd.to_datetime(s.day).dt.date.astype(str)
    periods = {"all (08-14..12-18)": s, "before (08-14..12-02)": s[s.day < FWD], "forward (12-03..12-18)": s[s.day >= FWD]}
    for pname, g in periods.items():
        for seg, gg in [("all", g), ("bot", g[g.fmt == "bot"])]:
            for col in ["r4_mid", "r4s_mid"]:
                out[f"{clock} | {pname} | {seg} | {col}"] = stats(gg, col)
            ex = day_clustered(gg, "r4_excess")
            out[f"{clock} | {pname} | {seg} | excess"] = {k: ex.get(k) for k in ["n", "days", "mean", "t", "mde"]}
(HERE / "headline.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if "excess" in k:
        print(f"{k:70s} n={v['n']} mean={v['mean']:+.3f} t={v['t']:.2f} mde={v['mde']:.3f}")
    else:
        print(f"{k:70s} n={v['n']:4d} d={v['days']:3d} mean={v['mean']:+.3f} cons={v['cons']:+.3f} med={v['median']:+.3f} "
              f"win={v['win']:.2f} t={v['t']:+.2f} exTop5={v['ex_top5']:+.3f} CI=[{v['boot95'][0]:+.3f},{v['boot95'][1]:+.3f}]")
