"""Summarize the pre-registered exit-rule test (exits_prereg.md)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.telegram.exit_rules import RULES  # noqa: E402
from scripts.telegram.score_callouts import day_clustered  # noqa: E402

HERE = Path(__file__).resolve().parent
PERIODS = {"select (Aug 14-Oct 16)": ("2026-08-14", "2026-10-16"), "test (Oct 19-Dec 18)": ("2026-10-19", "2026-12-18"),
           "last month (Nov 18-Dec 18)": ("2026-11-18", "2026-12-18")}
NAMES = {"E0": "their exits / expiry (baseline)", "E1": "flat 15:45", "E2": "TP +25%", "E3": "TP +50%",
         "E4": "TP +100%", "E5": "TP +50% / stop -50%", "E6": "trail after +50%", "E7": "half at +50%, rest baseline",
         "E8": "TP +100% else baseline"}


def table(e: pd.DataFrame) -> dict:
    out = {}
    for pname, (a, b) in PERIODS.items():
        g = e[(e.day >= a) & (e.day <= b)]
        for r in RULES:
            st = day_clustered(g, f"{r}_mid")
            ex = day_clustered(g, f"{r}_excess") if f"{r}_excess" in g else {}
            out[f"{pname}|{r}"] = {"n": st["n"], "days": st.get("days"), "mean": st["mean"], "median": st["median"],
                                   "win": st["win_rate"], "t": st["t"], "cons": float(g[f"{r}_cons"].mean()),
                                   "usd": float(100 * g[f"{r}_mid"].sum()), "usd_cons": float(100 * g[f"{r}_cons"].sum()),
                                   "excess": ex.get("mean"), "excess_t": ex.get("t"), "excess_mde": ex.get("mde")}
    return out


res = {}
for run, clock in [("run_04_seen", "free"), ("run_03", "vip")]:
    e = pd.read_json(HERE / run / "exits_ideas.jsonl", lines=True, convert_dates=False)
    e["day"] = pd.to_datetime(e.day).dt.date.astype(str)
    res[clock] = table(e)
sel = max(RULES, key=lambda r: res["free"][f"select (Aug 14-Oct 16)|{r}"]["mean"])
res["pick"] = sel
(HERE / "exits_summary.json").write_text(json.dumps(res, indent=1, default=float))
print("PICK (best free-channel mean, selection period):", sel, NAMES[sel])
for clock in ["free", "vip"]:
    for pname in PERIODS:
        print(f"\n== {clock} | {pname}")
        for r in RULES:
            v = res[clock][f"{pname}|{r}"]
            ex = "" if v["excess"] is None else f"excess {v['excess']:+.1%} (t {v['excess_t']:.1f}, mde {v['excess_mde']:.1%})"
            print(f"{r} {NAMES[r]:30s} n={v['n']:4d} mean {v['mean']:+6.1%} cons {v['cons']:+6.1%} med {v['median']:+6.1%} "
                  f"win {v['win']:.0%} t {v['t']:+.1f} $ {v['usd']:+8,.0f} / {v['usd_cons']:+8,.0f}  {ex}")
