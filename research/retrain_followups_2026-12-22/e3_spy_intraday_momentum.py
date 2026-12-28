"""E3: SPY market intraday momentum (Gao, Han, Li & Zhou 2018), pre-registered in 00_preregistration.md.

SPY SIP 1-minute bars (split-adjusted, not dividend-adjusted: ex-dividend mornings show up in r1, ~4 a year).
Regular sessions with every needed bar; half-days have no 15:59 bar and drop out. Sealed data (2026-10-01 and later)
is filtered out at load. Writes outputs/e3_spy_mim.csv and outputs/e3_spy_mim_sessions.parquet.

Run: .venv/bin/python -I research/retrain_followups_2026-12-22/e3_spy_intraday_momentum.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "retrain_review_2026-12-21"))

import numpy as np
import pandas as pd

from common import week_block_ci

OUT = HERE / "outputs"
SRC = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"
SEALED = "2026-10-01"
SEL_END = "2026-01-01"
COST_BP = 2.0
NEED = ["09:59", "14:59", "15:29", "15:59"]


def sessions() -> pd.DataFrame:
    m = pd.read_parquet(SRC, columns=["timestamp", "close"])
    et = pd.to_datetime(m["timestamp"], utc=True).dt.tz_convert("America/New_York")
    m["date"], m["hm"] = et.dt.strftime("%Y-%m-%d"), et.dt.strftime("%H:%M")
    m = m[(m["date"] < SEALED) & (m["hm"] >= "09:30") & (m["hm"] <= "15:59")].sort_values("timestamp")
    # previous close = the previous session's last regular-hours print (a half-day's 12:59 close counts)
    day_close = m.groupby("date")["close"].last().sort_index()
    w = m[m["hm"].isin(NEED)].pivot_table(index="date", columns="hm", values="close", aggfunc="last")
    w["prev_close"] = day_close.shift(1).reindex(w.index)
    n_all = len(w)
    w = w.dropna(subset=NEED + ["prev_close"]).sort_index()
    s = pd.DataFrame(index=w.index)
    s["r1"] = w["09:59"] / w["prev_close"] - 1
    s["r11"] = w["15:29"] / w["14:59"] - 1
    s["rl"] = w["15:59"] / w["15:29"] - 1
    s.attrs["dropped"] = n_all - len(s)
    return s


def summarize(net: pd.Series, rl: pd.Series, r1: pd.Series, label: str, window: str) -> dict:
    lo, hi = week_block_ci(net) if len(net) > 10 else (np.nan, np.nan)
    se = net.std() / np.sqrt(len(net)) if len(net) > 1 else np.nan
    slope = float(np.polyfit(r1, rl, 1)[0]) if len(r1) > 10 else np.nan
    idx = pd.to_datetime(net.index)
    return {"rule": label, "window": window, "trades": len(net), "mean_net_bp": net.mean(), "lo_bp": lo, "hi_bp": hi,
            "hit_rate": float((net > 0).mean()), "mde_bp": 2.8 * se, "slope_rl_on_r1": slope,
            "by_year": {int(y): round(float(v), 2) for y, v in net.groupby(idx.year).mean().items()}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = sessions()
    print("sessions", len(s), "dropped (half-days / missing bars)", s.attrs["dropped"], s.index.min(), s.index.max())
    s["v1"] = np.sign(s["r1"])
    s["v2"] = np.where(np.sign(s["r1"]) == np.sign(s["r11"]), np.sign(s["r1"]), 0.0)
    s["always_long"] = 1.0
    s.to_parquet(OUT / "e3_spy_mim_sessions.parquet")
    rows = []
    for rule in ("v1", "v2", "always_long"):
        t = s[s[rule] != 0]
        net = t[rule] * t["rl"] * 1e4 - COST_BP
        for window, mask in (("selection", t.index < SEL_END), ("holdout", t.index >= SEL_END)):
            r = summarize(net[mask], t["rl"][mask], t["r1"][mask], rule, window)
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    for rule in ("v1", "v2"):
        sel = df[(df.rule == rule) & (df.window == "selection")].iloc[0]
        ho = df[(df.rule == rule) & (df.window == "holdout")].iloc[0]
        works = sel["mean_net_bp"] > 0 and sel["lo_bp"] > 0 and ho["mean_net_bp"] > 0
        print(rule, "Works" if works else "Doesn't work (pre-registered rule)")
        df.loc[df.rule == rule, "works"] = works
    df.to_csv(OUT / "e3_spy_mim.csv", index=False)
    print("wrote", OUT / "e3_spy_mim.csv")


if __name__ == "__main__":
    main()
