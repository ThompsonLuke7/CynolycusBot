"""Exploratory: what did winning alerts have in common, using only what was known at the alert?

Free-channel clock, all alerts Aug 14 - Dec 18 (and the last two months separately). Features at the
alert minute: SPY move from the 09:30 open to the alert (Alpaca SIP 1-min, cached), whether the option
points the same way, premium paid, time of day, index vs single stock, days to expiry, "lotto/risky" tag.
The SPY open-to-close move of the day is shown too, but it is NOT known at the alert (explanation only).
Outcomes: E0 (their exits) and E1 (flat 15:45). t on per-day means. Many cuts: exploratory only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient  # noqa: E402
from scripts.telegram.score_callouts import day_clustered  # noqa: E402

HERE = Path(__file__).resolve().parent
ET = "America/New_York"
INDEXY = {"SPX", "SPXW", "NDX", "NDXP", "XSP", "SPY", "QQQ", "IWM"}
CACHE = HERE / "spy_1m_cache.json"


def spy_day(client, day: str, cache: dict) -> pd.DataFrame:
    if day not in cache:
        r = client.get_stock_bars(symbols="SPY", timeframe="1Min", start=f"{day}T13:30:00Z",
                                  end=f"{day}T21:00:00Z", feed="sip", adjustment="raw")
        cache[day] = (r.get("bars") or {}).get("SPY") or []
    b = pd.DataFrame(cache[day])
    if b.empty:
        return b
    b["t"] = pd.to_datetime(b.t, utc=True)
    b["et"] = b.t.dt.tz_convert(ET)
    return b[(b.et.dt.time >= pd.Timestamp("09:30").time()) & (b.et.dt.time < pd.Timestamp("16:00").time())]


def main() -> None:
    s = pd.read_json(HERE / "run_04_seen" / "ideas_settled.jsonl", lines=True, convert_dates=False)
    e = pd.read_json(HERE / "run_04_seen" / "exits_ideas.jsonl", lines=True, convert_dates=False)
    s = s.merge(e[["idea_id", "E0_mid", "E1_mid"]], on="idea_id")
    s["day"] = pd.to_datetime(s.day).dt.date.astype(str)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    client = AlpacaOptionsClient()
    feats = []
    for r in s.itertuples():
        b = spy_day(client, r.day, cache)
        t = pd.Timestamp(r.fill_t)
        f = {"idea_id": r.idea_id}
        if len(b):
            o, c = float(b.o.iloc[0]), float(b.c.iloc[-1])
            upto = b[b.t < t.floor("min")]
            f["spy_day_ret"] = c / o - 1
            f["spy_so_far"] = float(upto.c.iloc[-1]) / o - 1 if len(upto) else 0.0
        feats.append(f)
    CACHE.write_text(json.dumps(cache))
    s = s.merge(pd.DataFrame(feats), on="idea_id")
    sign = np.where(s.right == "C", 1, -1)
    s["aligned_so_far"] = np.sign(s.spy_so_far) * sign
    s["aligned_day"] = np.sign(s.spy_day_ret) * sign
    t_et = pd.to_datetime(s.fill_t, utc=True).dt.tz_convert(ET)
    s["tod"] = pd.cut(t_et.dt.hour + t_et.dt.minute / 60, [0, 10.5, 13, 24], labels=["before 10:30", "10:30-13:00", "after 13:00"])
    s["prem"] = pd.cut(s.fill_mid, [0, 0.5, 2, 5, 1e9], labels=["<$0.50", "$0.50-2", "$2-5", ">$5"])
    s["kind"] = np.where(s.root.isin(INDEXY), "index/ETF", "single stock")
    s["dte_b"] = pd.cut(s.dte, [-1, 0, 5, 1e4], labels=["0DTE", "1-5d", ">5d"])
    s["lotto"] = s.text.str.contains(r"(?i)lotto|risky", regex=True)
    mv = s.spy_so_far.abs()
    s["so_far_b"] = pd.cut(mv, [-1, 0.0025, 0.0075, 1], labels=["SPY flat (<0.25%)", "SPY 0.25-0.75%", "SPY >0.75%"])
    s["day_b"] = pd.cut(s.spy_day_ret.abs(), [-1, 0.005, 0.01, 1], labels=["day <0.5%", "day 0.5-1%", "day >1%"])
    s.to_json(HERE / "winner_traits.jsonl", orient="records", lines=True, force_ascii=False)

    def row(g, label):
        a, b = day_clustered(g, "E0_mid"), day_clustered(g, "E1_mid")
        if a.get("n", 0) < 5:
            return f"{label:46s} n={len(g)}"
        return (f"{label:46s} n={a['n']:4d}  E0 {a['mean']:+6.1%} (t {a['t']:+.1f}) win {a['win_rate']:.0%} | "
                f"E1 {b['mean']:+6.1%} (t {b['t']:+.1f}) med {b['median']:+6.1%} win {b['win_rate']:.0%}")
    for pname, g0 in [("ALL Aug 14-Dec 18", s), ("LAST 2 MONTHS", s[s.day >= "2026-10-19"])]:
        print(f"\n===== {pname}")
        print(row(g0, "all"))
        for col in ["kind", "dte_b", "prem", "tod", "lotto", "fmt", "so_far_b"]:
            for k, g in g0.groupby(col, observed=True):
                print(row(g, f"{col}={k}"))
        print("-- direction vs SPY move so far (known at alert)")
        for k, lab in [(1, "with SPY's move so far"), (-1, "against SPY's move so far")]:
            print(row(g0[g0.aligned_so_far == k], lab))
            print(row(g0[(g0.aligned_so_far == k) & (g0.kind == "index/ETF") & (g0.dte == 0)], f"  {lab}, index 0DTE"))
        print("-- NOT known at alert: direction vs the day's final SPY move")
        for k, lab in [(1, "right about the day"), (-1, "wrong about the day")]:
            print(row(g0[g0.aligned_day == k], lab))
        for k, g in g0.groupby("day_b", observed=True):
            print(row(g, f"{k}"))


if __name__ == "__main__":
    main()
