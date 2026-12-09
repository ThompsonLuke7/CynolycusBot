"""Exploratory (2026-12-08 ~15:25 ET, user question): could we just buy SPY in the morning of an FOMC day?

Splits the pre-FOMC drift (prior close -> 13:59, item 1 of 05) by entry time: overnight (prior close -> 09:30 open),
open -> 13:59, 09:45 -> 13:59, 10:00 -> 13:59, 12:00 -> 13:59. Each window on the 85 meeting days vs the same window
on (a) every other session and (b) other Wednesdays only (every meeting day here is a Wednesday). Also the size of
the afternoon move (|13:59 -> 15:59|) on meeting days vs other days. Sealed Oct-Nov 2026 is dropped. Not
pre-registered: the 05 drift result was seen first. Bootstrap is meeting-level (04_tests.boot).

Entry price at hh:mm = close of the hh:mm-1 bar (the last price known at hh:mm); the open = first 09:30 bar's open.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ET = ZoneInfo("America/New_York")
_s = importlib.util.spec_from_file_location("t", HERE / "04_tests.py")
t = importlib.util.module_from_spec(_s)
_s.loader.exec_module(t)

MARKS = {"c0944": "09:44", "c0959": "09:59", "c1159": "11:59", "c1359": "13:59", "c1559": "15:59"}
WINDOWS = {  # name: (entry column, exit column)
    "prior close -> 13:59": ("prev_close", "c1359"),
    "prior close -> open": ("prev_close", "open"),
    "open -> 13:59": ("open", "c1359"),
    "09:45 -> 13:59": ("c0944", "c1359"),
    "10:00 -> 13:59": ("c0959", "c1359"),
    "12:00 -> 13:59": ("c1159", "c1359"),
}


def session_table() -> pd.DataFrame:
    rows = []
    for f in sorted((REPO / "Data/research/minute_bars_sip_split/SPY").glob("*.parquet")):
        b = pd.read_parquet(f, columns=["timestamp", "open", "close"])
        et = b["timestamp"].dt.tz_convert(ET)
        b["session"] = et.dt.normalize().dt.tz_localize(None)
        b["hm"] = et.dt.strftime("%H:%M")
        b = b[(b.hm >= "09:30") & (b.hm <= "15:59")]
        g = b.groupby("session")
        d = pd.DataFrame({"open": g.apply(lambda x: x.loc[x.hm == "09:30", "open"].iloc[0]
                                          if (x.hm == "09:30").any() else np.nan)})
        for col, hm in MARKS.items():
            d[col] = g.apply(lambda x, hm=hm: x.loc[x.hm <= hm, "close"].iloc[-1])
        d["close"] = g["close"].last()
        rows.append(d)
    d = pd.concat(rows).sort_index()
    d["prev_close"] = d["close"].shift()
    return d[(d.index < "2026-10-01") | (d.index > "2026-11-30")].iloc[1:]


def main() -> None:
    m = pd.read_parquet(HERE / "outputs" / "meetings_scored.parquet")
    d = session_table()
    fomc = d.index.isin(m["date"])
    wed = d.index.dayofweek == 2
    print(f"sessions {len(d)}, meeting days {fomc.sum()} (of {len(m)}), other Wednesdays {(wed & ~fomc).sum()}")
    for name, (a, b) in WINDOWS.items():
        r = (d[b] / d[a] - 1) * 1e4
        base_all, base_wed = r[~fomc].mean(), r[wed & ~fomc].mean()
        ex = r[fomc] - base_all
        res = t.boot(ex.to_numpy())
        res_w = t.boot((r[fomc] - base_wed).to_numpy())
        halves = {p: round(float((r[fomc & (d.index < "2021-07-01")] if p == "2016-21H1" else
                                  r[fomc & (d.index >= "2021-07-01")]).mean() - base_all), 1)
                  for p in ("2016-21H1", "2021H2-26")}
        print(f"\n{name}: FOMC {r[fomc].mean():+.1f} bp, other days {base_all:+.1f}, other Wed {base_wed:+.1f}, "
              f"FOMC hit {(r[fomc] > 0).mean():.0%} vs {(r[~fomc] > 0).mean():.0%}")
        print("   excess vs all days:", res)
        print("   excess vs Wednesdays:", res_w)
        print("   excess by half:", halves)
    aft = (d["c1559"] / d["c1359"] - 1).abs() * 1e4
    print(f"\n|13:59 -> 15:59| median: FOMC {aft[fomc].median():.0f} bp, other days {aft[~fomc].median():.0f} bp, "
          f"other Wed {aft[wed & ~fomc].median():.0f} bp; ratio {aft[fomc].median() / aft[~fomc].median():.1f}x")
    mor = (d["c1359"] / d["open"] - 1).abs() * 1e4
    print(f"|open -> 13:59| median: FOMC {mor[fomc].median():.0f} bp, other days {mor[~fomc].median():.0f} bp")


if __name__ == "__main__":
    main()
