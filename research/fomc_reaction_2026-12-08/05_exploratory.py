"""Exploratory follow-ups to 04 (not pre-registered; outcomes of 04 were seen first).

1. Pre-FOMC drift vs ordinary days: SPY prior close -> 13:59 on every other session 2016-2026 (sealed Oct-Nov 2026
   dropped), from the SIP minute store.
2. Dots rule on SEP meetings: -sign(dots change) x r_rest.
3. Where the tone rule's return comes from: by year.
4. Tomorrow's (2026-12-09) regime inputs, as known today.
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


def main() -> None:
    m = pd.read_parquet(HERE / "outputs" / "meetings_scored.parquet")
    # 1. drift baseline
    rows = []
    for f in sorted((REPO / "Data/research/minute_bars_sip_split/SPY").glob("*.parquet")):
        b = pd.read_parquet(f, columns=["timestamp", "close"])
        et = b["timestamp"].dt.tz_convert(ET)
        b["session"] = et.dt.normalize().dt.tz_localize(None)
        b["hm"] = et.dt.strftime("%H:%M")
        b = b[(b.hm >= "09:30") & (b.hm <= "15:59")]
        g = b.groupby("session")
        rows.append(pd.DataFrame({"c1359": g.apply(lambda x: x.loc[x.hm <= "13:59", "close"].iloc[-1]),
                                  "close": g["close"].last()}))
    d = pd.concat(rows).sort_index()
    d["pre"] = (d["c1359"] / d["close"].shift() - 1) * 1e4
    d = d[(d.index < "2026-10-01") | (d.index > "2026-11-30")].dropna()
    fomc = d.index.isin(m["date"])
    base = d.loc[~fomc, "pre"]
    print(f"1. prior close -> 13:59: FOMC days {d.loc[fomc, 'pre'].mean():+.1f} bp (n {fomc.sum()}), "
          f"other days {base.mean():+.1f} bp (n {len(base)}), hit {(base > 0).mean():.0%}")
    ex = m["r_pre"] - base.mean()
    print("   FOMC excess over ordinary days:", t.boot(ex))
    for p, g in m.groupby("period"):
        print(f"   {p} excess:", t.boot(g["r_pre"] - base.mean()))

    # 2. dots rule
    s = m[m.dots_change_bp.notna()]
    r = -np.sign(s.dots_change_bp) * s.r_rest
    print(f"\n2. dots rule on SEP meetings: n {len(s)}, nonzero dots change {int((s.dots_change_bp != 0).sum())}:", t.boot(r))
    print("   first-move check, mean r_react by dots direction:",
          s.groupby(np.sign(s.dots_change_bp))["r_react"].agg(["mean", "size"]).round(1).to_dict())

    # 3. tone rule by year
    m["p4"] = -np.sign(m.tone_change) * m.r_rest
    print("\n3. tone rule by year (bp mean, n):")
    print(m.groupby(m.date.dt.year)["p4"].agg(["mean", "size"]).round(1).T.to_string())
    hk = m[(m.cycle == "hiking") & (m.cpi_yoy_lag2 > 3)]
    print("   hiking AND CPI>3%:", t.boot(hk.p4), "years", sorted(hk.date.dt.year.unique()))
    nk = m[~m.index.isin(hk.index)]
    print("   all other meetings:", t.boot(nk.p4))

    # 4. tomorrow's regime inputs
    print("\n4. 2026-12-09 inputs as of today:")
    up = t.pd.read_parquet(next((REPO / "Data/research/fomc/raw/fred").glob("DFEDTARU_*.parquet")))
    up = up[up.value != "."]
    print("   fed funds upper, last 5 changes:")
    u = up.assign(value=up.value.astype(float))
    u = u[u.value.diff() != 0].tail(5)
    print("  ", u.to_dict("records"))
    cpi = t.pd.read_parquet(next((REPO / "Data/research/fomc/raw/fred").glob("CPIAUCNS_*.parquet")))
    cpi = cpi[cpi.value != "."].assign(value=lambda x: x.value.astype(float))
    cpi["yoy"] = cpi.value.pct_change(12) * 100
    print("   CPI y/y, last 3:", cpi.tail(3)[["date", "yoy"]].round(2).to_dict("records"))
    dl = pd.read_parquet(REPO / "Data/research/day_type/raw/schwab_daily_indices_20261208.parquet")
    spx = dl[dl.symbol == "$SPX"].sort_values("date")
    vix = dl[dl.symbol == "$VIX"].sort_values("date")
    print(f"   VIX last close {vix.close.iloc[-1]:.2f} ({vix.date.iloc[-1]}); sample median {m.vix_prev.median():.2f}")
    print(f"   SPX {spx.close.iloc[-1]:.0f} vs 200d {spx.close.tail(200).mean():.0f} ({spx.date.iloc[-1]})")
    tone = pd.read_parquet(REPO / "Data/research/fomc/tone_sentences.parquet")
    last = tone.groupby("date")["label"].value_counts().unstack().fillna(0).tail(3)
    print("   last three statements' sentence labels:\n", last.to_string())


if __name__ == "__main__":
    main()
