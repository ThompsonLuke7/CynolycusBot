"""Descriptive only: when each pre-registered arm would have fired on MU (and the AI group) on 2026-11-25.

2026-11-25 is inside the SEALED Oct-Nov 2026 window, so this is an illustration of the frozen rules, not evidence.
Inputs:
  * minute bars: the MU case study's SIP 1-minute file (raw, 45 symbols; research/mu_v_case_2026-11-25/fetch_bars.py);
  * daily inputs: the shared daily cache through 2026-11-24 (no splits in these names over the window used);
  * volume baseline: mean daily volume of the prior 20 sessions (the cache's SIP daily volume includes extended
    hours, so paced relative volume reads a little low here; the test used regular-hours minute volume);
  * pace: this study's median volume curve over the 20 full sessions before 2026-09-16 (pre-sealed);
  * peers: PIT identity industry (2026-09, the latest full snapshot) among the 45 case symbols.

    PYTHONPATH=. .venv/bin/python research/intraday_reversal_2026-12-19/mu_case.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import evaluate as E  # noqa: E402
from core.swing_watchlist import scan as S  # noqa: E402

DAY = date(2026, 11, 25)
CASE = E.REPO / "Data" / "research" / "case_studies" / "mu_20261125" / "bars_1m.parquet"


def main() -> None:
    bars = pd.read_parquet(CASE)
    syms = sorted(bars["symbol"].unique())
    frames = []
    for s in syms:
        d = S.read_daily(S.BARS_DIR / f"{s}.parquet")
        d = d.loc[:pd.Timestamp("2026-11-25")].reset_index()
        frames.append(d.assign(symbol=s))
    daily = pd.concat(frames, ignore_index=True)
    feats = E.daily_features(daily).loc[pd.Timestamp(DAY)]
    vol = daily.pivot(index="session", columns="symbol", values="volume")
    vbase = vol.shift(1).rolling(20).mean().loc[pd.Timestamp(DAY)]
    cur = pd.read_parquet(E.DERIVED / "pace_curve.parquet")
    cur["day"] = pd.to_datetime(cur["day"])
    pace = cur[cur["day"] <= "2026-09-15"].set_index("day").sort_index().astype(float).dropna().tail(20).median()
    ts = bars["timestamp"].dt.tz_convert(E.ET)
    rth = bars[(ts.dt.date == DAY) & (ts.dt.time >= pd.Timestamp("09:30").time())
               & (ts.dt.time < pd.Timestamp("16:00").time())]
    msyms, M = E.matrices(rth, DAY)
    ident = pd.read_parquet(E.IDENTITY, columns=["sec_id", "snapshot_month", "modern_sector", "modern_industry"])
    ident["snapshot_month"] = pd.to_datetime(ident["snapshot_month"])
    month = ident.loc[ident["sec_id"] == "MU", "snapshot_month"].max()   # 2026-10 snapshot is partial (no MU)
    groups = bars.drop_duplicates("symbol").set_index("symbol")["group"]
    pool = [s for s in msyms if groups.get(s) in ("ai", "control")]
    peers = E.peer_groups(ident, month, pool, list(msyms))
    rows, _ = E.evaluate_day(DAY, msyms, M, feats, pool, vbase, pace, peers)
    tr = pd.DataFrame(rows)
    if tr.empty:
        print("no arm fired")
        return
    tr["off_low_pct"] = (tr["entry"] / tr["low"] - 1) * 100
    tr["vs_prev_close_pct"] = (tr["entry"] / tr["prev_close"] - 1) * 100
    mu = tr[tr["symbol"] == "MU"].sort_values("decision")
    cols = ["arm", "time", "entry", "low", "off_low_pct", "vs_prev_close_pct", "low_age", "lift", "clv", "rvol",
            "peers_n", "peers_share", "qqq_clv"]
    print("MU peers:", peers.get("MU"))
    print(mu[cols].round(3).to_string(index=False))
    close = feats.loc["MU", "close0"]
    print(f"MU close {close:.2f}; low {mu['low'].min():.2f}")
    print("\nAll names, first firing time per arm:")
    print(tr.pivot_table(index="symbol", columns="arm", values="time", aggfunc="first").fillna("").to_string())
    out = HERE / "mu_case_2026-11-25.csv"
    tr[["symbol", *cols, "atr"]].sort_values(["symbol", "arm"]).to_csv(out, index=False)
    print(f"wrote {out.relative_to(E.REPO)}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
