"""Minute-by-minute replay of the Swing Watchlist page on 2026-11-25 for MU and its AI peers.

Descriptive case study inside the SEALED Oct-Nov 2026 test window: nothing here is tuned; the rules are the page's
frozen ``swing-watch@1`` setups and ``watch-move@1`` moving alert exactly as shipped on 2026-12-18.

For every regular-hours minute it rebuilds the page's forming daily bar from 1-minute SIP bars (the case-study file,
standing in for the Schwab collector, which did not exist until 2026-12-14), appends it to the daily cache history
through 2026-11-24, and asks:
  * ``evaluate_ticker``: the pivot / continuation state the page would have shown;
  * ``move_check``: whether a watch note on the name would have raised the moving alert (no catalyst headlines and
    no earnings that day, so only the volume fuel can fire it);
  * peer confirmation: how many of the AI group (and of a non-AI control group) were "climbing" by the same rule.

Volume pace uses ``volume_curve`` over the collector days 2026-12-14..12-17 (what the page would use today); a
second run uses a flat clock (pace = elapsed share of the session) to show how much the curve matters.

    PYTHONPATH=. .venv/bin/python research/mu_v_case_2026-11-25/replay_alerts.py
Writes Data/research/case_studies/mu_20261125/replay_minutes.parquet (refuses to overwrite) and prints a summary.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.swing_watchlist import scan as S  # noqa: E402
from core.swing_watchlist import watch_items as W  # noqa: E402

DAY = date(2026, 11, 25)
CASE = REPO / "Data" / "research" / "case_studies" / "mu_20261125"
OUT = CASE / "replay_minutes.parquet"
NOTE = {"status": "active", "expires_session": "2026-12-31", "setup": "pivot"}


def forming_at(rth: pd.DataFrame, minute: pd.Timestamp, pace: float) -> S.Forming:
    part = rth[rth["timestamp"] <= minute]
    agg = part.groupby("symbol").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                     close=("close", "last"), volume=("volume", "sum"))
    return S.Forming(day=DAY, bars=agg.astype(float), pace=pace, at=minute.to_pydatetime(), complete=False)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    bars = pd.read_parquet(CASE / "bars_1m.parquet")
    groups = bars.drop_duplicates("symbol").set_index("symbol")["group"].to_dict()
    open_ts = pd.Timestamp(datetime.combine(DAY, time(9, 30)), tz=S.ET)
    close_ts = pd.Timestamp(datetime.combine(DAY, time(16, 0)), tz=S.ET)
    ts = bars["timestamp"].dt.tz_convert(S.ET)
    rth = bars[(ts >= open_ts) & (ts < close_ts)].assign(timestamp=ts).sort_values(["symbol", "timestamp"])

    panel = S.BarPanel.load(sorted(groups), sip_dirs=())
    for t, df in list(panel.frames.items()):
        panel.add(t, df.loc[: pd.Timestamp(DAY) - pd.Timedelta(days=1)])   # the page's view before the 11-25 close

    curve = S.volume_curve(S.COLLECTOR_ROOT, before=date(2026, 12, 18))
    if curve is None:
        raise SystemExit("no collector volume curve")
    rows = []
    for minute in pd.date_range(open_ts, close_ts - pd.Timedelta(minutes=1), freq="1min"):
        elapsed = ((minute - open_ts) / pd.Timedelta(minutes=1) + 1) / 390
        for basis, pace in (("curve", S.pace_fraction(elapsed, curve)), ("flat", elapsed)):
            forming = forming_at(rth, minute, pace)
            for t in forming.bars.index:
                ev = S.evaluate_ticker(panel, t, DAY, forming)
                mv = W.move_check(NOTE, ev, [], DAY) if ev else None
                if ev is None:
                    continue
                rows.append({"minute": minute, "basis": basis, "pace": pace, "symbol": t, "group": groups.get(t),
                             "close": ev["close"], "low": ev["low"], "open": ev["open"], "prev_close": ev["prev_close"],
                             "atr": ev["atr"], "rvol": ev["rvol"], "clv": ev["clv"],
                             "pivot_state": ev["pivot_state"], "cont_state": ev["cont_state"],
                             "climbing": bool(mv and mv["climbing"]), "alert": bool(mv and mv["active"]),
                             "up_atr": mv["up_atr"] if mv else np.nan, "off_low_atr": mv["off_low_atr"] if mv else np.nan})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)

    for basis in ("curve", "flat"):
        b = out[out.basis == basis]
        mu = b[b.symbol == "MU"].set_index("minute")
        first = lambda s: s[s].index.min()  # noqa: E731
        print(f"\n== basis {basis}")
        print("MU first climbing:", first(mu.climbing), " first alert:", first(mu.alert))
        for col in ("pivot_state", "cont_state"):
            ch = mu[col].ne(mu[col].shift())
            print(f"MU {col} changes:", [(m.strftime('%H:%M'), v) for m, v in mu.loc[ch, col].items()])
        keys = ["10:00", "11:00", "11:53", "12:00", "12:05", "12:10", "12:15", "12:20", "12:30", "12:45", "13:00",
                "13:30", "14:00", "14:37", "15:00", "15:59"]
        show = mu[mu.index.strftime("%H:%M").isin(keys)][["close", "low", "rvol", "clv", "up_atr", "off_low_atr",
                                                           "climbing", "alert", "pivot_state"]]
        print(show.round(3).to_string())
        g = b.groupby(["minute", "group"]).agg(n=("symbol", "size"), climbing=("climbing", "sum")).unstack("group")
        g = g[g.index.strftime("%H:%M").isin(keys)]
        print(g.to_string())


if __name__ == "__main__":
    main()
