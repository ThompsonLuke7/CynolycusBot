"""X8: is selling the same-day spread still worth it late in the day, or is the next-day expiry better?

X3 spreads (REAL touches, $2 wide, short strike beyond the level's break line), by entry hour:
  0DTE  sold at the touch, held to that day's close (X3's rule).
  1DTE  the same strikes on the next session's expiry, sold at the same minute, held OVERNIGHT to the next
        session's close. Value at expiry = intrinsic at the next session's SIP daily close (raw). X3 already
        priced the entry credit; costs as X3 (half a cent per leg each way, $0.65 per contract per leg).
Reports $ per spread, return on the capital at risk, win rate and worst loss, by entry hour and day type.
Exploratory: same 61 sessions, a new comparison.

    PYTHONPATH=. .venv/bin/python -W ignore research/day_type_2026-12-08/05_eod_next_day.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTD = HERE / "outputs"
X3 = REPO / "research" / "level_confluence_trades_2026-12-07"
CACHE = REPO / "Data" / "research" / "day_type" / "raw" / "spy_daily_raw_sip_20260601_20261208.parquet"
_spec = importlib.util.spec_from_file_location("x1", X3 / "01_spy_trades.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)
W, FEE = 2.0, 0.65


def daily_closes() -> pd.Series:
    if not CACHE.exists():
        from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
        r = AlpacaOptionsClient().get_stock_bars(symbols="SPY", timeframe="1Day", start="2026-06-01", end="2026-12-07T23:00:00Z",
                                                 feed="sip", adjustment="raw")
        d = pd.DataFrame(r["bars"]["SPY"])
        d["date"] = pd.to_datetime(d["t"]).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        d.to_parquet(CACHE)
    d = pd.read_parquet(CACHE)
    return d.set_index("date")["c"]


def hour_bucket(t: pd.Series) -> pd.Series:
    h = t.str[:2].astype(int) + t.str[3:].astype(int) / 60
    return pd.cut(h, [10, 11, 12, 13, 14, 15.6], right=False, labels=["10-11", "11-12", "12-13", "13-14", "14-15:30"])


def main() -> None:
    from core.calendar.us_market_calendar import next_trading_day
    sp = pd.read_parquet(X3 / "outputs" / "spy_credit_spreads.parquet")
    sp = sp[(sp.status == "ok") & (sp.set == "REAL") & (sp.exit == "expiry")]
    closes = daily_closes()
    day_type = pd.read_parquet(X3 / "outputs" / "x4_spreads_annotated.parquet").groupby("session")["day_type"].first()
    d0 = sp[sp.dte == "0DTE"].copy()
    d1 = sp[sp.dte == "1DTE"].copy()
    d1["next"] = d1.session.map(lambda s: next_trading_day(pd.Timestamp(s).date()).isoformat())
    d1["next_close"] = d1["next"].map(closes)
    sgn = np.where(d1.side == "call spread", 1, -1)
    intrinsic = np.clip(np.where(sgn > 0, d1.next_close - d1.k_short, d1.k_short - d1.next_close), 0, W)
    d1["pnl"] = d1.credit * 100 - 2 * FEE - intrinsic * 100
    d1["ror"] = d1.pnl / d1.risk
    d1 = d1.dropna(subset=["next_close"])
    rows = []
    for label, df in (("0DTE to expiry", d0), ("1DTE held overnight to expiry", d1)):
        df = df.assign(hour=hour_bucket(df.t), day_type=df.session.map(day_type))
        for h, g in df.groupby("hour", observed=True):
            m = x1.clustered(g.pnl, g.session)
            rows.append({"structure": label, "hour": str(h), "n": len(g), "days": g.session.nunique(),
                         "credit": g.credit.mean(), "pnl": m[0], "lo": m[1], "hi": m[2], "ror": g.ror.mean(),
                         "win": (g.pnl > 0).mean(), "worst": g.pnl.min(),
                         "chop_pnl": g[g.day_type == "chop"].pnl.mean(), "trend_pnl": g[g.day_type == "trend"].pnl.mean()})
        m = x1.clustered(df.pnl, df.session)
        rows.append({"structure": label, "hour": "all", "n": len(df), "days": df.session.nunique(), "credit": df.credit.mean(),
                     "pnl": m[0], "lo": m[1], "hi": m[2], "ror": df.ror.mean(), "win": (df.pnl > 0).mean(),
                     "worst": df.pnl.min(), "chop_pnl": df[df.day_type == "chop"].pnl.mean(),
                     "trend_pnl": df[df.day_type == "trend"].pnl.mean()})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round({"credit": 2, "pnl": 1, "lo": 1, "hi": 1, "ror": 3, "win": 2, "worst": 0, "chop_pnl": 1, "trend_pnl": 1}).to_string(index=False))
    # same entries, paired: 1DTE minus 0DTE per touch, after 13:00
    key = ["session", "t", "L", "side"]
    pair = d0.merge(d1[key + ["pnl"]], on=key, suffixes=("_0", "_1"))
    pair["diff"] = pair.pnl_1 - pair.pnl_0
    for lab, g in (("all entries", pair), ("entries 13:00+", pair[pair.t >= "13:00"]), ("entries before 13:00", pair[pair.t < "13:00"])):
        m = x1.clustered(g["diff"], g.session)
        print(f"paired 1DTE - 0DTE, {lab}: n={len(g)} ${m[0]:+.1f} [{m[1]:+.1f}, {m[2]:+.1f}]")
    t.to_csv(OUTD / "eod_next_day.csv", index=False)
    (OUTD / "eod_next_day.json").write_text(json.dumps(t.to_dict("records"), default=str, indent=1))


if __name__ == "__main__":
    main()
