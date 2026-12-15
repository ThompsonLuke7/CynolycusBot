"""Does Schwab's free price history carry full-market (SIP) volume? Compared with Alpaca SIP and IEX.

Question (user 2026-12-14): can live volume features get full-market volume without a paid real-time SIP feed?
  * minute candles: Schwab get_price_history_every_minute vs Alpaca SIP and IEX 1-minute bars, regular session
    (bar starts 09:30-15:59 ET), on two November 2026 days, for SPY, AAPL and two mid/small caps.
  * daily candles: Schwab get_price_history_every_day vs the live daily cache (Data/shared/bars/1d, SIP since
    2026Q2), 2026-10-01..2026-12-11.

Read-only: 12 Schwab and 16 Alpaca requests, one at a time. Writes out/schwab_volume_probe.json.
Usage: PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/schwab_volume_probe.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parent / "out" / "schwab_volume_probe.json"
NAMES = ["SPY", "AAPL", "SOFI", "CELH"]
DAYS = ["2026-11-20", "2026-11-24"]          # 11-20 is a monthly options expiry
DAILY = (datetime(2026, 10, 1, tzinfo=ET), datetime(2026, 12, 12, tzinfo=ET))
PAUSE = 0.6


def _regular(s: pd.Series) -> pd.Series:
    t = s.index.time
    return s[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]


def schwab_minutes(client, sym: str, day: str) -> pd.Series:
    d = datetime.fromisoformat(day).replace(tzinfo=ET)
    r = client.get_price_history_every_minute(sym, start_datetime=d,
                                              end_datetime=d + timedelta(days=1) - timedelta(milliseconds=1),
                                              need_extended_hours_data=False)
    r.raise_for_status()
    c = pd.DataFrame(r.json()["candles"])
    ts = pd.to_datetime(c["datetime"], unit="ms", utc=True).dt.tz_convert(ET)
    return _regular(pd.Series(c["volume"].to_numpy(float), index=pd.DatetimeIndex(ts)))


def alpaca_minutes(sym: str, day: str, feed: str) -> pd.Series:
    from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday

    d = pd.Timestamp(day, tz=ET)
    f = fetch_intraday(ticker=sym, start=d.tz_convert("UTC"), end=(d + pd.Timedelta(days=1)).tz_convert("UTC"),
                       timeframe="1Min", limit=None, adjustment="split", feed=feed, save_path="")
    ts = pd.to_datetime(f["timestamp"], utc=True).dt.tz_convert(ET)
    return _regular(pd.Series(f["volume"].to_numpy(float), index=pd.DatetimeIndex(ts)))


def main() -> None:
    from core.API.Schwab_API.schwab_client import SchwabClient

    client = SchwabClient().client
    minutes, daily, gaps = [], [], {}
    for sym in NAMES:
        for day in DAYS:
            s = schwab_minutes(client, sym, day)
            time.sleep(PAUSE)
            sip, iex = alpaca_minutes(sym, day, "sip"), alpaca_minutes(sym, day, "iex")
            j = pd.concat({"schwab": s, "sip": sip}, axis=1).fillna(0.0)
            gap = (j["sip"] - j["schwab"]).sort_values(ascending=False)
            minutes.append({"symbol": sym, "day": day, "schwab": int(s.sum()), "sip": int(sip.sum()),
                            "iex": int(iex.sum()), "schwab_over_sip": round(s.sum() / sip.sum(), 3),
                            "iex_over_sip": round(iex.sum() / sip.sum(), 3),
                            "minute_corr_schwab_sip": round(j["schwab"].corr(j["sip"]), 3),
                            "minute_ratio_median": round(float((j["schwab"] / j["sip"]).median()), 3),
                            "top5_minutes_share_of_gap": round(float(gap.head(5).sum() / gap.sum()), 3)})
            gaps[f"{sym} {day}"] = [{"minute": str(t), "schwab": int(j.at[t, "schwab"]), "sip": int(j.at[t, "sip"])}
                                    for t in gap.head(5).index]
        r = client.get_price_history_every_day(sym, start_datetime=DAILY[0], end_datetime=DAILY[1])
        r.raise_for_status()
        time.sleep(PAUSE)
        c = pd.DataFrame(r.json()["candles"])
        c["day"] = pd.to_datetime(c["datetime"], unit="ms", utc=True).dt.tz_convert(ET).dt.date
        a = pd.read_parquet(f"Data/shared/bars/1d/{sym}.parquet")
        idx = a["timestamp"] if "timestamp" in a.columns else a.index.to_series()
        a = a.assign(day=pd.to_datetime(idx, utc=True).dt.tz_convert(ET).dt.date.to_numpy())
        m = c.merge(a[["day", "volume"]], on="day", suffixes=("_schwab", "_sip"))
        rr = m["volume_schwab"] / m["volume_sip"]
        daily.append({"symbol": sym, "sessions": len(m), "schwab_over_sip_median": round(float(rr.median()), 3),
                      "min": round(float(rr.min()), 3), "max": round(float(rr.max()), 3)})
    print(pd.DataFrame(minutes).to_string(index=False))
    print(pd.DataFrame(daily).to_string(index=False))
    OUT.write_text(json.dumps({"minutes": minutes, "daily": daily, "largest_minute_gaps": gaps}, indent=2))


if __name__ == "__main__":
    main()
