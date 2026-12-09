"""Full-day 1-minute SIP history for a few symbols (SPY and VIXY by default), 2016 onward.

Built for the SPY day trader's 1-minute decision grid (retraining plan, 2026-12-01): the model
scores a rolling 10-minute bar at every minute, so it needs every regular-session minute, not the
10-minute cache. The extended-hours store (`fetch_research_bars_1m_ext.py`) only covers
04:00-10:00 and after the close.

    PYTHONPATH=. .venv/bin/python -m scripts.research_data.fetch_minute_history            # SPY, VIXY
    PYTHONPATH=. .venv/bin/python -m scripts.research_data.fetch_minute_history --symbols QQQ

Writes Data/research/minute_bars_<feed>_split/<SYMBOL>/<YYYY-MM>.parquet: every minute bar from
04:00 to 20:00 ET (regular, pre-market and after-hours; the builder picks the session).

Two feeds, two jobs:
  * iex (`--feed iex`): what the live SPY day trader streams on the free plan (SPY volume is ~2% of
    the tape). Features must be built from it, or volume features would differ between training
    and live.
  * sip (default): the consolidated tape, the closest record of where a fill happens. Used for the
    trade-outcome labels.
Adjustment "split": splits are adjusted (VIXY has had reverse splits), dividends are not, which is
what the live stream shows. A month is fetched once and kept; the newest month is refetched until it
is complete (its last trading day is at or before the last complete session).
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from core.calendar import is_trading_day
from scripts.research_data.fetch_research_bars_1d import REPO, throttle_http
from scripts.research_data.fetch_research_bars_1m_ext import (_client, _get_bars, last_complete_session,
                                                               pipeline_busy, trading_days)

ET = ZoneInfo("America/New_York")
OUT_ROOT = REPO / "Data" / "research"
FIRST_DAY = date(2016, 1, 4)
ADJUSTMENT = "split"
COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
log = logging.getLogger("fetch_minute_history")


def months(first: date, last: date) -> list[tuple[date, date]]:
    """(first trading-calendar day, last day) of each month between first and last, clipped."""
    out, d = [], date(first.year, first.month, 1)
    while d <= last:
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        out.append((max(d, first), min(nxt - timedelta(days=1), last)))
        d = nxt
    return out


def out_dir_for(feed: str) -> Path:
    return OUT_ROOT / f"minute_bars_{feed}_split"


def month_path(symbol: str, first: date, out_dir: Path) -> Path:
    return out_dir / symbol / f"{first:%Y-%m}.parquet"


def fetch_month(client, symbol: str, first: date, last: date, feed: str = "sip") -> pd.DataFrame:
    from alpaca.data.timeframe import TimeFrame

    start = datetime.combine(first, time(4, 0), ET).astimezone(timezone.utc)
    end = datetime.combine(last, time(20, 0), ET).astimezone(timezone.utc) - timedelta(seconds=1)  # end is inclusive
    df = _get_bars(client, [symbol], TimeFrame.Minute, start, end, adjustment=ADJUSTMENT, feed=feed)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df[[c for c in COLUMNS if c in df.columns]].sort_values("timestamp").reset_index(drop=True)
    if df["timestamp"].duplicated().any():
        raise RuntimeError(f"{symbol} {first:%Y-%m}: duplicate minute timestamps from the API")
    if df["timestamp"].min() < start or df["timestamp"].max() > end:
        raise RuntimeError(f"{symbol} {first:%Y-%m}: bars outside the requested window")
    if set(df["symbol"]) != {symbol}:
        raise RuntimeError(f"{symbol} {first:%Y-%m}: unexpected symbols {sorted(set(df['symbol']))}")
    return df


def check_month(df: pd.DataFrame, first: date, last: date) -> dict:
    """Trading days with no regular-session bar at all (a gap a liquid ETF should never have)."""
    et = df["timestamp"].dt.tz_convert(ET)
    rth = et[(et.dt.time >= time(9, 30)) & (et.dt.time < time(16, 0))]
    have = set(rth.dt.date)
    missing = [d for d in trading_days(first, last) if d not in have]
    return {"rows": int(len(df)), "rth_days": len(have), "missing_days": [str(d) for d in missing]}


def run(symbols: list[str], first: date, last: date, *, out_dir: Path, force: bool, feed: str = "sip") -> None:
    client = _client()
    for symbol in symbols:
        for m_first, m_last in reversed(months(first, last)):        # newest first
            path = month_path(symbol, m_first, out_dir)
            month_end = date(m_first.year + (m_first.month == 12), m_first.month % 12 + 1, 1) - timedelta(days=1)
            complete = month_end <= last
            if path.exists() and complete and not force:
                continue
            df = fetch_month(client, symbol, m_first, m_last, feed)
            if df.empty:
                log.info("%s %s: no bars on the %s feed (before its history starts)", symbol, f"{m_first:%Y-%m}", feed)
                continue
            info = check_month(df, m_first, m_last)
            if info["missing_days"]:
                log.warning("%s %s: no regular-session bars on %s", symbol, f"{m_first:%Y-%m}", info["missing_days"])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
            log.info("%s %s: %d bars, %d sessions", symbol, f"{m_first:%Y-%m}", info["rows"], info["rth_days"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", nargs="+", default=["SPY", "VIXY"])
    ap.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument("--end", type=date.fromisoformat, default=None, help="default: last complete session")
    ap.add_argument("--feed", choices=["sip", "iex"], default="sip")
    ap.add_argument("--out", type=Path, default=None, help="default: Data/research/minute_bars_<feed>_split")
    ap.add_argument("--max-rpm", type=int, default=120)
    ap.add_argument("--max-rpm-market", type=int, default=20, help="weekday market hours or pipeline busy")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    throttle_http(args.max_rpm, args.max_rpm_market, busy=pipeline_busy)
    last = args.end or last_complete_session()
    if not is_trading_day(last):
        raise SystemExit(f"--end {last} is not a trading day")
    run([s.upper() for s in args.symbols], args.start, last, out_dir=args.out or out_dir_for(args.feed),
        force=args.force, feed=args.feed)


if __name__ == "__main__":
    main()
