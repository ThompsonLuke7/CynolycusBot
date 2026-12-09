"""Archive Schwab one-minute bars for the futures roots and market-internals indices (immutable, per symbol per day).

Why: Schwab's price-history endpoint serves one-minute bars for futures (the full ~23-hour Globex day) and for index
symbols such as $TICK and $ADD, but keeps only the latest ~40,000 bars or ~48 days, whichever is shorter (2026-12-07:
liquid futures from 2026-10-26 18:12 ET, about 29 Globex days; thinner ones such as /RB /SR3 and the indices from
2026-10-21/22). The archive must therefore run at least every four weeks. Archiving nightly turns that rolling window into a permanent history, and the stream recorder's
outages can be backfilled from it for up to six weeks. These are bars, not ticks or depth.

What: Data/stream_recordings/schwab_bars_1m/{futures|indices}/{NAME}/{YYYY-MM-DD}.parquet, one file per symbol per
completed ET calendar day (a futures Sunday holds 18:00-24:00 ET; regroup to the CME 18:00-17:00 trade date in
research). Columns: symbol, contract_at_fetch, bar_start_utc, et_date, open, high, low, close, volume, fetched_at_utc.
An existing file is never overwritten. Each run starts the day after the newest archived day of that symbol, so a
failed night is picked up by the next one.

Traps (verified 2026-12-07):
  * History follows the ACTIVE contract only. Asking for a deferred month (/ESH27) silently returns the front month's
    bars, so only roots are archived. contract_at_fetch is the contract Schwab's root pointed at when the bars were
    fetched; for days fetched before a roll (the first backfill) it can name the wrong month.
  * One response is capped at 40,000 candles without any warning, so requests go in 10-day windows.
  * When a request starts more than 30 days back (first run, or a long outage), its first day may have been cut by
    the rolling window's left edge, so that day is dropped. Recent requests keep every day (a Sunday evening or a
    Monday after a weekend start is a whole day, not a cut one).

--daily also writes Schwab's daily bars since 2000 as an as-of snapshot, Data/stream_recordings/schwab_bars_1d/
{fetch date}/{futures|indices}/{NAME}.parquet, days before today (Chicago date) only. For futures that is a continuous front-month series, unadjusted, rolled
by Schwab's own rule (unknown); level gaps at rolls are not market moves.

Read-only market data. Usage:
    .venv/bin/python -u -m scripts.stream_recorder.futures_bars [--symbols /ES,$TICK] [--daily]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.stream_recorder.futures import FUTURES_ROOTS, MARKET_INDICES, NO_HISTORY

REPO = Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
OUT_1M = REPO / "Data" / "stream_recordings" / "schwab_bars_1m"
OUT_1D = REPO / "Data" / "stream_recordings" / "schwab_bars_1d"
LOOKBACK_DAYS = 50  # beyond Schwab's ~6-week minute window, so a first run takes everything there is
EDGE_RISK_DAYS = 30  # a request starting further back than this may meet the window's rolling left edge
WINDOW_DAYS = 10  # <= 14,400 one-minute bars per request; Schwab caps a response at 40,000
SETTLE = timedelta(minutes=30)  # a calendar day is complete 30 min after ET midnight
REQUEST_SLEEP = 0.6  # Schwab allows 120 market-data requests a minute
COLUMNS = ["symbol", "contract_at_fetch", "bar_start_utc", "et_date", "open", "high", "low", "close", "volume",
           "fetched_at_utc"]

logger = logging.getLogger("futures_bars")


def symbol_dir(root: Path, symbol: str) -> Path:
    kind = "futures" if symbol.startswith("/") else "indices"
    return root / kind / symbol.lstrip("/$")


def candles_frame(candles: list[dict], symbol: str, contract: str, fetched_at: datetime) -> pd.DataFrame:
    """Schwab candles -> one row per bar, with the ET date of the bar start. Fails on conflicting duplicates."""
    if not candles:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(candles)
    df["bar_start_utc"] = pd.to_datetime(df["datetime"], unit="ms", utc=True)
    df["et_date"] = df["bar_start_utc"].dt.tz_convert(ET).dt.date
    df["symbol"], df["contract_at_fetch"] = symbol, contract
    df["fetched_at_utc"] = pd.Timestamp(fetched_at)
    df = df[COLUMNS].drop_duplicates()
    if df["bar_start_utc"].duplicated().any():
        raise ValueError(f"{symbol}: conflicting bars for the same minute")
    return df.sort_values("bar_start_utc").reset_index(drop=True)


def complete_days(df: pd.DataFrame, requested_start: date, now_et: datetime) -> dict[date, pd.DataFrame]:
    """Split bars by ET date, keeping only finished days and dropping a first day the rolling window may have cut."""
    if df.empty:
        return {}
    last_complete = (now_et - SETTLE).date() - timedelta(days=1)
    days = {d: g.reset_index(drop=True) for d, g in df.groupby("et_date") if d <= last_complete}
    if requested_start < now_et.date() - timedelta(days=EDGE_RISK_DAYS):
        days.pop(min(df["et_date"]), None)
    return days


def latest_archived(sym_dir: Path) -> date | None:
    dates = [date.fromisoformat(p.stem) for p in sym_dir.glob("????-??-??.parquet")]
    return max(dates) if dates else None


def write_day(sym_dir: Path, day: date, frame: pd.DataFrame) -> bool:
    """Write one day once; an existing file is left untouched."""
    path = sym_dir / f"{day.isoformat()}.parquet"
    if path.exists():
        return False
    sym_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.rename(path)
    return True


def fetch_minutes(client, symbol: str, start: date, end: date) -> tuple[list[dict], str]:
    """All one-minute candles in [start, end) ET dates, in WINDOW_DAYS requests; returns (candles, response symbol)."""
    candles: list[dict] = []
    contract = symbol
    a = start
    while a < end:
        b = min(a + timedelta(days=WINDOW_DAYS), end)
        resp = client.get_price_history_every_minute(
            symbol, start_datetime=datetime.combine(a, datetime.min.time(), ET),
            end_datetime=datetime.combine(b, datetime.min.time(), ET) - timedelta(milliseconds=1),
            need_extended_hours_data=True)
        resp.raise_for_status()
        body = resp.json()
        batch = body.get("candles") or []
        if len(batch) >= 40_000:
            raise RuntimeError(f"{symbol}: response hit Schwab's 40,000-candle cap for {a}..{b}")
        candles += batch
        contract = body.get("symbol") or contract
        a = b
        time.sleep(REQUEST_SLEEP)
    return candles, contract


def archive_symbol(client, symbol: str, root: Path, now_et: datetime) -> dict:
    sym_dir = symbol_dir(root, symbol)
    latest = latest_archived(sym_dir)
    start = latest + timedelta(days=1) if latest else (now_et.date() - timedelta(days=LOOKBACK_DAYS))
    end = (now_et - SETTLE).date()  # exclusive: the last complete day is end - 1
    if start >= end:
        return {"symbol": symbol, "written": 0, "note": "up to date"}
    candles, contract = fetch_minutes(client, symbol, start, end)
    if not candles:
        if latest is None:  # never archived and nothing served: Schwab keeps no history for this symbol
            raise RuntimeError(f"{symbol}: Schwab returned no minute bars for {start}..{end}")
        return {"symbol": symbol, "written": 0, "note": f"no bars {start}..{end} (weekend/holiday)"}
    frame = candles_frame(candles, symbol, contract, datetime.now(timezone.utc))
    days = complete_days(frame, start, now_et)
    written = sum(write_day(sym_dir, d, g) for d, g in sorted(days.items()))
    return {"symbol": symbol, "contract": contract, "written": written, "bars": int(len(frame)),
            "first_day": min(days).isoformat() if days else None, "last_day": max(days).isoformat() if days else None}


def snapshot_daily(client, symbol: str, root: Path, fetched: date) -> dict:
    path = symbol_dir(root / fetched.isoformat(), symbol).with_suffix(".parquet")
    if path.exists():
        return {"symbol": symbol, "written": 0, "note": "snapshot exists"}
    resp = client.get_price_history_every_day(symbol, start_datetime=datetime(2000, 1, 1, tzinfo=ET),
                                              end_datetime=datetime.now(ET))
    resp.raise_for_status()
    body = resp.json()
    frame = candles_frame(body.get("candles") or [], symbol, body.get("symbol") or symbol, datetime.now(timezone.utc))
    if frame.empty:
        raise RuntimeError(f"{symbol}: Schwab returned no daily bars")
    frame = frame.drop(columns="et_date")
    frame.insert(3, "bar_date_ct", frame["bar_start_utc"].dt.tz_convert(CT).dt.date)  # Schwab stamps 00:00 CT
    # A futures day bar is labeled with its session's date and forms from 17:00 CT the evening before, so a bar dated
    # today (CT) may still be forming: keep finished days only.
    frame = frame[frame["bar_date_ct"] < datetime.now(CT).date()].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    time.sleep(REQUEST_SLEEP)
    return {"symbol": symbol, "written": 1, "bars": int(len(frame)),
            "first": str(frame["bar_date_ct"].min()) if len(frame) else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", default=",".join(s for s in [*FUTURES_ROOTS, *MARKET_INDICES] if s not in NO_HISTORY))
    ap.add_argument("--out", type=Path, default=OUT_1M)
    ap.add_argument("--daily", action="store_true", help="also write an as-of snapshot of daily bars since 2000")
    ap.add_argument("--daily-out", type=Path, default=OUT_1D)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from core.API.Schwab_API.schwab_client import SchwabClient

    client = SchwabClient().client
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    now_et = datetime.now(ET)
    failed = []
    for symbol in symbols:
        jobs = [("minute", lambda: archive_symbol(client, symbol, args.out, now_et))]
        if args.daily:
            jobs.append(("daily", lambda: snapshot_daily(client, symbol, args.daily_out, now_et.date())))
        for kind, job in jobs:
            try:
                logger.info("%s %s", kind, job())
            except Exception as exc:  # one symbol or kind must not stop the others
                failed.append(f"{symbol} {kind}")
                logger.error("%s %s failed: %s: %s", symbol, kind, type(exc).__name__, exc)
    logger.info("done: %d symbols, %d failed %s", len(symbols), len(failed), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
