"""Build the RESEARCH extended-hours store: 1-minute SIP bars for the pre-market plus the opening
half hour, and for the after-hours session, every stock in the point-in-time universe, from 2016.

Why these windows (measured 2026-11-30): Alpaca pages intraday bars by the underlying 1-minute bars
(about 10,000 per request) whatever the requested bar size, so 1-minute bars cost the same as
30-minute ones. For the ~4,300-4,900 stocks alive on a day:
    04:00-10:00 ET   81k-158k bars, 9-19 requests
    close..+4h       12k-50k bars,  5-7 requests
    10:00-16:00      0.9-1.0M bars, 91-107 requests   <- already in bars_1h_sip_adj, not fetched here
so the two windows cost ~55k requests for 2016-2026 instead of ~330k for full days.

Windows per trading day D (New York time; early closes from core.calendar):
    pre_open  [04:00, 10:00)        pre-market + the 09:30-10:00 bar missing from the hourly caches
    post      [close, close + 4h)   16:00-20:00, or 13:00-17:00 after an early close
Symbols on D: PIT stocks whose life (Data/research/pit_universe/securities.parquet) covers D with a
5-day margin, plus the context/sector/broad ETFs; for days after the PIT table was built, also the
current shared universe (new listings). Dead symbols cost nothing (no bars, no pages).

Output (live code never reads this directory):
    Data/research/bars_1m_ext_sip_adj/minute/{YYYY}/{YYYY-MM-DD}.parquet   one file per session
        columns symbol, timestamp (bar start, UTC), open, high, low, close, volume, trade_count, vwap, window
    Data/research/bars_1m_ext_sip_adj/daily/part-NNNN.parquet              official daily bars (RTH OHLC;
        volume includes extended hours), fetched with --daily so prior close / high / low share the
        minute store's adjustment snapshot
    Data/research/bars_1m_ext_sip_adj/_days.jsonl                          one line per fetched session
Feed SIP, adjustment "all" (split + dividend), like bars_1h_sip_adj: prices are a snapshot as of the
fetch time. Ratios are unaffected; absolute price/volume thresholds (the scalper's $1-20, 250k shares)
need raw data and must not be applied to this store.

    .venv/bin/python -m scripts.research_data.fetch_research_bars_1m_ext --daily          # daily bars first (~15 min)
    .venv/bin/python -m scripts.research_data.fetch_research_bars_1m_ext                  # all missing sessions, newest first
    .venv/bin/python -m scripts.research_data.fetch_research_bars_1m_ext --start 2026-11-01 --max-rpm 100
"""
from __future__ import annotations

import argparse
import json
import logging
import time as time_mod
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from core.calendar import is_trading_day, session_close_time
from scripts.research_data.fetch_research_bars_1d import ETFS, REPO, throttle_http
from strategies.momentum_expansion.config.momentum_config import CONTEXT_TICKERS, SECTOR_ETFS

ET = ZoneInfo("America/New_York")
OUT_DIR = REPO / "Data" / "research" / "bars_1m_ext_sip_adj"
SECURITIES = REPO / "Data" / "research" / "pit_universe" / "securities.parquet"
UNIVERSE_CSV = REPO / "Data" / "shared" / "universe" / "shared_universe.csv"
FIRST_DAY = date(2016, 1, 4)
FEED, ADJUSTMENT = "sip", "all"
BATCH = 1000            # symbols per request; ~6 KB of query string
LIFE_MARGIN = timedelta(days=5)
SIP_DELAY = timedelta(minutes=20)   # newest 15 minutes of SIP need a paid plan; margin
COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap", "window"]

logger = logging.getLogger("fetch_research_bars_1m_ext")


def windows(day: date) -> dict[str, tuple[datetime, datetime]]:
    """The two fetch windows of a trading day, as aware New York datetimes [start, end)."""
    close = datetime.combine(day, session_close_time(day), ET)
    return {
        "pre_open": (datetime.combine(day, time(4, 0), ET), datetime.combine(day, time(10, 0), ET)),
        "post": (close, close + timedelta(hours=4)),
    }


LIVE_JOBS_LOCK = REPO / "Data" / "runtime" / "live_data_jobs.lock"


def pipeline_busy(lock: Path = LIVE_JOBS_LOCK) -> bool:
    """True while a nightly/weekly data job owns the shared lock: owners write
    `<job> pid=N started=...` into it and truncate it on exit. Reads only; taking the flock
    here, even briefly, could make a pipeline starting at that instant skip its run."""
    import os
    import re

    try:
        text = lock.read_text()
    except OSError:
        return False
    m = re.search(r"pid=(\d+)", text)
    if not m:
        return False
    try:
        os.kill(int(m.group(1)), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def trading_days(first: date, last: date) -> list[date]:
    days, d = [], first
    while d <= last:
        if is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    return days


def last_complete_session(now: datetime | None = None) -> date:
    """Newest trading day whose after-hours window ended at least SIP_DELAY ago."""
    now = now or datetime.now(timezone.utc)
    d = now.astimezone(ET).date()
    while True:
        if is_trading_day(d) and windows(d)["post"][1] + SIP_DELAY <= now:
            return d
        d -= timedelta(days=1)


class SymbolLives:
    """Which symbols to request on a given day (PIT lives + ETFs + post-build listings)."""

    def __init__(self, securities: pd.DataFrame, extra_after_build: list[str], etfs: list[str]):
        sec = securities[securities["kind"] == "stock"].copy()
        self.built = pd.Timestamp(sec["last_bar"].max()).date()
        sec["first"] = pd.to_datetime(sec["first_bar"], utc=True).dt.date
        sec["last"] = pd.to_datetime(sec["last_bar"], utc=True).dt.date
        # still trading when the table was built -> alive until today
        still = sec["last"] >= self.built - LIFE_MARGIN
        sec.loc[still, "last"] = date.max - timedelta(days=10)
        self.sec = sec[["symbol", "first", "last"]]
        self.extra = sorted(set(extra_after_build))
        self.etfs = sorted(set(etfs))

    def on(self, day: date) -> list[str]:
        s = self.sec
        alive = s[(s["first"] - LIFE_MARGIN <= day) & (s["last"] + LIFE_MARGIN >= day)]["symbol"]
        out = set(alive.astype(str).str.upper()) | set(self.etfs)
        if day > self.built:
            out |= set(self.extra)
        return sorted(out)

    def all(self) -> list[str]:
        return sorted(set(self.sec["symbol"].astype(str).str.upper()) | set(self.etfs) | set(self.extra))


def load_lives() -> SymbolLives:
    sec = pd.read_parquet(SECURITIES, columns=["symbol", "kind", "first_bar", "last_bar"])
    extra = pd.read_csv(UNIVERSE_CSV, usecols=["ticker"])["ticker"].dropna().astype(str).str.upper().tolist()
    return SymbolLives(sec, extra, list(ETFS) + list(CONTEXT_TICKERS) + list(SECTOR_ETFS))


def _client():
    from alpaca.data.historical import StockHistoricalDataClient
    from core.API.Alpaca_API.core.config import AlpacaConfig

    cfg = AlpacaConfig.from_env()
    return StockHistoricalDataClient(api_key=cfg.key_id, secret_key=cfg.secret_key)


def _get_bars(client, symbols: list[str], timeframe, start: datetime, end: datetime,
              adjustment: str = ADJUSTMENT, feed: str = "sip") -> pd.DataFrame:
    """One multi-symbol request (all pages) with retry on rate limits / transient errors."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest

    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=timeframe, start=start, end=end,
                           adjustment=Adjustment(adjustment), feed=DataFeed(feed), limit=None)
    for attempt in range(1, 7):
        try:
            df = client.get_stock_bars(req).df
            break
        except Exception as exc:  # noqa: BLE001 - classify, retry, else raise
            msg = str(exc).lower()
            transient = any(k in msg for k in ("429", "too many", "rate", "timeout", "timed out", "502", "503", "504",
                                                "connection"))
            if not transient or attempt == 6:
                raise
            time_mod.sleep(min(120, 5 * 2 ** attempt))
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS[:-1])
    df = df.reset_index()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def fetch_day(client, day: date, symbols: list[str]) -> pd.DataFrame:
    from alpaca.data.timeframe import TimeFrame

    parts = []
    for name, (start, end) in windows(day).items():
        for i in range(0, len(symbols), BATCH):
            # Alpaca's `end` is inclusive (a 10:00 bar came back for end=10:00); stop one second short
            df = _get_bars(client, symbols[i:i + BATCH], TimeFrame.Minute, start, end - timedelta(seconds=1))
            if not df.empty:
                parts.append(df.assign(window=name))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[COLUMNS]
    dup = out.duplicated(["symbol", "timestamp"])
    if dup.any():
        raise ValueError(f"{day}: {int(dup.sum())} duplicate symbol/timestamp rows across windows/batches")
    # every bar must sit inside its window (a bar outside means the request bounds were wrong)
    for name, (start, end) in windows(day).items():
        w = out["window"] == name
        ts = out.loc[w, "timestamp"]
        bad = (ts < pd.Timestamp(start)) | (ts >= pd.Timestamp(end))
        if bad.any():
            raise ValueError(f"{day} {name}: {int(bad.sum())} bars outside [{start}, {end})")
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def day_path(day: date, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / "minute" / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet"


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def run_minutes(first: date, last: date, *, out_dir: Path, newest_first: bool, force: bool) -> None:
    lives = load_lives()
    days = [d for d in trading_days(first, last) if force or not day_path(d, out_dir).exists()]
    if newest_first:
        days = days[::-1]
    logger.info("%d sessions to fetch (%s .. %s)", len(days), first, last)
    client = _client()
    log_path = out_dir / "_days.jsonl"
    t0 = time_mod.time()
    for k, day in enumerate(days, 1):
        syms = lives.on(day)
        df = fetch_day(client, day, syms)
        _atomic_parquet(df, day_path(day, out_dir))
        rec = {"day": day.isoformat(), "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "symbols_requested": len(syms), "symbols_with_bars": int(df["symbol"].nunique()),
               "bars": int(len(df)), "bars_pre_open": int((df["window"] == "pre_open").sum()),
               "bars_post": int((df["window"] == "post").sum()), "feed": FEED, "adjustment": ADJUSTMENT}
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if k % 20 == 0 or k == len(days):
            rate = k / max(time_mod.time() - t0, 1) * 3600
            logger.info("%d/%d sessions (last %s, %d bars); %.0f sessions/h", k, len(days), day, len(df), rate)


def run_daily(*, out_dir: Path, end_day: date, adjustment: str = ADJUSTMENT) -> None:
    """Official daily bars for every symbol, same feed, in one snapshot. adjustment "all" (default)
    shares the minute store's basis -> daily/; "raw" (as traded) -> daily_raw/, whose ratio to the
    adjusted bars gives the per-session adjustment factor for absolute price/volume thresholds."""
    from alpaca.data.timeframe import TimeFrame

    lives = load_lives()
    syms = lives.all()
    client = _client()
    start = datetime.combine(FIRST_DAY - timedelta(days=40), time(0, 0), ET)   # ATR/ADV warm-up
    # the newest 15 minutes of SIP are refused on this plan ("subscription does not permit querying
    # recent SIP data"), so never ask past now - SIP_DELAY
    end = min(datetime.combine(end_day + timedelta(days=1), time(0, 0), ET), datetime.now(timezone.utc) - SIP_DELAY)
    ddir = out_dir / ("daily" if adjustment == ADJUSTMENT else f"daily_{adjustment}")
    ddir.mkdir(parents=True, exist_ok=True)
    per = 100   # 100 symbols x ~2,750 bars = ~28 pages per request series
    for n, i in enumerate(range(0, len(syms), per)):
        path = ddir / f"part-{n:04d}.parquet"
        df = _get_bars(client, syms[i:i + per], TimeFrame.Day, start, end, adjustment)
        _atomic_parquet(df[[c for c in COLUMNS[:-1] if c in df.columns]], path)
        if n % 10 == 0:
            logger.info("daily: %d/%d symbols", min(i + per, len(syms)), len(syms))
    meta = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbols": len(syms),
            "start": start.isoformat(), "end": end.isoformat(), "feed": FEED, "adjustment": adjustment,
            "note": "RTH official open/high/low/close; volume includes extended hours (checked SPY/SOUN 2025-06-11)"}
    (ddir / "_manifest.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument("--end", type=date.fromisoformat, help="default: newest session whose after-hours window is complete")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--oldest-first", action="store_true")
    ap.add_argument("--force", action="store_true", help="refetch sessions that already have a file")
    ap.add_argument("--daily", action="store_true", help="fetch the official daily bars instead of minute windows")
    ap.add_argument("--daily-adjustment", choices=["all", "raw"], default=ADJUSTMENT,
                    help="with --daily: 'raw' writes as-traded bars to daily_raw/")
    ap.add_argument("--max-rpm", type=int, default=150, help="HTTP requests/min (Alpaca account limit is 200)")
    ap.add_argument("--max-rpm-market", type=int, default=60,
                    help="the same on weekdays 08:00-17:00 ET and while a nightly/weekly data job holds the lock")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("core").setLevel(logging.WARNING)
    throttle_http(args.max_rpm, args.max_rpm_market, busy=pipeline_busy)
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO / args.out_dir
    end = args.end or last_complete_session()
    if args.daily:
        run_daily(out_dir=out_dir, end_day=end, adjustment=args.daily_adjustment)
    else:
        run_minutes(args.start, end, out_dir=out_dir, newest_first=not args.oldest_first, force=args.force)


if __name__ == "__main__":
    main()
