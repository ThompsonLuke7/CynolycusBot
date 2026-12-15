"""Fetch the 2025 inputs for the pre-registered trigger test (read-only research).

See PREREGISTRATION.md. One sequential Alpaca worker: the live server shares the
account's rate limit. Every step skips files that already exist, so a killed run
resumes where it stopped.

  .venv/bin/python research/in_play_prereg_2026-12-10/01_fetch.py universe   # freeze the 12-08 list
  .venv/bin/python research/in_play_prereg_2026-12-10/01_fetch.py daily
  .venv/bin/python research/in_play_prereg_2026-12-10/01_fetch.py minutes
  .venv/bin/python research/in_play_prereg_2026-12-10/01_fetch.py news
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from core.calendar import is_trading_day  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
UNIVERSE_FILE = HERE / "universe_20261208.txt"
ET = ZoneInfo("America/New_York")
FIRST, LAST = dt.date(2025, 1, 2), dt.date(2025, 12, 31)


def sessions() -> list[dt.date]:
    out, d = [], FIRST
    while d <= LAST:
        if is_trading_day(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def freeze_universe() -> None:
    """The live opening-discovery top-750 as of 2026-12-08 + SPY/QQQ (the spring replay's list)."""
    if UNIVERSE_FILE.exists():
        print("universe already frozen:", len(UNIVERSE_FILE.read_text().split()))
        return
    from strategies.intraday_structure.candidate_sources import load_opening_baselines
    from strategies.intraday_structure.config import load_config

    pol = load_config(REPO / "strategies/intraday_structure/config/intraday_structure_v1.json").opening_discovery
    loaded = load_opening_baselines(str(REPO / pol.universe_path), top_n=pol.top_n,
                                    session_date=dt.date(2026, 12, 8), daily_bars_dir=str(REPO / pol.daily_bars_dir))
    syms = sorted(set(loaded.symbols) | {"SPY", "QQQ"})
    UNIVERSE_FILE.write_text("\n".join(syms) + "\n")
    print("froze", len(syms), "symbols")


def universe() -> list[str]:
    return UNIVERSE_FILE.read_text().split()


def _client():
    from alpaca.data.historical import StockHistoricalDataClient

    from core.API.Alpaca_API.core.config import AlpacaConfig

    cfg = AlpacaConfig.from_env()
    return StockHistoricalDataClient(api_key=cfg.key_id, secret_key=cfg.secret_key)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _retry(fn, label: str):
    for attempt in range(6):
        try:
            return fn()
        except Exception as exc:  # 429s from the shared account limit: back off and retry
            print(label, "retry", attempt, str(exc)[:100], flush=True)
            time.sleep(60)
    raise RuntimeError(f"{label}: gave up after 6 attempts")


def fetch_daily() -> None:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    path = CACHE / "daily_2025.parquet"
    if path.exists():
        return
    cli, syms, frames = _client(), universe(), []
    for i in range(0, len(syms), 400):
        req = StockBarsRequest(symbol_or_symbols=syms[i:i + 400], timeframe=TimeFrame.Day,
                               start=dt.datetime(2024, 11, 1, tzinfo=ET), end=dt.datetime(2026, 1, 2, tzinfo=ET),
                               feed=DataFeed.SIP, adjustment=Adjustment.RAW)
        frames.append(_retry(lambda: cli.get_stock_bars(req).df.reset_index(), f"daily[{i}]"))
    _write(pd.concat(frames, ignore_index=True), path)
    print("daily ok", flush=True)


def fetch_minutes() -> None:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cli, syms = _client(), universe()
    for day in sessions():
        path = CACHE / f"m1_{day}.parquet"
        if path.exists():
            continue
        req = StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Minute,
                               start=dt.datetime.combine(day, dt.time(9, 30), ET),
                               end=dt.datetime.combine(day, dt.time(16, 0), ET),
                               feed=DataFeed.SIP, adjustment=Adjustment.RAW)
        began = time.monotonic()
        df = _retry(lambda: cli.get_stock_bars(req).df.reset_index(), str(day))
        _write(df, path)
        print(day, "ok", len(df), f"{time.monotonic() - began:.0f}s", flush=True)


def fetch_news() -> None:
    """All Alpaca news 08:00-15:00 ET per session (triggers run 09:45-15:00, news window 60 min)."""
    from alpaca.data.historical.news import NewsClient

    from core.API.Alpaca_API.core.config import AlpacaConfig
    from signals.news.sources import fetch_alpaca_news

    cfg = AlpacaConfig.from_env()
    client = NewsClient(api_key=cfg.key_id, secret_key=cfg.secret_key)
    wanted = set(universe())
    for day in sessions():
        path = CACHE / f"news_{day}.parquet"
        if path.exists():
            continue
        start, end = dt.datetime.combine(day, dt.time(8, 0), ET), dt.datetime.combine(day, dt.time(15, 0), ET)
        df = _retry(lambda: fetch_alpaca_news(wanted, start=start, end=end, client=client), f"news {day}")
        keep = ["ticker", "timestamp", "headline", "source_record_id", "content_hash"]
        _write(df[[c for c in keep if c in df.columns]], path)
        print(day, "news", len(df), flush=True)


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode == "universe":
        freeze_universe()
    elif mode == "daily":
        fetch_daily()
    elif mode == "minutes":
        fetch_minutes()
    elif mode == "news":
        fetch_news()
    elif mode == "all":
        freeze_universe()
        fetch_daily()
        fetch_news()
        fetch_minutes()
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
