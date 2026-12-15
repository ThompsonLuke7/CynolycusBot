"""Fetch SIP bars for the opening-discovery base-rate replay (read-only research).

Universe: the live opening-discovery top-750 list as of 2026-12-08 plus SPY/QQQ.
This is today's list applied to past dates, so it is survivor-shaped (names that are
liquid now). Window 2026-04-01..2026-05-14 sits before the sealed test start
(2026-05-15); 2026-12-08 is fetched only to describe the review day, never to tune.

Usage:
  python research/in_play_scanner_2026-12-08/01_fetch_bars.py daily
  python research/in_play_scanner_2026-12-08/01_fetch_bars.py days 2026-04-01 2026-04-02 ...
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from alpaca.data.enums import Adjustment, DataFeed  # noqa: E402
from alpaca.data.historical import StockHistoricalDataClient  # noqa: E402
from alpaca.data.requests import StockBarsRequest  # noqa: E402
from alpaca.data.timeframe import TimeFrame  # noqa: E402

from core.API.Alpaca_API.market_data.fetch_intraday import AlpacaConfig  # noqa: E402
from strategies.intraday_structure.candidate_sources import load_opening_baselines  # noqa: E402
from strategies.intraday_structure.config import load_config  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
CONFIG = REPO / "strategies/intraday_structure/config/intraday_structure_v1.json"
UNIVERSE_ASOF = dt.date(2026, 12, 8)


def universe() -> list[str]:
    pol = load_config(CONFIG).opening_discovery
    loaded = load_opening_baselines(
        str(REPO / pol.universe_path), top_n=pol.top_n, session_date=UNIVERSE_ASOF,
        daily_bars_dir=str(REPO / pol.daily_bars_dir),
    )
    return sorted(set(loaded.symbols) | {"SPY", "QQQ"})


def client() -> StockHistoricalDataClient:
    cfg = AlpacaConfig.from_env()
    return StockHistoricalDataClient(api_key=cfg.key_id, secret_key=cfg.secret_key)


def _write(df, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.reset_index().to_parquet(tmp)
    os.replace(tmp, path)


def fetch_daily(cli, syms: list[str]) -> None:
    for name, start, end in (
        ("daily_spring.parquet", dt.datetime(2026, 2, 15, tzinfo=dt.timezone.utc),
         dt.datetime(2026, 5, 15, tzinfo=dt.timezone.utc)),
        ("daily_dec.parquet", dt.datetime(2026, 10, 25, tzinfo=dt.timezone.utc),
         dt.datetime(2026, 12, 8, 4, tzinfo=dt.timezone.utc)),
    ):
        path = CACHE / name
        if path.exists():
            continue
        req = StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Day, start=start, end=end,
                               feed=DataFeed.SIP, adjustment=Adjustment.RAW)
        _write(cli.get_stock_bars(req).df, path)
        print(name, "ok", flush=True)


def fetch_day(cli, syms: list[str], day: dt.date) -> None:
    path = CACHE / f"m1_{day}.parquet"
    if path.exists():
        return
    offset = -5 if day >= dt.date(2026, 11, 2) else -4  # EST after 2026-11-01, EDT in spring
    tz = dt.timezone(dt.timedelta(hours=offset))
    req = StockBarsRequest(
        symbol_or_symbols=syms, timeframe=TimeFrame.Minute,
        start=dt.datetime.combine(day, dt.time(9, 30), tz),
        end=dt.datetime.combine(day, dt.time(16, 0), tz),
        feed=DataFeed.SIP, adjustment=Adjustment.RAW,
    )
    _write(cli.get_stock_bars(req).df, path)
    print(day, "ok", flush=True)


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    mode, args = sys.argv[1], sys.argv[2:]
    syms, cli = universe(), client()
    if mode == "daily":
        fetch_daily(cli, syms)
    elif mode == "days":
        # One sequential worker: the live server shares this account's Alpaca rate limit.
        for raw in args:
            for attempt in range(5):
                try:
                    fetch_day(cli, syms, dt.date.fromisoformat(raw))
                    break
                except Exception as exc:  # 429 from the shared account limit: back off, retry
                    print(raw, "retry", attempt, str(exc)[:80], flush=True)
                    time.sleep(60)
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
