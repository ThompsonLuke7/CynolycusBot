"""Inputs for one completed session, fetched once and cached (raw, never rewritten).

Sources (data endpoints only; this package never calls order or account endpoints):
  - Alpaca SIP minute bars, extended hours (prior session 04:00 ET to the session's 20:00 ET).
  - Alpaca SIP daily bars for the prior-session ATR (sessions strictly before the replayed one).
  - Alpaca OPRA trade prints (/v1beta1/options/trades, 15 minutes late; served for expired and
    unexpired contracts). There are no historical option quotes on this plan, so prices are trades.
Cache: Data/research/level_fade_shadow/cache/<session>/.
"""
from __future__ import annotations

import logging
import time as _time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from strategies.level_fade_shadow.levels import ET, to_et_index

logger = logging.getLogger("level_fade_shadow.data")
REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "Data" / "research" / "level_fade_shadow"
CACHE_ROOT = OUT_ROOT / "cache"


def _fetch_bars(symbol: str, start: datetime, end: datetime, timeframe: str) -> pd.DataFrame:
    from alpaca.data.enums import DataFeed

    from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday
    df = fetch_intraday(ticker=symbol, start=start, end=end, timeframe=timeframe, limit=None, adjustment="raw",
                        feed=DataFeed.SIP, regular_hours_only=False, skip_delisted=False)
    if df is None or df.empty:
        raise RuntimeError(f"no {timeframe} SIP bars for {symbol} {start}..{end}")
    return df


def minute_bars(symbol: str, session: date, prev_session: date, cache_dir: Path) -> pd.DataFrame:
    """Extended-hours minute bars, prior session through the replayed session, indexed by bar start (ET)."""
    path = cache_dir / f"{symbol}_1m.parquet"
    if not path.exists():
        start = pd.Timestamp(datetime.combine(prev_session, datetime.min.time()).replace(hour=4), tz=ET)
        end = pd.Timestamp(datetime.combine(session, datetime.min.time()).replace(hour=20), tz=ET)
        df = _fetch_bars(symbol, start.tz_convert("UTC").to_pydatetime(), end.tz_convert("UTC").to_pydatetime(), "1Min")
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    return to_et_index(pd.read_parquet(path))


def check_complete(rth: pd.DataFrame, session: date) -> None:
    """Fail fast on a partial session (fetched too early, or a data gap)."""
    from core.calendar.us_market_calendar import session_close_time
    close = session_close_time(session)
    expected = (close.hour * 60 + close.minute) - (9 * 60 + 30)
    if rth.empty:
        raise RuntimeError(f"{session}: no regular-session bars")
    last = rth.index[-1].time()
    if (last.hour * 60 + last.minute) < (close.hour * 60 + close.minute) - 2 or len(rth) < 0.95 * expected:
        raise RuntimeError(f"{session}: incomplete session ({len(rth)}/{expected} bars, last {last})")


def prior_atr(symbol: str, session: date, n: int, cache_dir: Path) -> float:
    """Mean true range of the n sessions before ``session`` (daily SIP bars, regular hours)."""
    path = cache_dir / f"{symbol}_1d.parquet"
    if not path.exists():
        start = datetime.combine(session - timedelta(days=3 * n + 15), datetime.min.time(), tzinfo=timezone.utc)
        end = datetime.combine(session, datetime.min.time(), tzinfo=timezone.utc)
        df = _fetch_bars(symbol, start, end, "1Day")
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    d = pd.read_parquet(path)
    d = d.set_index(pd.to_datetime(d["timestamp"], utc=True)) if "timestamp" in d.columns else d
    d = d.sort_index()
    d = d[d.index.tz_convert(ET).date < session]
    if len(d) < n + 1:
        raise RuntimeError(f"{session}: only {len(d)} prior daily bars for {symbol} ATR")
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


PrintFetcher = Callable[[str, datetime, datetime], pd.DataFrame]


def alpaca_print_fetcher() -> PrintFetcher:
    """Trade prints for one contract via the data endpoint only."""
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
    client = AlpacaOptionsClient()

    def fetch(occ: str, start: datetime, end: datetime) -> pd.DataFrame:
        rows, token = [], None
        while True:
            params = {"symbols": occ, "start": start.isoformat(), "end": end.isoformat(), "limit": 10000}
            if token:
                params["page_token"] = token
            for attempt in range(4):
                try:
                    resp = client.get_option_trades(**params)
                    break
                except Exception:  # noqa: BLE001 - transient HTTP errors: back off, then re-raise
                    if attempt == 3:
                        raise
                    _time.sleep(2 ** attempt)
            rows += [{"ts": x["t"], "price": float(x["p"]), "size": int(x["s"]), "cond": x.get("c")}
                     for x in (resp.get("trades") or {}).get(occ) or []]
            token = resp.get("next_page_token")
            if not token:
                break
        df = pd.DataFrame(rows, columns=["ts", "price", "size", "cond"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df.sort_values("ts").reset_index(drop=True)
    return fetch


class PrintStore:
    """Session prints per contract, cached on disk; an empty result is cached too (contract absent)."""

    def __init__(self, session: date, cache_dir: Path, fetcher: PrintFetcher | None):
        self.session, self.dir, self.fetcher = session, cache_dir / "prints", fetcher
        self._mem: dict[str, pd.DataFrame] = {}
        self.fetched = 0

    def get(self, occ: str) -> pd.DataFrame:
        if occ in self._mem:
            return self._mem[occ]
        path = self.dir / f"{occ}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
        else:
            if self.fetcher is None:
                raise RuntimeError(f"no cached prints for {occ} and no fetcher")
            start = pd.Timestamp(datetime.combine(self.session, datetime.min.time()).replace(hour=9, minute=30), tz=ET)
            end = start + pd.Timedelta(hours=7)
            df = self.fetcher(occ, start.tz_convert("UTC").to_pydatetime(), end.tz_convert("UTC").to_pydatetime())
            self.fetched += 1
            self.dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        self._mem[occ] = df
        return df
