"""Record Schwab streamer market data (order-book montage + Level 1) to immutable raw JSONL, continuously.

What: NASDAQ_BOOK and NYSE_BOOK (Schwab's multi-venue lit book, every price level Schwab sends, with per-venue
sizes) and LEVELONE_EQUITIES (NBBO, last trade, cumulative volume) for a fixed symbol list; LEVELONE_EQUITIES also
carries the cash indices, VIX term structure and NYSE/Nasdaq internals ($TICK $ADD $TRIN $VOLD ...).
LEVELONE_FUTURES covers 27 futures roots across equity index, rates, FX, energy, metals and crypto, plus the explicit
front and next quarterly /ES and /NQ contracts, resolved at each login (scripts/stream_recorder/futures.py).
Futures are top of book only: Schwab offers no futures depth and no time and sales. Plus LEVELONE_OPTIONS (bid/ask, last trade, cumulative day volume) for the contracts nearest
the money. Option underlyings are the fixed list (10 strikes each side, two nearest expirations), then the pinned
names (the extended-hours option underliers, always streamed), then the most active other names by near-week option
volume in the nightly dealer snapshots; pinned and ranked names get 6 strikes each side in the nearest expiration,
and the pinned ones take up ranked slots, so the contract count does not grow. Ranked again at each daily login.
The contracts are re-chosen from Schwab's option chain at login and every 15 minutes from 07:15 to 16:15 ET, so they
follow price through the 07:30-09:25 early-morning and 16:00-16:15 after-hours option sessions (the chain's
underlyingPrice follows extended-hours trades: 2026-12-21 evening chains sat within a few bp of the after-hours
price, up to 135 bp away from the close). Subscription goes in that priority order, so if Schwab refuses more,
the fixed and pinned names are the ones kept. LEVELONE_OPTIONS is conflated (one
update can cover several trades); it is not a time-and-sales tape. We have no history of any of this; every
unrecorded session is lost.

Where: Data/stream_recordings/schwab/{YYYY-MM-DD}/{SERVICE}.jsonl, keyed by the ET date of receipt. Finished days
are gzipped at rollover and at startup (an existing .gz is never overwritten). One line per streamer message:
    {"recv_ns": local receive time (ns since epoch), "service": ..., "timestamp": Schwab message ms,
     "content": [...exactly what schwab-py passes the handler, fields relabeled to names...]}

Health: Data/runtime/schwab_stream_recorder_status.json every 30 s (connected, per-service counts and last
message time, reconnects, subscription errors, last error). Reconnects with backoff (5 s doubling to 5 min).
Forces a fresh login daily at 03:30 ET, and whenever the stream goes silent for 10 minutes between 07:00 and
20:00 ET on a trading day. Exits with code 2, writing nothing more, if free disk falls below 20 GB.

Minute bars for the live universe (2026-12-14, scripts/stream_recorder/minute_bars.py): the most liquid eligible
names of Data/shared/universe/shared_universe.csv (plus SPY/VIXY, the 30m context ETFs and, since 2026-12-18, every
30m swing model name; names that stopped trading are skipped) ride the same
LEVELONE_EQUITIES subscription, up to Schwab's 3,000-symbol cap. Their messages are NOT written raw (that would be
several GB a day): they feed SIP-equivalent 1-minute bars under Data/stream_recordings/schwab_equity_bars_1m/{day}/ and a
latest-quote snapshot (Data/runtime/schwab_quotes_latest.feather). The raw LEVELONE_EQUITIES file keeps only the
fixed symbols and indices, as before. --minute-universe '' turns this off.

Read-only market data: no order or account endpoints are called. It holds a Schwab streamer connection, so
check Schwab's connection limit before also running the SPY runner with --stream-provider schwab. Schwab allows one
stream per account (a second login closes the first), so anything else we stream must ride on this connection.

    .venv/bin/python -u -m scripts.stream_recorder.schwab_book_recorder [--symbols SPY,QQQ] [--futures /ES]
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import os
import shutil
import signal
import threading
import time
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.stream_recorder.futures import CALENDAR_ROOTS, FUTURES_ROOTS, MARKET_INDICES, calendar_contracts

REPO = Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")
OUT_DIR = REPO / "Data" / "stream_recordings" / "schwab"
STATUS_PATH = REPO / "Data" / "runtime" / "schwab_stream_recorder_status.json"
DEFAULT_EQUITIES = ("SPY", "QQQ", "IWM", "DIA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA",
                    "AVGO", "AMD", "GLD", "SLV", "TLT")
DEFAULT_FUTURES = FUTURES_ROOTS
# Underliers whose options trade 07:30-09:25 and 16:00-16:15 ET (Alpaca's launch list, 2026-12-22; it can change with
# exchange/OCC eligibility). All 29 had option prints 07:30-09:25 on 2026-12-22 and the stocks 16:00-16:15 on 12-21
# (Alpaca condition 'v'; the ETFs' 16:00-16:15 is regular hours, no 'v'). The 13 already in DEFAULT_EQUITIES stay
# there; the rest are pinned into the ranked slots.
EXTENDED_HOURS_OPTION_NAMES = ("AAPL", "AMD", "AMZN", "AVGO", "BABA", "BAC", "F", "GOOG", "GOOGL", "HOOD", "INTC",
                               "META", "MRVL", "MSFT", "MU", "NFLX", "NOK", "NVDA", "ORCL", "PFE", "PLTR", "SNDK",
                               "TSLA", "TSM", "SPY", "QQQ", "IWM", "GLD", "XLF")
DEFAULT_INDICES = MARKET_INDICES
SERVICES = ("NASDAQ_BOOK", "NYSE_BOOK", "LEVELONE_EQUITIES", "LEVELONE_FUTURES", "LEVELONE_OPTIONS")
OPTION_STRIKES_EACH_SIDE = 10
OPTION_EXPIRATIONS = 2
OPTION_WIDE_STRIKES, OPTION_WIDE_EXPIRATIONS = 6, 1  # the liquidity-ranked names beyond the fixed list
# Schwab caps LEVELONE_OPTIONS at 3,000 symbols per stream (code 19 "LEVELONE_OPTIONS=3000", seen 2026-12-05).
# 16 fixed x 80 + 65 ranked x 24 = 2,840 leaves room under the cap; the fixed 16 plus the top 65 others held
# ~89% of captured near-week option volume (2026-11-30..12-04).
OPTION_RANKED_NAMES = 65
OPTION_RANK_DAYS = 5
# Hysteresis: a streamed contract stays subscribed while it is within this many strikes beyond its band, so a
# drifting price does not drop and re-add the edge strikes every 15 minutes (2026-12-07: 218-368 of ~2,836
# contracts swapped per refresh around the open; each swap loses that contract's trades until the next snapshot).
# The held extras only use the room between the ~2,840 core contracts and OPTION_MAX_SYMBOLS.
OPTION_KEEP_EXTRA_STRIKES = 2
OPTION_MAX_SYMBOLS = 2980
DEALER_SNAPSHOTS = REPO / "Data" / "dealer_positioning" / "historical_snapshots"
OPTION_CHUNK = 250
OPTION_REFRESH_SECONDS = 900.0
# Re-choose contracts from just before the 07:30 early-morning option session to the 16:15 after-hours close.
OPTION_REFRESH_START, OPTION_REFRESH_END = dtime(7, 15), dtime(16, 15)
OPTION_FIELDS = ("SYMBOL", "BID_PRICE", "ASK_PRICE", "LAST_PRICE", "TOTAL_VOLUME", "OPEN_INTEREST", "LAST_SIZE",
                 "QUOTE_TIME_MILLIS", "TRADE_TIME_MILLIS")
MIN_FREE_BYTES = 20 * 1024 ** 3
STALE_SECONDS = 600
# Minute bars (scripts/stream_recorder/minute_bars.py). Schwab caps LEVELONE_EQUITIES at 3,000 symbols per stream
# (code 19 "LEVELONE_EQUITIES=3000", measured 2026-12-14); the fixed equities and indices count against it.
MINUTE_ROOT = REPO / "Data" / "stream_recordings" / "schwab_equity_bars_1m"
QUOTES_PATH = REPO / "Data" / "runtime" / "schwab_quotes_latest.feather"
MINUTE_UNIVERSE = REPO / "Data" / "shared" / "universe" / "shared_universe.csv"
LEVELONE_EQUITIES_CAP = 3000
MINUTE_HEADROOM = 20
MINUTE_REQUIRED = ("SPY", "QQQ", "IWM", "DIA", "VIXY", "TLT", "USO", "GLD")   # SPY day trader + 30m context
EQUITY_CHUNK = 250
WS_MAX_BYTES = 64 * 1024 ** 2   # one snapshot of ~2,300 symbols exceeded websockets' 1 MiB default (code 1009)
RELOGIN_AT = dtime(3, 30)
FLUSH_SECONDS, STATUS_SECONDS, DISK_SECONDS = 5.0, 30.0, 300.0

logger = logging.getLogger("schwab_book_recorder")
STOP = threading.Event()


def et_day(ns: int) -> str:
    """ET calendar date of a receive timestamp (directory key)."""
    return datetime.fromtimestamp(ns / 1e9, ET).date().isoformat()


def record_line(service: str, msg: dict, recv_ns: int) -> str:
    return json.dumps({"recv_ns": recv_ns, "service": service, "timestamp": msg.get("timestamp"),
                       "content": msg.get("content")}, separators=(",", ":"), default=str)


def compress_day(day_dir: Path) -> list[Path]:
    """Gzip every finished *.jsonl in a day directory; never overwrite an existing .gz."""
    done = []
    for path in sorted(day_dir.glob("*.jsonl")):
        gz = path.with_name(path.name + ".gz")
        if gz.exists():
            logger.error("refusing to overwrite %s; leaving %s uncompressed", gz, path)
            continue
        tmp = gz.with_name(gz.name + ".tmp")
        with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        tmp.rename(gz)
        path.unlink()
        done.append(gz)
    return done


def compress_finished_days(root: Path, today: str) -> None:
    for day_dir in sorted(p for p in root.glob("????-??-??") if p.is_dir() and p.name < today):
        compress_day(day_dir)


class DayWriter:
    """Append-only per-service JSONL for the current ET day; rolls over and gzips finished days."""

    def __init__(self, root: Path, *, compress_in_background: bool = True) -> None:
        self.root = root
        self.day: str | None = None
        self.files: dict[str, object] = {}
        self.background = compress_in_background

    def write(self, service: str, line: str, recv_ns: int) -> None:
        day = et_day(recv_ns)
        if day != self.day:
            self._roll(day)
        fh = self.files.get(service)
        if fh is None:
            path = self.root / day / f"{service}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = self.files[service] = open(path, "a", buffering=1 << 20)
        fh.write(line + "\n")

    def _roll(self, day: str) -> None:
        old = self.day
        self.close()
        self.day = day
        if old is not None:
            if self.background:
                threading.Thread(target=compress_day, args=(self.root / old,), daemon=True).start()
            else:
                compress_day(self.root / old)

    def flush(self) -> None:
        for fh in self.files.values():
            fh.flush()

    def close(self) -> None:
        for fh in self.files.values():
            fh.flush()
            fh.close()
        self.files = {}


def select_option_contracts(chain: dict, *, strikes_each_side: int = OPTION_STRIKES_EACH_SIDE,
                            expirations: int = OPTION_EXPIRATIONS, today: date | None = None) -> list[str]:
    """Schwab option symbols for the strikes nearest the underlying price in the nearest expirations."""
    spot = chain.get("underlyingPrice")
    if not spot:
        return []
    by_expiry: dict[str, dict[float, list[str]]] = {}
    for side in ("callExpDateMap", "putExpDateMap"):
        for key, strikes in (chain.get(side) or {}).items():
            expiry = key.split(":")[0]
            if today is not None and expiry < today.isoformat():
                continue
            for strike, contracts in strikes.items():
                symbols = [c["symbol"] for c in contracts if c.get("symbol")]
                by_expiry.setdefault(expiry, {}).setdefault(float(strike), []).extend(symbols)
    out: list[str] = []
    for expiry in sorted(by_expiry)[:expirations]:
        strikes = by_expiry[expiry]
        below = sorted((k for k in strikes if k <= spot), reverse=True)[:strikes_each_side]
        above = sorted(k for k in strikes if k > spot)[:strikes_each_side]
        for strike in sorted(below + above):
            out.extend(strikes[strike])
    return out


def rank_option_names(snapshot_root: Path, *, count: int, exclude: set[str], days: int = OPTION_RANK_DAYS) -> list[str]:
    """Most active names by median near-week option volume over the latest nightly dealer snapshots."""
    import pandas as pd

    folders = sorted(p for p in snapshot_root.glob("[0-9]" * 8) if (p / "dealer_level_summary.parquet").exists())
    if not folders:
        raise FileNotFoundError(f"no dealer snapshots under {snapshot_root}")
    frames = [pd.read_parquet(p / "dealer_level_summary.parquet", columns=["symbol", "scope", "total_option_volume"])
              for p in folders[-days:]]
    near = pd.concat(frames)
    near = near[near["scope"] == "daily_week"]
    volume = near.groupby("symbol")["total_option_volume"].median().sort_values(ascending=False)
    return [s for s in volume.index if s not in exclude][:count]


def is_late_option_response(exc: Exception) -> bool:
    """A LEVELONE_OPTIONS command response arriving outside its command (e.g. 'ADD command failed' after a
    symbol-limit refusal). schwab-py raises it from handle_message; it must not tear down the whole stream."""
    response = getattr(exc, "response", None)
    try:
        return response["response"][0]["service"] == "LEVELONE_OPTIONS"
    except (TypeError, KeyError, IndexError):
        return False


def minute_symbols(universe_csv: Path, own_keys: set[str]) -> list[str]:
    """The universe names added to LEVELONE_EQUITIES for minute bars: what fits under the cap beside our own keys.
    Required first: MINUTE_REQUIRED, then every 30m swing model name (2026-12-18, so the SIP-trained 30m model can
    switch to these bars; 32 of them, e.g. TQQQ, SOXL, KRE, IBIT, are not "eligible" in the shared universe). Then
    the most liquid eligible names fill the rest; names that stopped trading hold no slot (minute_bars.stale_names)."""
    from scripts.stream_recorder.minute_bars import select_universe
    from strategies.multi_ticker_swing.live.universe import swing_model_tickers

    cap = LEVELONE_EQUITIES_CAP - len(own_keys) - MINUTE_HEADROOM
    return select_universe(universe_csv, cap=cap, required=[*MINUTE_REQUIRED, *swing_model_tickers()],
                           exclude=set(own_keys))


def is_late_command_response(exc: Exception) -> bool:
    """A late subscription reply ('SUBS command succeeded', 'ADD command failed', a symbol-limit refusal) for the
    options or equities service: schwab-py raises it from handle_message, and it must not drop the stream."""
    response = getattr(exc, "response", None)
    try:
        return response["response"][0]["service"] in ("LEVELONE_OPTIONS", "LEVELONE_EQUITIES")
    except (TypeError, KeyError, IndexError):
        return False


def in_option_refresh_window(now: datetime, trading_day: bool) -> bool:
    """Whether the option contracts are re-chosen now: a trading day, from just before the early-morning option
    session (07:30) to the after-hours close (16:15)."""
    return trading_day and OPTION_REFRESH_START <= now.time() < OPTION_REFRESH_END


def needs_relogin(now: datetime, last_login: datetime, last_msg_monotonic: float, monotonic_now: float,
                  trading_day: bool) -> str | None:
    """Reason to drop and re-login the stream, or None."""
    if now.time() >= RELOGIN_AT and last_login.astimezone(ET).date() < now.date():
        return "daily relogin"
    in_window = trading_day and dtime(7, 0) <= now.time() < dtime(20, 0)
    if in_window and monotonic_now - last_msg_monotonic > STALE_SECONDS:
        return f"no messages for {STALE_SECONDS // 60} min during market window"
    return None


class Recorder:
    def __init__(self, equities: list[str], futures: list[str], root: Path = OUT_DIR,
                 status_path: Path = STATUS_PATH, option_underlyings: list[str] | None = None,
                 option_strikes: int = OPTION_STRIKES_EACH_SIDE, option_max: int = OPTION_MAX_SYMBOLS,
                 option_ranked: int = 0, option_pinned: list[str] | None = None,
                 snapshot_root: Path = DEALER_SNAPSHOTS, indices: list[str] | None = None,
                 calendar_roots: list[str] | None = None, minute_universe: Path | None = None,
                 minute_root: Path = MINUTE_ROOT, quotes_path: Path | None = QUOTES_PATH) -> None:
        self.equities, self.futures = equities, futures
        self.indices = list(indices or [])
        self.calendar_roots = list(calendar_roots or [])
        self.futures_contracts: list[str] = []  # explicit front/next contracts resolved at the latest login
        self.last_seen: dict[str, float] = {}  # futures and index symbol -> last update (receive time, s)
        self.option_underlyings = list(option_underlyings or [])
        self.option_strikes, self.option_max = option_strikes, option_max
        self.option_ranked, self.snapshot_root = option_ranked, snapshot_root
        self.option_pinned = list(option_pinned or [])
        self.option_plan: list[tuple[str, int, int]] = []  # (underlying, strikes each side, expirations)
        self.option_symbols: list[str] = []
        self.option_status: dict = {"subscribed": 0, "refused_at": None, "refreshed_at": None, "errors": []}
        self.root, self.status_path = root, status_path
        self.writer = DayWriter(root)
        self.counts: dict[str, int] = {s: 0 for s in SERVICES}
        self.last_msg: dict[str, float | None] = {s: None for s in SERVICES}
        self.last_any = time.monotonic()
        self.connected, self.reconnects = False, 0
        self.sub_errors: list[str] = []
        self.last_error: str | None = None
        self.started_at = datetime.now(ET).isoformat()
        self.counts_day = datetime.now(ET).date().isoformat()
        self.own_equity_keys = {*self.equities, *self.indices}
        self.minute_universe = minute_universe
        self.minute_root = minute_root
        self.minutes = None
        self.minute_symbols: list[str] = []
        self.minute_status: dict = {"subscribed": 0, "refused_at": None, "errors": []}
        if minute_universe is not None:
            from scripts.stream_recorder.minute_bars import MinuteBarBuilder

            self.minutes = MinuteBarBuilder(root=minute_root, quotes_path=quotes_path)
        self._minute_error_at = 0.0
        self._minute_subscribed_mono = 0.0

    def on_message(self, service: str, msg: dict) -> None:
        recv_ns = time.time_ns()
        if service == "LEVELONE_EQUITIES" and self.minutes is not None:
            content = msg.get("content") or []
            self._feed_minutes(content, msg.get("timestamp"))
            own = [it for it in content if isinstance(it, dict) and it.get("key") in self.own_equity_keys]
            if own:
                self.writer.write(service, record_line(service, {**msg, "content": own}, recv_ns), recv_ns)
            msg = {**msg, "content": own}
        else:
            self.writer.write(service, record_line(service, msg, recv_ns), recv_ns)
        day = et_day(recv_ns)
        if day != self.counts_day:
            self.counts, self.counts_day = {s: 0 for s in SERVICES}, day
        self.counts[service] += 1
        self.last_msg[service] = recv_ns / 1e9
        self.last_any = time.monotonic()
        if service == "LEVELONE_FUTURES" or (service == "LEVELONE_EQUITIES" and self.indices):
            for item in msg.get("content") or []:
                key = item.get("key") if isinstance(item, dict) else None
                if key and (service == "LEVELONE_FUTURES" or key.startswith("$")):
                    self.last_seen[key] = recv_ns / 1e9

    def _feed_minutes(self, content: list, msg_ms) -> None:
        if msg_ms:   # stream lag: how far behind Schwab's send time we process (WSL clock may be ~1 s off)
            lag = round(time.time() - int(msg_ms) / 1000, 3)
            day = datetime.now(ET).date().isoformat()
            st = self.minute_status
            if st.get("lag_day") != day:
                st.update(lag_day=day, max_lag_s_today=None, max_lag_at=None)
            st["lag_s"] = lag
            # the first seconds after subscribing replay what queued during the startup chain fetch: not load
            settled = time.monotonic() - self._minute_subscribed_mono >= 15.0
            if settled and (st["max_lag_s_today"] is None or lag > st["max_lag_s_today"]):
                st.update(max_lag_s_today=lag, max_lag_at=datetime.now(ET).isoformat())
        try:
            self.minutes.on_items(content, msg_ms)
        except Exception as exc:  # the bars are a by-product: never let them stop the recording
            self._minute_error(f"on_items: {type(exc).__name__}: {exc}")

    def _minute_error(self, text: str) -> None:
        now = time.monotonic()
        if now - self._minute_error_at >= 60:   # at most one log line a minute
            self._minute_error_at = now
            self.minute_status["errors"] = (self.minute_status["errors"] + [f"{datetime.now(ET).isoformat()} {text}"])[-10:]
            logger.error("minute bars: %s", text)

    def minute_tick(self) -> None:
        if self.minutes is None:
            return
        try:
            self.minutes.tick(time.time_ns() // 1_000_000)
        except Exception as exc:
            self._minute_error(f"tick: {type(exc).__name__}: {exc}")

    def choose_minute_symbols(self) -> list[str]:
        return minute_symbols(self.minute_universe, self.own_equity_keys)

    async def subscribe_minute_universe(self, stream) -> None:
        """ADD the universe to LEVELONE_EQUITIES in chunks; on a refusal keep what was accepted and say where."""
        from schwab.streaming import UnexpectedResponse, UnexpectedResponseCode

        try:
            symbols = self.choose_minute_symbols()
        except Exception as exc:
            self._minute_error(f"universe: {type(exc).__name__}: {exc}")
            return
        kept: list[str] = []
        refused = None
        for i in range(0, len(symbols), EQUITY_CHUNK):
            chunk = symbols[i:i + EQUITY_CHUNK]
            try:
                await stream.level_one_equity_add(chunk)
            except UnexpectedResponseCode as exc:   # symbol limit (code 19) or another refusal
                refused = len(self.own_equity_keys) + len(kept) + len(chunk)
                self._minute_error(f"subscription refused at {refused} symbols: {exc}")
                break
            except UnexpectedResponse as exc:       # a reply out of order: the ADD itself went through
                logger.warning("minute bars: out-of-order reply while adding %s..: %s", chunk[0], exc)
            kept += chunk
        self.minute_symbols = kept
        self.minute_status.update(subscribed=len(kept), refused_at=refused, chosen=len(symbols),
                                  subscribed_at=datetime.now(ET).isoformat())
        self.minutes.on_subscribed(time.time_ns() // 1_000_000)
        self._minute_subscribed_mono = time.monotonic()
        logger.info("minute bars: streaming %d universe names (%d chosen)", len(kept), len(symbols))

    def write_status(self) -> None:
        status = {"pid": os.getpid(), "connected": self.connected, "started_at": self.started_at,
                  "written_at": datetime.now(ET).isoformat(), "day": self.counts_day, "messages_today": self.counts,
                  "last_message_at": {s: (datetime.fromtimestamp(v, ET).isoformat() if v else None)
                                      for s, v in self.last_msg.items()},
                  "reconnects": self.reconnects, "subscription_errors": self.sub_errors[-10:],
                  "last_error": self.last_error, "equities": self.equities, "futures": self.futures,
                  "futures_contracts": self.futures_contracts, "indices": self.indices,
                  "symbols_last_seen": {k: datetime.fromtimestamp(v, ET).isoformat()
                                        for k, v in sorted(self.last_seen.items())},
                  "symbols_never_seen": [s for s in [*self.futures, *self.futures_contracts, *self.indices]
                                         if s not in self.last_seen],
                  "options": {"underlyings": self.option_underlyings,
                              "pinned_names": self.pinned_option_names(),
                              "ranked_names": [u for u, *_ in self.option_plan][len(self.option_underlyings)
                                                                              + len(self.pinned_option_names()):],
                              **self.option_status,
                              "errors": self.option_status["errors"][-10:]},
                  "out_dir": str(self.root)}
        if self.minutes is not None:
            status["minute_bars"] = {**self.minute_status, "errors": self.minute_status["errors"][-10:],
                                     **self.minutes.status(), "out_dir": str(self.minute_root)}
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_name(self.status_path.name + ".tmp")
        tmp.write_text(json.dumps(status, indent=1))
        tmp.replace(self.status_path)

    def check_disk(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.root).free
        if free < MIN_FREE_BYTES:
            self.last_error = f"free disk {free / 1024 ** 3:.1f} GB < {MIN_FREE_BYTES / 1024 ** 3:.0f} GB; stopped"
            logger.critical(self.last_error)
            self.writer.close()
            self.write_status()
            raise SystemExit(2)

    def _option_error(self, text: str) -> None:
        self.option_status["errors"].append(f"{datetime.now(ET).isoformat()} {text}")
        logger.error("options: %s", text)

    def pinned_option_names(self) -> list[str]:
        """Pinned names not already in the fixed list, in order."""
        fixed = set(self.option_underlyings)
        return [u for u in dict.fromkeys(self.option_pinned) if u not in fixed]

    def plan_options(self) -> None:
        """Fixed underlyings first (deep), then the pinned names, then the liquidity-ranked names (both shallow);
        the pinned names count against option_ranked. Called at each login."""
        plan = [(u, self.option_strikes, OPTION_EXPIRATIONS) for u in self.option_underlyings]
        pinned = self.pinned_option_names()
        plan += [(u, OPTION_WIDE_STRIKES, OPTION_WIDE_EXPIRATIONS) for u in pinned]
        count = max(0, self.option_ranked - len(pinned))
        if count:
            try:
                ranked = rank_option_names(self.snapshot_root, count=count,
                                           exclude={*self.option_underlyings, *pinned})
                plan += [(u, OPTION_WIDE_STRIKES, OPTION_WIDE_EXPIRATIONS) for u in ranked]
            except Exception as exc:  # keep streaming the fixed list
                self._option_error(f"ranking names: {type(exc).__name__}: {exc}")
        self.option_plan = plan

    def _choose_option_symbols(self, client) -> tuple[list[str], set[str]] | None:
        """(contracts to stream, wider band a streamed contract may stay in); None if every chain failed."""
        today = datetime.now(ET).date()
        chosen: list[str] = []
        band: set[str] = set()
        ok = 0
        for underlying, strikes, expirations in self.option_plan:
            wide = strikes + OPTION_KEEP_EXTRA_STRIKES
            try:
                response = client.get_option_chain(underlying, from_date=today, to_date=today + timedelta(days=35),
                                                   strike_count=2 * wide + 4)
                response.raise_for_status()
                chain = response.json()
                chosen += select_option_contracts(chain, strikes_each_side=strikes, expirations=expirations, today=today)
                band.update(select_option_contracts(chain, strikes_each_side=wide, expirations=expirations, today=today))
                ok += 1
            except Exception as exc:  # one bad chain must not drop the others
                self._option_error(f"chain {underlying}: {type(exc).__name__}: {exc}")
        if not ok:
            return None
        if len(chosen) > self.option_max:
            self._option_error(f"{len(chosen)} contracts chosen; keeping the first {self.option_max}")
        return list(dict.fromkeys(chosen))[: self.option_max], band

    async def refresh_options(self, stream, client, *, first: bool) -> None:
        """Choose the contracts (REST chains, in a thread) and subscribe them."""
        await self.apply_option_choice(stream, await asyncio.to_thread(self._choose_option_symbols, client), first=first)

    async def apply_option_choice(self, stream, picked, *, first: bool) -> None:
        """Subscribe the chosen contracts in chunks; on a refusal keep what was accepted and say where it stopped."""
        from schwab.streaming import StreamClient

        if picked is None:
            return
        chosen, band = picked
        fields = [getattr(StreamClient.LevelOneOptionFields, name) for name in OPTION_FIELDS]
        current = [] if first else self.option_symbols
        core = set(chosen)
        held = [s for s in current if s in band and s not in core][: max(0, self.option_max - len(chosen))]
        chosen = chosen + held
        drop = sorted(set(current) - set(chosen))
        add = [s for s in chosen if s not in set(current)]
        try:
            if drop:
                await stream.level_one_option_unsubs(drop)
        except Exception as exc:
            self._option_error(f"unsubscribe {len(drop)}: {type(exc).__name__}: {exc}")
        kept = [s for s in current if s not in set(drop)]
        for i in range(0, len(add), OPTION_CHUNK):
            chunk = add[i:i + OPTION_CHUNK]
            try:
                if not kept and i == 0:
                    await stream.level_one_option_subs(chunk, fields=fields)
                else:
                    await stream.level_one_option_add(chunk, fields=fields)
            except Exception as exc:
                self.option_status["refused_at"] = len(kept) + len(chunk)
                self._option_error(f"subscription refused at {len(kept) + len(chunk)} contracts: "
                                   f"{type(exc).__name__}: {exc}")
                break
            kept += chunk
        self.option_symbols = kept
        self.option_status.update(subscribed=len(kept), refreshed_at=datetime.now(ET).isoformat())
        logger.info("options: streaming %d contracts (%d added, %d dropped, %d held by hysteresis)",
                    len(kept), len(add), len(drop), len(held))

    async def run_once(self) -> None:
        from core.API.Schwab_API.schwab_client import SchwabClient
        from core.calendar import is_trading_day
        from schwab.streaming import StreamClient

        sc = SchwabClient()
        stream = StreamClient(sc.client, account_id=sc.get_stream_account_id())
        await stream.login(websocket_connect_args={"max_size": WS_MAX_BYTES})
        last_login = datetime.now(ET)
        handlers = {"NASDAQ_BOOK": stream.add_nasdaq_book_handler, "NYSE_BOOK": stream.add_nyse_book_handler,
                    "LEVELONE_EQUITIES": stream.add_level_one_equity_handler,
                    "LEVELONE_FUTURES": stream.add_level_one_futures_handler,
                    "LEVELONE_OPTIONS": stream.add_level_one_option_handler}
        for service, add in handlers.items():
            add(lambda msg, service=service: self.on_message(service, msg))
        if self.calendar_roots:
            try:
                self.futures_contracts = await asyncio.to_thread(calendar_contracts, sc.client, self.calendar_roots)
            except Exception as exc:  # keep the roots; the explicit contracts are a refinement
                self.sub_errors.append(f"{datetime.now(ET).isoformat()} futures contracts: {type(exc).__name__}: {exc}")
                logger.error("resolving futures contracts failed: %s", self.sub_errors[-1])
        futures = list(dict.fromkeys([*self.futures, *self.futures_contracts]))
        subs = [("NASDAQ_BOOK", stream.nasdaq_book_subs, self.equities),
                ("NYSE_BOOK", stream.nyse_book_subs, self.equities),
                ("LEVELONE_EQUITIES", stream.level_one_equity_subs, [*self.equities, *self.indices]),
                ("LEVELONE_FUTURES", stream.level_one_futures_subs, futures)]
        for service, sub, symbols in subs:
            if not symbols:
                continue
            try:
                await sub(symbols)
            except Exception as exc:  # keep the other services recording
                self.sub_errors.append(f"{datetime.now(ET).isoformat()} {service}: {type(exc).__name__}: {exc}")
                logger.error("subscription failed: %s", self.sub_errors[-1])
        if self.option_underlyings or self.option_pinned or self.option_ranked:   # chains take ~30 s: before the big universe streams
            self.plan_options()
            await self.refresh_options(stream, sc.client, first=True)
        if self.minutes is not None:
            await self.subscribe_minute_universe(stream)
        self.connected = True
        self.last_any = time.monotonic()
        logger.info("streaming %d equities, %d indices, %d futures (%s)", len(self.equities), len(self.indices),
                    len(futures), ",".join(self.futures_contracts) or "no explicit contracts")
        t_flush = t_status = t_disk = t_options = time.monotonic()
        # The 15-minute option refresh fetches ~80 chains over REST (~30 s). Awaiting it inline stopped message
        # handling that long (41.5 s lag at the 2026-12-14 start), and with ~2,900 level-one names the socket's
        # queue fills; so the chains are fetched in a background thread and applied when ready.
        option_task: asyncio.Task | None = None
        try:
            while not STOP.is_set():
                try:
                    await asyncio.wait_for(stream.handle_message(), timeout=FLUSH_SECONDS)
                except asyncio.TimeoutError:
                    pass
                except Exception as exc:
                    if not is_late_command_response(exc):
                        raise
                    if is_late_option_response(exc):
                        self._option_error(f"late response: {exc}")
                    else:
                        logger.warning("late equities reply: %s", exc)
                self.minute_tick()
                mono = time.monotonic()
                if mono - t_flush >= FLUSH_SECONDS:
                    self.writer.flush()
                    t_flush = mono
                if mono - t_status >= STATUS_SECONDS:
                    self.write_status()
                    t_status = mono
                if mono - t_disk >= DISK_SECONDS:
                    self.check_disk()
                    t_disk = mono
                now = datetime.now(ET)
                in_session = in_option_refresh_window(now, is_trading_day(now.date()))
                if (self.option_plan and in_session and option_task is None
                        and mono - t_options >= OPTION_REFRESH_SECONDS):
                    t_options = mono
                    option_task = asyncio.create_task(asyncio.to_thread(self._choose_option_symbols, sc.client))
                if option_task is not None and option_task.done():
                    task, option_task = option_task, None
                    try:
                        await self.apply_option_choice(stream, task.result(), first=False)
                    except Exception as exc:  # never let option bookkeeping stop the other services
                        self._option_error(f"refresh: {type(exc).__name__}: {exc}")
                reason = needs_relogin(now, last_login, self.last_any, mono, is_trading_day(now.date()))
                if reason:
                    logger.info("re-login: %s", reason)
                    return
        finally:
            self.connected = False
            if self.minutes is not None:
                self.minutes.on_disconnected(time.time_ns() // 1_000_000)
            self.writer.flush()
            try:
                await asyncio.wait_for(stream.logout(), timeout=10)
            except Exception:
                pass

    def run_forever(self) -> None:
        self.check_disk()
        compress_finished_days(self.root, datetime.now(ET).date().isoformat())
        if self.minutes is not None:
            from scripts.stream_recorder.minute_bars import compact_finished_days

            try:
                compact_finished_days(self.minute_root, datetime.now(ET).date().isoformat())
            except Exception as exc:
                self._minute_error(f"compaction: {type(exc).__name__}: {exc}")
        backoff = 5
        while not STOP.is_set():
            try:
                asyncio.run(self.run_once())
                backoff = 5
            except SystemExit:
                raise
            except Exception as exc:
                self.last_error = f"{datetime.now(ET).isoformat()} {type(exc).__name__}: {exc}"
                logger.exception("stream error; reconnecting in %ss", backoff)
                # Reload schwab_token.json on the next attempt, so a re-auth done elsewhere (weekly) is picked up
                # instead of retrying forever with this process's dead refresh token.
                from core.API.Schwab_API.schwab_client import reset_cached_client

                reset_cached_client()
                self.write_status()
                STOP.wait(backoff)
                backoff = min(backoff * 2, 300)
            self.reconnects += 1
        self.writer.close()
        if self.minutes is not None:
            try:
                self.minutes.close(time.time_ns() // 1_000_000)
            except Exception as exc:
                self._minute_error(f"close: {type(exc).__name__}: {exc}")
        self.write_status()
        logger.info("stopped")


def _symbols(text: str) -> list[str]:
    return [s.strip().upper() for s in text.split(",") if s.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", default=",".join(DEFAULT_EQUITIES))
    ap.add_argument("--futures", default=",".join(DEFAULT_FUTURES), help="futures roots (Schwab's active contract)")
    ap.add_argument("--calendar-roots", default=",".join(CALENDAR_ROOTS),
                    help="also stream the explicit front and next quarterly contracts of these roots ('' = none)")
    ap.add_argument("--indices", default=",".join(DEFAULT_INDICES),
                    help="index symbols ($TICK, $VIX ...) on LEVELONE_EQUITIES ('' = none)")
    ap.add_argument("--option-underlyings", default=",".join(DEFAULT_EQUITIES),
                    help="stream near-the-money options for these underlyings ('' to turn options off)")
    ap.add_argument("--option-strikes", type=int, default=OPTION_STRIKES_EACH_SIDE, help="strikes each side of price")
    ap.add_argument("--option-ranked", type=int, default=OPTION_RANKED_NAMES,
                    help="also stream this many of the most active other names (0 = fixed list only)")
    ap.add_argument("--option-pinned", default=",".join(EXTENDED_HOURS_OPTION_NAMES),
                    help="always stream these names' options, in the ranked slots ('' = none)")
    ap.add_argument("--option-max", type=int, default=OPTION_MAX_SYMBOLS, help="cap on streamed option contracts")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--minute-universe", default=str(MINUTE_UNIVERSE),
                    help="universe CSV for the SIP-equivalent minute bars ('' = off)")
    ap.add_argument("--minute-out", type=Path, default=MINUTE_ROOT)
    ap.add_argument("--pid-file", type=Path, help="write this process's PID here (launcher bookkeeping)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    if args.pid_file:
        args.pid_file.write_text(f"{os.getpid()}\n")
    try:
        Recorder(_symbols(args.symbols), _symbols(args.futures), root=args.out,
                 option_underlyings=_symbols(args.option_underlyings), option_strikes=args.option_strikes,
                 option_max=args.option_max, option_ranked=args.option_ranked,
                 option_pinned=_symbols(args.option_pinned), indices=_symbols(args.indices),
                 calendar_roots=_symbols(args.calendar_roots),
                 minute_universe=Path(args.minute_universe) if args.minute_universe else None,
                 minute_root=args.minute_out).run_forever()
    finally:
        if args.pid_file and args.pid_file.exists() and args.pid_file.read_text().strip() == str(os.getpid()):
            args.pid_file.unlink()


if __name__ == "__main__":
    main()
