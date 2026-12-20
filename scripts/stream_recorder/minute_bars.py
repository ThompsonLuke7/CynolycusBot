"""SIP-equivalent 1-minute bars built live from Schwab's level-one stream (user 2026-12-14: "please implement the
new data collection from the full feed ... look into saving storage").

Why this source: Schwab's LEVELONE_EQUITIES carries every symbol's running day volume (TOTAL_VOLUME). Cut into
minutes on Schwab's message time, it matched Alpaca SIP minute volume at 98.9-101.5% a day with minute correlation
0.993-1.000, and minute closes within ~1 bp (research/live_feed_sip_vs_schwab_2026-12-14). It is real time and free;
SIP over REST is 15 minutes late on our plan, and IEX holds 1-6% of the volume.

Bar rules (match Alpaca's SIP 1-minute bars, the training history):
  * minute = Schwab's message time floored to the minute, in ET. A minute is written as soon as a message stamped
    in a later minute arrives (the stream's own clock; with ~3,000 names that is milliseconds after the minute
    ends). Only if nothing arrives is it written by the wall clock, 45 s after it ends: a 29 s stream stall on
    2026-12-11 delivered a 1.8M-share SPY block late, and a wall-clock cut at +2 s put it in the next minute. A
    message for a minute already written goes into the open minute (counted when received);
  * a bar exists only for a minute with at least one trade (Alpaca has no bar for a minute without trades);
  * a trade = TOTAL_VOLUME went up (so every bar has volume, as Alpaca's do); open/high/low/close come from the
    trade prices (LAST_PRICE, or the last known price when a trade repeats it). The stream is conflated (several trades
    can arrive as one update), so a true high/low can be missed by a few bp; volume cannot, it is a running total;
  * volume = running total at the minute's last update minus the running total before the minute (never below 0).
    Schwab sometimes lowers the total by a few thousand shares within the day (a correction, 2-5 a day on SPY/QQQ):
    that only lowers the minute's volume, as in the validated method. Only a drop to under half, or a new ET day,
    is the daily reset (~03:29 ET): the new total is the volume since the reset;
  * after any (re)subscription the first running total only sets the mark: volume traded while we were not
    connected is never dumped into one minute. Every minute not fully covered by a live subscription is listed
    as a gap (and its bars flagged complete=False), so the nightly check can refill them from SIP.

Storage (kept small on purpose): no raw messages for these names. During the day each finished minute is appended
as one Arrow record batch to {root}/{day}/bars_1m.NNN.arrows (one part per recorder session, readable while open; a
crash can tear only the last batch of its own part); at the day's end the parts are compacted to bars_1m.parquet
(zstd, sorted by symbol and minute) and removed. ~1M rows a day ~ 15-25 MB.
The latest quote of every symbol is written every few seconds to a small snapshot file for live readers (stops).
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

ET = ZoneInfo("America/New_York")
MINUTE_MS = 60_000
MAX_WAIT_MS = 45_000               # with no newer message, a minute is written this long after it ends
BARS_FILE, LIVE_GLOB, GAPS_FILE = "bars_1m.parquet", "bars_1m.*.arrows", "gaps.json"
SIP_FILL_FILE = "sip_fill.parquet"  # SIP bars for the minutes the stream missed (scripts/stream_recorder/sip_check.py)
SCHEMA = pa.schema([
    ("symbol", pa.string()), ("minute", pa.timestamp("ms", tz="UTC")),
    ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
    ("volume", pa.int64()), ("trades", pa.int32()),
    ("bid", pa.float64()), ("ask", pa.float64()), ("complete", pa.bool_()),
])
VERSION = "schwab-minute-bars@1"
# A universe name whose last daily bar (px_as_of) is this many days older than the file's newest has stopped trading
# (acquired, delisted). On 2026-12-16/17, 90 of the 91 subscribed names more than 7 days stale sent no bar at all.
MAX_STALE_DAYS = 5
logger = logging.getLogger("schwab_minute_bars")


def et_day_of_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, ET).date().isoformat()


@dataclass
class _Sym:
    total: float | None = None          # last running day volume seen
    total_day: str | None = None        # ET day of that update
    mark: float | None = None           # running volume before the open minute
    trade_ms: float | None = None       # last TRADE_TIME_MILLIS seen
    price: float | None = None          # last trade price seen
    bid: float | None = None
    ask: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    quote_ms: float | None = None
    # open minute
    o: float | None = None
    h: float | None = None
    lo: float | None = None
    c: float | None = None
    trades: int = 0


@dataclass
class MinuteBarBuilder:
    """Feed it LEVELONE_EQUITIES content items with the message's Schwab timestamp; call tick() often."""

    root: Path
    quotes_path: Path | None = None
    quotes_every_s: float = 5.0
    background_compaction: bool = True
    syms: dict[str, _Sym] = field(default_factory=dict)
    open_minute: int | None = None      # ms of the minute being filled
    covered_from: int | None = None     # ms since which the subscription has been live (None = not live)
    first_covered: int | None = None    # this process's first subscription: gaps on disk from earlier runs end here
    gaps: list[list[int]] = field(default_factory=list)   # [start_ms, end_ms) of minutes not fully covered
    day: str | None = None
    rows_today: int = 0
    last_written_minute: int | None = None
    _writer: object = None
    _sink: object = None
    _last_quotes_s: float = 0.0
    _prior_gaps: dict = field(default_factory=dict)   # day -> earlier runs' gaps [start_ms, end_ms] from gaps.json

    # ---------------------------------------------------------------- connection state
    def on_subscribed(self, now_ms: int) -> None:
        """The universe subscription is live from now. Running totals re-mark on their next update."""
        self.covered_from = now_ms
        if self.first_covered is None:
            self.first_covered = now_ms
        self._close_gap(now_ms)
        for s in self.syms.values():
            s.mark = None
            s.total = None

    def on_disconnected(self, now_ms: int) -> None:
        self.covered_from = None
        if not (self.gaps and self.gaps[-1][1] is None):
            self.gaps.append([(now_ms // MINUTE_MS) * MINUTE_MS, None])
            self.write_gaps(et_day_of_ms(now_ms))

    def _close_gap(self, now_ms: int) -> None:
        if self.gaps and self.gaps[-1][1] is None:
            self.gaps[-1][1] = (now_ms // MINUTE_MS + 1) * MINUTE_MS   # the reconnect minute is partial too
            self.write_gaps(et_day_of_ms(self.gaps[-1][0]))

    # ---------------------------------------------------------------- messages
    def on_items(self, items: list[dict], msg_ms: int) -> None:
        if msg_ms is None:
            return
        day = et_day_of_ms(int(msg_ms))
        minute = (int(msg_ms) // MINUTE_MS) * MINUTE_MS
        if self.open_minute is None:
            self.open_minute = minute
        elif minute > self.open_minute:
            self._finalize_until(minute)
        for it in items:
            key = it.get("key")
            if not key or key.startswith("$"):
                continue
            s = self.syms.get(key)
            if s is None:
                s = self.syms[key] = _Sym()
            self._apply(s, it, day)

    def _apply(self, s: _Sym, it: dict, day: str) -> None:
        if "BID_PRICE" in it:
            s.bid = it["BID_PRICE"]
        if "ASK_PRICE" in it:
            s.ask = it["ASK_PRICE"]
        if "BID_SIZE" in it:
            s.bid_size = it["BID_SIZE"]
        if "ASK_SIZE" in it:
            s.ask_size = it["ASK_SIZE"]
        if "QUOTE_TIME_MILLIS" in it:
            s.quote_ms = it["QUOTE_TIME_MILLIS"]
        traded = False
        tv = it.get("TOTAL_VOLUME")
        if tv is not None and tv >= 0:
            if s.total is None:                      # first total after (re)subscribing: mark only
                s.mark = tv
            elif tv < s.total and (tv < 0.5 * s.total or day != s.total_day):   # daily reset
                s.mark = 0.0
                traded = tv > 0
            elif tv > s.total:
                traded = True
            s.total, s.total_day = tv, day
        tt = it.get("TRADE_TIME_MILLIS")
        if tt is not None and tt > 0:
            s.trade_ms = tt if s.trade_ms is None else max(s.trade_ms, tt)
        px = it.get("LAST_PRICE")
        if px is not None and px > 0:
            s.price = px
        if traded and s.price is not None:
            p = s.price
            if s.o is None:
                s.o = s.h = s.lo = p
            else:
                s.h, s.lo = max(s.h, p), min(s.lo, p)
            s.c = p
            s.trades += 1

    # ---------------------------------------------------------------- time
    def tick(self, now_ms: int) -> int:
        """Write the open minute if it ended MAX_WAIT_MS ago with no newer message; refresh the quote snapshot."""
        if self.covered_from is not None:
            self._close_gap(now_ms)
        n = 0
        if self.open_minute is not None and now_ms >= self.open_minute + MINUTE_MS + MAX_WAIT_MS:
            n = self._finalize_until((now_ms - MAX_WAIT_MS) // MINUTE_MS * MINUTE_MS)
        if self.quotes_path is not None and now_ms / 1000 - self._last_quotes_s >= self.quotes_every_s:
            self._last_quotes_s = now_ms / 1000
            self.write_quotes(now_ms)
        return n

    def _complete(self, minute: int) -> bool:
        if self.covered_from is None or self.covered_from > minute:
            return False
        return not any(a < minute + MINUTE_MS and (b is None or b > minute) for a, b in self.gaps)

    def _finalize_until(self, next_minute: int) -> int:
        """Write the open minute (if it ends before next_minute) and open next_minute."""
        if self.open_minute is None or next_minute <= self.open_minute:
            return 0
        minute = self.open_minute
        complete = self._complete(minute)
        rows = {k: [] for k in SCHEMA.names}
        for key, s in self.syms.items():
            if s.trades and s.o is not None:
                vol = 0 if s.mark is None or s.total is None else max(int(round(s.total - s.mark)), 0)
                for col, val in (("symbol", key), ("minute", minute), ("open", s.o), ("high", s.h), ("low", s.lo),
                                 ("close", s.c), ("volume", vol), ("trades", s.trades), ("bid", s.bid),
                                 ("ask", s.ask), ("complete", complete)):
                    rows[col].append(val)
            s.o = s.h = s.lo = s.c = None
            s.trades = 0
            if s.total is not None:
                s.mark = s.total
        self.open_minute = next_minute
        if rows["symbol"]:
            self._append(minute, pa.RecordBatch.from_pydict(rows, schema=SCHEMA))
        self.last_written_minute = minute
        return len(rows["symbol"])

    # ---------------------------------------------------------------- storage
    def _append(self, minute: int, batch: pa.RecordBatch) -> None:
        day = et_day_of_ms(minute)
        if day != self.day:
            self._roll(day)
        if self._writer is None:
            d = self.root / day
            d.mkdir(parents=True, exist_ok=True)
            n = len(list(d.glob(LIVE_GLOB)))
            self._sink = pa.OSFile(str(d / f"bars_1m.{n:03d}.arrows"), "wb")
            self._writer = ipc.new_stream(self._sink, SCHEMA)
        self._writer.write_batch(batch)
        self._sink.flush()
        self.rows_today += batch.num_rows

    def _roll(self, day: str) -> None:
        old = self.day
        self._close_writer()
        if old is not None:
            self.write_gaps(old)
            self.gaps = [g for g in self.gaps if g[1] is None]
            if self.background_compaction:
                threading.Thread(target=compact_day, args=(self.root / old,), daemon=True).start()
            else:
                compact_day(self.root / old)
        self.day, self.rows_today = day, 0

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._sink.close()
        self._writer = self._sink = None

    def write_gaps(self, day: str | None = None) -> None:
        day = day or self.day
        if day is None:
            return
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        lo = pd.Timestamp(day, tz=ET).value // 1_000_000
        hi = lo + 24 * 3600 * 1000
        mine = [[max(a, lo), min(b if b is not None else hi, hi)] for a, b in self.gaps
                if a < hi and (b is None or b > lo)]
        mine = sorted(self._earlier_gaps(d, day) + mine)
        text = {"version": VERSION, "day": day,
                "gaps_utc": [[pd.Timestamp(a, unit="ms", tz="UTC").isoformat(),
                              pd.Timestamp(b, unit="ms", tz="UTC").isoformat()] for a, b in mine],
                "written_utc": datetime.now(timezone.utc).isoformat()}
        tmp = d / (GAPS_FILE + ".tmp")
        tmp.write_text(json.dumps(text, indent=1))
        tmp.replace(d / GAPS_FILE)

    def _earlier_gaps(self, d: Path, day: str) -> list[list[int]]:
        """Gaps a previous recorder run listed for this day (read once, before this run first writes the file). A
        run that stopped left its gap open to the day's end: it really ended when this run subscribed."""
        if day not in self._prior_gaps:        # first touch of this day's file in this run: only earlier runs wrote it
            prior = []
            if (d / GAPS_FILE).exists():
                try:
                    raw = json.loads((d / GAPS_FILE).read_text()).get("gaps_utc") or []
                    prior = [[pd.Timestamp(a).value // 1_000_000, pd.Timestamp(b).value // 1_000_000] for a, b in raw]
                except (ValueError, TypeError, KeyError) as exc:
                    logger.warning("unreadable %s (%s): earlier gaps not carried over", d / GAPS_FILE, exc)
            self._prior_gaps[day] = prior
        prior = self._prior_gaps[day]
        if self.first_covered is None:          # not subscribed yet: still uncovered to the day's end
            return [list(g) for g in prior]
        cut = (self.first_covered // MINUTE_MS + 1) * MINUTE_MS
        return [[a, min(b, cut)] for a, b in prior if a < self.first_covered]

    def close(self, now_ms: int) -> None:
        """Write the open minute (flagged incomplete if the stream dropped) and close the day file."""
        if self.open_minute is not None:
            self._finalize_until(self.open_minute + MINUTE_MS)
        self.write_gaps()
        self._close_writer()

    def write_quotes(self, now_ms: int) -> None:
        keys = [k for k, s in self.syms.items() if s.bid is not None or s.price is not None]
        if not keys:
            return
        f = pd.DataFrame({
            "symbol": keys,
            "bid": [self.syms[k].bid for k in keys], "ask": [self.syms[k].ask for k in keys],
            "bid_size": [self.syms[k].bid_size for k in keys], "ask_size": [self.syms[k].ask_size for k in keys],
            "last": [self.syms[k].price for k in keys],
            "quote_time": pd.to_datetime([self.syms[k].quote_ms for k in keys], unit="ms", utc=True),
            "trade_time": pd.to_datetime([self.syms[k].trade_ms for k in keys], unit="ms", utc=True),
        })
        f["written"] = pd.Timestamp(now_ms, unit="ms", tz="UTC")
        f["live"] = self.covered_from is not None
        self.quotes_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.quotes_path.with_name(self.quotes_path.name + ".tmp")
        f.to_feather(tmp)
        tmp.replace(self.quotes_path)

    def status(self) -> dict:
        return {"version": VERSION, "symbols_seen": len(self.syms), "live": self.covered_from is not None,
                "day": self.day, "rows_today": self.rows_today,
                "last_written_minute": (pd.Timestamp(self.last_written_minute, unit="ms", tz="UTC").tz_convert(ET)
                                        .isoformat() if self.last_written_minute else None),
                "open_gaps": sum(1 for g in self.gaps if g[1] is None), "gaps_today": len(self.gaps)}


def _read_part(path: Path) -> list:
    """Every complete record batch of one part (a torn last batch, from a crash, is skipped)."""
    batches = []
    try:
        with pa.OSFile(str(path), "rb") as src:
            reader = ipc.open_stream(src)
            while True:
                try:
                    batches.append(reader.read_next_batch())
                except StopIteration:
                    break
    except (pa.ArrowInvalid, OSError, EOFError):
        pass
    return batches


def read_live_bars(day_dir: Path) -> pd.DataFrame:
    """All complete record batches of a day's live parts, in part order."""
    batches = []
    for part in sorted(Path(day_dir).glob(LIVE_GLOB)):
        batches += _read_part(part)
    return _frame(batches)


def _frame(batches) -> pd.DataFrame:
    if not batches:
        return SCHEMA.empty_table().to_pandas()
    return pa.Table.from_batches(batches, schema=SCHEMA).to_pandas()


def read_bars(day_dir: Path, fill: bool = False) -> pd.DataFrame:
    """A day's bars, compacted or live. fill=True: every minute the nightly SIP check refilled (sip_fill.parquet)
    replaces the stream's rows for that minute, all symbols (bid/ask/trades unknown, `source` says which feed)."""
    day_dir = Path(day_dir)
    if (day_dir / BARS_FILE).exists():
        bars = pd.read_parquet(day_dir / BARS_FILE)
    elif any(day_dir.glob(LIVE_GLOB)):
        bars = read_live_bars(day_dir)
    else:
        bars = SCHEMA.empty_table().to_pandas()
    if not fill:
        return bars
    bars["source"] = "stream"
    if not (day_dir / SIP_FILL_FILE).exists():
        return bars
    sip = pd.read_parquet(day_dir / SIP_FILL_FILE)
    sip = sip.assign(trades=pd.NA, bid=np.nan, ask=np.nan, complete=True, source="sip")
    sip["volume"] = sip["volume"].round().astype("int64")
    keep = bars[~bars["minute"].isin(sip["minute"].unique())]
    out = pd.concat([keep, sip[keep.columns]], ignore_index=True)
    out["trades"] = out["trades"].astype("Int32")
    return out.sort_values(["symbol", "minute"], kind="stable").reset_index(drop=True)


def compact_day(day_dir: Path) -> Path | None:
    """bars_1m.NNN.arrows parts -> bars_1m.parquet (zstd, sorted), then remove the parts. Never overwrites a parquet."""
    day_dir = Path(day_dir)
    parts, out = sorted(day_dir.glob(LIVE_GLOB)), day_dir / BARS_FILE
    if not parts:
        return None
    if out.exists():
        logger.error("refusing to overwrite %s; leaving %d live parts", out, len(parts))
        return None
    f = read_live_bars(day_dir)
    f = f.sort_values(["symbol", "minute"], kind="stable").drop_duplicates(["symbol", "minute"], keep="last")
    table = pa.Table.from_pandas(f, schema=SCHEMA, preserve_index=False)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=9, use_dictionary=["symbol"],
                   row_group_size=250_000)
    tmp.replace(out)
    for part in parts:
        part.unlink()
    return out


def compact_finished_days(root: Path, today: str) -> list[Path]:
    done = []
    for d in sorted(p for p in Path(root).glob("????-??-??") if p.is_dir() and p.name < today):
        out = compact_day(d)
        if out:
            done.append(out)
    return done


def stale_names(u: pd.DataFrame, max_stale_days: int = MAX_STALE_DAYS) -> set[str]:
    """Tickers whose newest px_as_of is more than `max_stale_days` behind the file's newest: no longer trading.
    A name with no px_as_of is kept (no evidence it stopped); a file without the column marks nothing stale."""
    if "px_as_of" not in u.columns:
        return set()
    asof = pd.to_datetime(u["px_as_of"]).groupby(u["ticker"].astype(str).str.strip().str.upper()).max()
    return set(asof.index[asof < asof.max() - pd.Timedelta(days=max_stale_days)])


def select_universe(universe_csv: Path, *, cap: int, required: list[str], exclude: set[str]) -> list[str]:
    """`required` first, then eligible names by 20-day dollar volume, plain tickers only, at most `cap` in total.
    Names that stopped trading (stale_names) are left out, required or not, so they hold no slot under the cap."""
    u = pd.read_csv(universe_csv)
    skip = set(exclude) | stale_names(u)
    if "is_eligible" in u.columns:
        u = u[u["is_eligible"].astype(bool)]
    u = u.sort_values("avg_dollar_volume_20d", ascending=False, na_position="last")
    names = [str(t).strip().upper() for t in u["ticker"]]
    ok = [t for t in names if t and t.replace(".", "").replace("-", "").isalnum() and not t.startswith("$")]
    out = list(dict.fromkeys([r for r in required if r not in skip] + [t for t in ok if t not in skip]))
    return out[:max(cap, 0)]


def minute_index(day: str, start: str = "09:30", end: str = "16:00") -> np.ndarray:
    """UTC ms of every minute start in [start, end) ET on `day` (for coverage reports)."""
    lo = pd.Timestamp(f"{day} {start}", tz=ET)
    hi = pd.Timestamp(f"{day} {end}", tz=ET)
    return (pd.date_range(lo, hi, freq="1min", inclusive="left").tz_convert("UTC").asi8 // 1_000_000)
