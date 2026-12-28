"""Real-time option flow for Amethyst, read from the Schwab recorder's LEVELONE_OPTIONS file (read-only).

The recorder (scripts/stream_recorder/schwab_book_recorder.py) appends every streamer message to
Data/stream_recordings/schwab/{ET date}/LEVELONE_OPTIONS.jsonl and flushes about every 5 seconds.
This module tails that file and turns it into flow events:

* An event is a rise in a contract's cumulative day volume between two updates. Schwab conflates
  updates, so one event can cover several trades ("burst"); it is a single trade only when the
  rise equals the update's last trade size.
* Premium is estimated as contracts x last trade price x 100 (the last price of a burst).
* Side compares the trade price with the quote in force before the update: at or above the ask
  reads as buyer-initiated, at or below the bid as seller-initiated, otherwise "mid". This is an
  estimate: a conflated update can carry a quote that changed before the trade.
* The first update for a contract, and any update carrying OPEN_INTEREST, resets the volume
  baseline instead of making an event, so a reconnect or a newly subscribed contract cannot fake a
  huge trade. Only subscription snapshots carry OPEN_INTEREST: on 2026-12-07 every contract's first
  update did, and none of 15.7M later updates arriving within 120 s of the previous one did. A quiet
  contract's next trade is therefore a real event, however long the silence (an earlier 120 s
  silence rule dropped 1,231 such updates, ~$2.0M premium, that day).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np

from core.calendar.us_market_calendar import is_trading_day, session_close_time

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[1]
RECORDINGS = REPO / "Data" / "stream_recordings" / "schwab"
RECORDER_STATUS = REPO / "Data" / "runtime" / "schwab_stream_recorder_status.json"
ET = ZoneInfo("America/New_York")
SERVICE_FILE = "LEVELONE_OPTIONS.jsonl"
KEEP_PREMIUM = 500.0  # events below this count in totals and percentiles but are not listed
MAX_EVENTS = 250_000  # per underlying; the oldest listed events go first
READ_CHUNK = 8 << 20
READ_BUDGET_SECONDS = 1.5  # per request; a long backlog is caught up over several requests
BINS = np.logspace(0, 9, 451)  # $1 .. $1B in ~4.7% steps, for session percentiles
SIDES = ("mid", "ask", "bid")
_SYMBOL = re.compile(r"^(\S+)\s*(\d{6})([CP])(\d{8})$")
# Same rule as the nightly table (signals/options_flow/daily_flow.py): traded >= 500 and >= 2x the day's
# starting open interest. Intraday the volume is the day so far, so a contract can cross it late in the day.
UNUSUAL_MIN_VOLUME, UNUSUAL_VOLUME_TO_OI = 500.0, 2.0
PACE_MIN_EARLIER_MINUTES = 30  # recorded minutes before the window needed for a pace ratio
PACE_MIN_WINDOW_SHARE = 0.5  # the stream must have been up for half the window
LEAN_MIN_SIDED_PREMIUM = 50_000.0  # below this much side-classified premium the lean is noise


def parse_option_symbol(symbol: str) -> tuple[str, date, str, float] | None:
    """Schwab option symbol 'QQQ   261204C00655000' -> (root, expiry, 'C'/'P', strike)."""
    match = _SYMBOL.match(str(symbol or "").strip())
    if not match:
        return None
    root, ymd, kind, strike = match.groups()
    try:
        expiry = date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:]))
    except ValueError:
        return None
    return root, expiry, kind, int(strike) / 1000.0


def classify_side(price: float, bid: float | None, ask: float | None) -> int:
    """Index into SIDES: 1 at/above the ask, 2 at/below the bid, 0 otherwise or without a quote."""
    if ask is not None and ask > 0 and price >= ask - 1e-9:
        return 1
    if bid is not None and bid > 0 and price <= bid + 1e-9:
        return 2
    return 0


class _Underlying:
    """Events, percentiles and minute totals for one underlying's streamed contracts."""

    COLUMNS = ("trade_ms", "recv_ms", "contract", "price", "size", "premium", "side", "single", "day_vol", "oi")

    def __init__(self) -> None:
        self.hist = np.zeros(len(BINS) + 1, dtype=np.int64)
        self.contracts: list[tuple[str, date, str, float]] = []  # (symbol, expiry, type, strike)
        self.index: dict[str, int] = {}
        self.pending: list[tuple] = []
        self.arrays: dict[str, np.ndarray] = {c: np.empty(0) for c in self.COLUMNS}
        # minute -> [call contracts, put contracts, call premium, put premium,
        #            call premium at ask, call premium at bid, put premium at ask, put premium at bid]
        self.minutes: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(8))
        self.strike_minutes: dict[int, dict[float, float]] = defaultdict(lambda: defaultdict(float))
        # contract id -> [contracts, premium, premium at the ask, premium at the bid] over recorded events
        self.contract_totals: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(4))

    def contract_id(self, symbol: str, expiry: date, kind: str, strike: float) -> int:
        idx = self.index.get(symbol)
        if idx is None:
            idx = self.index[symbol] = len(self.contracts)
            self.contracts.append((symbol, expiry, kind, strike))
        return idx

    def add(self, trade_ms: int, recv_ms: int, contract: int, price: float, size: float, side: int,
            single: bool, day_vol: float, oi: float) -> None:
        premium = size * price * 100.0
        self.hist[np.searchsorted(BINS, premium)] += 1
        kind, strike = self.contracts[contract][2], self.contracts[contract][3]
        call = kind == "C"
        row = self.minutes[trade_ms // 60_000]
        row[0 if call else 1] += size
        row[2 if call else 3] += premium
        if side:
            row[(4 if call else 6) + (side - 1)] += premium
        self.strike_minutes[trade_ms // 60_000][strike] += size
        totals = self.contract_totals[contract]
        totals[0] += size
        totals[1] += premium
        if side:
            totals[1 + side] += premium
        if premium >= KEEP_PREMIUM:
            self.pending.append((trade_ms, recv_ms, contract, price, size, premium, side, single, day_vol, oi))

    def columns(self) -> dict[str, np.ndarray]:
        if self.pending:
            block = list(zip(*self.pending))
            self.pending = []
            for name, values in zip(self.COLUMNS, block):
                self.arrays[name] = np.concatenate([self.arrays[name], np.asarray(values, dtype=float)])
            if len(self.arrays["premium"]) > MAX_EVENTS:
                for name in self.COLUMNS:
                    self.arrays[name] = self.arrays[name][-MAX_EVENTS:]
        return self.arrays

    def quantile(self, q: float) -> float | None:
        total = int(self.hist.sum())
        if not total:
            return None
        cut = int(np.searchsorted(np.cumsum(self.hist), q * total))
        return float(BINS[min(cut, len(BINS) - 1)])


class LiveOptionFlow:
    def __init__(self, root: Path = RECORDINGS, status_path: Path = RECORDER_STATUS,
                 clock: Callable[[], datetime] | None = None, background: bool = False) -> None:
        self.root, self.status_path = Path(root), Path(status_path)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._background, self._thread = background, None
        self._reset(None)

    def _ensure_thread(self) -> None:
        """From the first request on, keep reading every second so the backlog never builds up."""
        if self._background and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="amethyst-live-flow")
            self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                with self._lock:
                    self._poll()
            except Exception:
                logger.exception("live option flow read failed; retrying")
            time.sleep(1.0)

    def _reset(self, day: str | None) -> None:
        self._day, self._offset = day, 0
        self._state: dict[str, dict[str, Any]] = {}
        self._under: dict[str, _Underlying] = {}
        self._lines = self._anomalies = 0
        self._last_recv_ns = 0
        self._caught_up = False
        self._active_minutes: set[int] = set()  # trade minutes with any event: when the stream was really up

    def _poll(self) -> None:
        day = self._clock().astimezone(ET).date().isoformat()
        if day != self._day:
            self._reset(day)
        path = self.root / day / SERVICE_FILE
        if not path.exists():
            self._caught_up = True
            return
        deadline = time.monotonic() + READ_BUDGET_SECONDS
        size = path.stat().st_size
        if size < self._offset:  # the file was replaced; start over
            self._reset(day)
        with open(path, "rb") as fh:
            while self._offset < size and time.monotonic() < deadline:
                fh.seek(self._offset)
                chunk = fh.read(READ_CHUNK)
                end = chunk.rfind(b"\n")
                if end < 0:
                    break  # only a partial line so far
                for line in chunk[: end + 1].splitlines():
                    if line.strip():
                        self._apply(line)
                self._offset += end + 1
        self._caught_up = chunk_complete(path, self._offset)

    def _apply(self, line: bytes) -> None:
        try:
            record = json.loads(line)
        except ValueError:
            self._anomalies += 1
            return
        recv_ns = int(record.get("recv_ns") or 0)
        self._last_recv_ns = max(self._last_recv_ns, recv_ns)
        self._lines += 1
        for item in record.get("content") or []:
            if isinstance(item, dict):
                self._update(item, recv_ns)

    def _update(self, item: dict[str, Any], recv_ns: int) -> None:
        symbol = item.get("key") or item.get("SYMBOL")
        state = self._state.get(symbol)
        if state is None:
            meta = parse_option_symbol(symbol)
            if meta is None:
                return
            under = self._under.setdefault(meta[0], _Underlying())
            state = self._state[symbol] = {"under": meta[0], "id": under.contract_id(symbol, *meta[1:]),
                                           "bid": None, "ask": None, "last": None, "vol": None, "oi": 0.0}
        bid0, ask0 = state["bid"], state["ask"]
        for field, key in (("BID_PRICE", "bid"), ("ASK_PRICE", "ask"), ("LAST_PRICE", "last"), ("OPEN_INTEREST", "oi")):
            if item.get(field) is not None:
                state[key] = float(item[field])
        if item.get("TOTAL_VOLUME") is None:
            return
        volume, previous = float(item["TOTAL_VOLUME"]), state["vol"]
        state["vol"] = volume
        if previous is None or "OPEN_INTEREST" in item:
            return  # baseline: first sight or a (re)subscription snapshot
        added = volume - previous
        if added < 0:
            self._anomalies += 1
            return
        price = state["last"]
        if added == 0 or not price or price <= 0:
            return
        side = classify_side(price, bid0 if bid0 is not None else state["bid"], ask0 if ask0 is not None else state["ask"])
        last_size = item.get("LAST_SIZE")
        trade_ms = int(item.get("TRADE_TIME_MILLIS") or recv_ns // 1_000_000)
        self._under[state["under"]].add(trade_ms, recv_ns // 1_000_000, state["id"], price, added, side,
                                        last_size is not None and float(last_size) == added, volume, state["oi"])
        self._active_minutes.add(trade_ms // 60_000)

    def _recorder_status(self) -> dict[str, Any]:
        try:
            status = json.loads(self.status_path.read_text())
        except (OSError, ValueError):
            return {"available": False}
        options = status.get("options") or {}
        return {"available": True, "connected": status.get("connected"), "written_at": status.get("written_at"),
                "option_underlyings": options.get("underlyings"), "option_contracts": options.get("subscribed"),
                "pinned_names": options.get("pinned_names") or [],
                "ranked_names": options.get("ranked_names") or [], "refreshed_at": options.get("refreshed_at"),
                "refused_at": options.get("refused_at"), "option_errors": options.get("errors") or []}

    def _status(self) -> dict[str, Any]:
        return {"recorder": self._recorder_status(), "day": self._day, "lines": self._lines,
                "anomalies": self._anomalies, "caught_up": self._caught_up,
                "through": datetime.fromtimestamp(self._last_recv_ns / 1e9, timezone.utc).isoformat()
                if self._last_recv_ns else None,
                "lag_seconds": max(0.0, self._clock().timestamp() - self._last_recv_ns / 1e9)
                if self._last_recv_ns else None}

    def query(self, *, symbol: str, scope: str = "symbol", minutes: int = 0, tier: str = "all",
              option_type: str = "all", side: str = "all", sort: str = "time", strike: float | None = None,
              min_premium: float = 0.0, limit: int = 150) -> dict[str, Any]:
        self._ensure_thread()
        with self._lock:
            self._poll()
            return self._query(symbol.upper(), scope, minutes, tier, option_type, side, sort, strike, min_premium, limit)

    def _query(self, symbol, scope, minutes, tier, option_type, side, sort, strike, min_premium, limit) -> dict[str, Any]:
        # Windows run back from the clock, not the last message: a stalled stream shows nothing recent.
        now_ns = int(self._clock().timestamp() * 1e9)
        out: dict[str, Any] = {
            "source": "live", "symbol": symbol, "scope": scope, "streamed": sorted(self._under),
            "status": self._status(),
            "thresholds": None, "summary": None, "rows": [], "matched": 0, "markers": [],
        }
        names = sorted(self._under) if scope == "all" else [symbol] if symbol in self._under else []
        if not names:
            return out
        cutoff_ms = now_ns // 1_000_000 - minutes * 60_000 if minutes > 0 else 0
        totals = np.zeros(8)
        strikes: dict[tuple[str, float], float] = defaultdict(float)
        tables = []
        for name in names:
            under = self._under[name]
            for minute, row in under.minutes.items():
                if (minute + 1) * 60_000 > cutoff_ms:
                    totals += row
                    for k, contracts in under.strike_minutes[minute].items():
                        strikes[(name, k)] += contracts
            top5, top1 = under.quantile(0.95), under.quantile(0.99)
            cols = under.columns()
            if not len(cols["premium"]) or top5 is None:
                continue
            meta = under.contracts
            ids = cols["contract"].astype(int)
            kinds = np.array([m[2] for m in meta])[ids]
            strike_of = np.array([m[3] for m in meta])[ids]
            mask = cols["trade_ms"] >= cutoff_ms
            if tier in {"5", "1"}:
                mask &= cols["premium"] >= (top1 if tier == "1" else top5)
            if option_type in {"C", "P"}:
                mask &= kinds == option_type
            if min_premium > 0:
                mask &= cols["premium"] >= min_premium
            if side in {"ask", "bid", "mid"}:
                mask &= cols["side"] == SIDES.index(side)
            if strike is not None and scope != "all":
                mask &= np.isclose(strike_of, strike)
            tables.append((name, under, cols, kinds, strike_of, mask, top5, top1))
            if name == symbol:
                out["thresholds"] = {"top5": top5, "top1": top1}
                big = np.flatnonzero(cols["premium"] >= top1)
                big = big[np.argsort(-cols["premium"][big])][:60]
                out["markers"] = [self._row(name, under, cols, kinds, strike_of, i, top5, top1) for i in big]

        out["summary"] = {
            "call_contracts": totals[0], "put_contracts": totals[1], "call_premium": totals[2], "put_premium": totals[3],
            "call_ask_premium": totals[4], "call_bid_premium": totals[5],
            "put_ask_premium": totals[6], "put_bid_premium": totals[7],
            "top_strikes": [{"symbol": n, "strike": k, "contracts": v}
                            for (n, k), v in sorted(strikes.items(), key=lambda x: -x[1])[:5]],
        }
        candidates = []
        sort_key = {"premium": "premium", "size": "size", "time": "trade_ms"}.get(sort, "trade_ms")
        for name, under, cols, kinds, strike_of, mask, top5, top1 in tables:
            idx = np.flatnonzero(mask)
            out["matched"] += int(len(idx))
            values = strike_of if sort == "strike" else cols[sort_key]
            idx = idx[np.argsort(-values[idx], kind="stable")][:limit]
            candidates += [(float(values[i]), name, i, under, cols, kinds, strike_of, top5, top1) for i in idx]
        candidates.sort(key=lambda c: -c[0])
        out["rows"] = [self._row(n, u, c, k, s, i, t5, t1) for _, n, i, u, c, k, s, t5, t1 in candidates[:limit]]
        return out

    def overview(self, *, window_minutes: int = 30, limit: int = 800) -> dict[str, Any]:
        """Every streamed underlying today, and its unusual contracts, for the Options Flow page.

        Day volume comes from each contract's cumulative volume, so it is complete for the streamed contracts
        even across a recorder gap. Premium prices the volume the stream saw at its trade prices and the rest
        (before the first update, or during a gap) at the current quote midpoint. Side (at the ask vs at the
        bid), lean and the pace ratio come from recorded events only, so they cover the minutes the stream was up.
        """
        self._ensure_thread()
        with self._lock:
            self._poll()
            return self._overview(max(5, min(int(window_minutes), 120)), max(1, min(int(limit), 1000)))

    def _overview(self, window: int, limit: int) -> dict[str, Any]:
        now = self._clock()
        day = date.fromisoformat(self._day) if self._day else now.astimezone(ET).date()
        end = now
        if is_trading_day(day):  # after the close, the window is the session's last minutes, not empty
            end = min(now, datetime.combine(day, session_close_time(day), tzinfo=ET))
        end_min = int(end.timestamp() // 60)
        start_min = end_min - window
        open_min = int(datetime.combine(day, dtime(9, 30), tzinfo=ET).timestamp() // 60)
        recent_up = sum(1 for m in self._active_minutes if start_min < m <= end_min)
        earlier_up = sum(1 for m in self._active_minutes if open_min <= m <= start_min)
        pace_ok = earlier_up >= PACE_MIN_EARLIER_MINUTES and recent_up >= PACE_MIN_WINDOW_SHARE * window
        out: dict[str, Any] = {
            "source": "live", "status": self._status(), "window_minutes": window, "window_end": end.isoformat(),
            "minutes_up": len(self._active_minutes), "recent_minutes_up": recent_up, "pace_available": pace_ok,
            "unusual_rule": {"min_volume": UNUSUAL_MIN_VOLUME, "volume_to_oi": UNUSUAL_VOLUME_TO_OI},
            "names": [], "contracts": [],
        }
        agg = {name: {"premium": 0.0, "call_premium": 0.0, "contracts": 0.0, "unusual": 0, "top": None}
               for name in self._under}
        contracts = []
        for state in self._state.values():
            volume = state["vol"]
            if not volume:
                continue
            under = self._under[state["under"]]
            _, expiry, kind, strike = under.contracts[state["id"]]
            mark = _mark(state)
            totals = under.contract_totals.get(state["id"])
            seen, seen_premium = (float(totals[0]), float(totals[1])) if totals is not None else (0.0, 0.0)
            unseen = max(0.0, volume - seen)
            premium = seen_premium + (unseen * mark * 100.0 if mark else 0.0)
            name = agg[state["under"]]
            name["premium"] += premium
            name["contracts"] += volume
            if kind == "C":
                name["call_premium"] += premium
            if name["top"] is None or premium > name["top"][0]:
                name["top"] = (premium, f"{expiry:%m-%d} {strike:g}{kind}")
            oi = float(state["oi"] or 0.0)
            if volume < UNUSUAL_MIN_VOLUME or volume < UNUSUAL_VOLUME_TO_OI * max(oi, 1.0):
                continue
            name["unusual"] += 1
            sided = float(totals[2] + totals[3]) if totals is not None else 0.0
            contracts.append({
                "symbol": state["under"], "expiry": expiry.isoformat(), "dte": (expiry - day).days, "type": kind,
                "strike": strike, "day_volume": volume, "open_interest": oi, "vol_oi": volume / max(oi, 1.0),
                "premium": premium, "mark": mark, "ask_share": float(totals[2]) / sided if sided > 0 else None,
                "sided_premium": sided, "seen_share": min(1.0, seen / volume),
            })
        rows = []
        for symbol, under in self._under.items():
            total = np.zeros(8)
            recent = earlier = 0.0
            for minute, row in under.minutes.items():
                total += row
                if start_min < minute <= end_min:
                    recent += float(row[2] + row[3])
                elif open_min <= minute <= start_min:
                    earlier += float(row[2] + row[3])
            recorded, sided = float(total[2] + total[3]), float(total[4:].sum())
            net = float((total[4] - total[5]) - (total[6] - total[7]))
            top1 = under.quantile(0.99)
            name = agg[symbol]
            rows.append({
                "symbol": symbol, "premium": name["premium"], "contracts": name["contracts"],
                "call_share": name["call_premium"] / name["premium"] if name["premium"] > 0 else None,
                "recorded_premium": recorded, "side_share": sided / recorded if recorded > 0 else None,
                "net_premium": net, "lean": net / sided if sided >= LEAN_MIN_SIDED_PREMIUM else None,
                "recent_premium": recent,
                "pace": (recent / recent_up) / (earlier / earlier_up) if pace_ok and earlier > 0 else None,
                "unusual": name["unusual"],
                "big_prints": int(np.sum(under.columns()["premium"] >= top1)) if top1 else 0,
                "top_contract": name["top"][1] if name["top"] else None,
                "top_premium": name["top"][0] if name["top"] else None,
            })
        out["names"] = sorted(rows, key=lambda r: -r["premium"])
        out["unusual_total"] = len(contracts)
        out["contracts"] = sorted(contracts, key=lambda c: -c["premium"])[:limit]
        return out

    @staticmethod
    def _row(name, under, cols, kinds, strike_of, i, top5, top1) -> dict[str, Any]:
        premium, size = float(cols["premium"][i]), float(cols["size"][i])
        day_vol, oi = float(cols["day_vol"][i]), float(cols["oi"][i])
        notes = ["Single" if cols["single"][i] else "Burst"]
        if oi > 0 and day_vol > oi:
            notes.append("Vol>OI")
        return {
            "timestamp": datetime.fromtimestamp(cols["trade_ms"][i] / 1000, timezone.utc).isoformat(),
            "seen_after_seconds": max(0.0, (cols["recv_ms"][i] - cols["trade_ms"][i]) / 1000),
            "symbol": name, "expiry": under.contracts[int(cols["contract"][i])][1].isoformat(),
            "strike": float(strike_of[i]), "type": str(kinds[i]), "price": float(cols["price"][i]),
            "size": int(size), "premium": premium, "side": SIDES[int(cols["side"][i])],
            "condition": " · ".join(notes), "day_volume": day_vol, "open_interest": oi,
            "tier": "1" if top1 is not None and premium >= top1 else "5" if premium >= top5 else "",
        }


def _mark(state: dict[str, Any]) -> float | None:
    """Quote midpoint when there is a two-sided quote, else the last trade price."""
    bid, ask, last = state["bid"], state["ask"], state["last"]
    if bid and ask and bid > 0 and ask >= bid:
        return (bid + ask) / 2.0
    return last if last and last > 0 else None


def chunk_complete(path: Path, offset: int) -> bool:
    """True when nothing but a partial line lies past ``offset``."""
    with open(path, "rb") as fh:
        fh.seek(offset)
        return b"\n" not in fh.read(READ_CHUNK)
