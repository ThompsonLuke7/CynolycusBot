"""Today's option trades for the Amethyst trades panel (read-only).

Source: Alpaca ``/v1beta1/options/trades`` without the OPRA agreement, which serves
individual prints about 15 minutes late. Checked 2026-12-04 on one QQQ 0DTE contract:
prints from the open summed to 98.6% of the same feed's daily-bar volume. It carries no
bid/ask at trade time, so buyer/seller side is unknown and is never inferred here.

The tape runs from 07:30 ET (the early-morning option session, 07:30-09:25, for the designated underliers) to 15
minutes after the close (ETF/index options, and the 16:00-16:15 after-hours session of the designated stocks).
Alpaca marks every extended-hours print with condition 'v' (checked 2026-12-21/22; such prints exist from
2026-10-19; an ETF's 16:00-16:15 prints are regular hours and carry no 'v'); they are labelled "Extended hours"
and are not separated from regular prints in the summary. A name with no early session simply has no prints
before 09:30.

The tape is pulled incrementally in time windows, a few pages per request, because a
full session near the money is large and the data rate limit is shared with the
trading modules. Each completed window is saved once to
Data/option_prints/alpaca/{session}/{SYMBOL}_{expiry}_{low}-{high}/ as its own parquet part
(never rewritten), so a restart or a second look reloads from disk instead of re-downloading. Caches written before
the 07:30 start (2026-12-22 and earlier) begin at 09:30; a reload keeps that start rather than filling the head.
"""
from __future__ import annotations

import threading
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import latest_session_date, session_close_time

ET = ZoneInfo("America/New_York")
CACHE_ROOT = Path(__file__).resolve().parents[1] / "Data" / "option_prints" / "alpaca"
FEED_DELAY = timedelta(minutes=16)  # the feed is 15 minutes late; keep a margin
WINDOW = timedelta(minutes=15)
TAPE_OPEN = time(7, 30)  # early-morning option session for the designated underliers
PAGES_PER_CALL = 6
PAGE_LIMIT = 10_000
MAX_STRIKES = 50  # 50 strikes x call/put = the endpoint's 100-symbol limit
MAX_TAPES = 3
CANCEL_CODES = frozenset("ACEG")  # OPRA cancel messages, not trades
MULTI_LEG_CODES = frozenset("fghijklmnopqrstu")
CONDITION_LABELS = {"I": "Electronic", "S": "Sweep", "a": "Auction", "b": "Auction sweep",
                    "c": "Cross", "d": "Cross sweep", "e": "Floor", "D": "Late",
                    "B": "Late", "F": "Late open", "H": "Late open", "J": "Reopen", "v": "Extended hours"}
_COLUMNS = ["ts", "contract", "price", "size", "cond"]


def occ_symbol(root: str, expiry: date, option_type: str, strike: float) -> str:
    return f"{root}{expiry:%y%m%d}{option_type}{int(round(strike * 1000)):08d}"


def _api_time(value: datetime, *, after: bool = False) -> str:
    """RFC3339; ``after`` starts one nanosecond past a window end already pulled (end is inclusive)."""
    stamp = value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return stamp + (".000000001Z" if after else "Z")


def _part_end(path: Path) -> datetime:
    return datetime.strptime(path.stem.split("_")[-1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def _part_start(path: Path) -> datetime:
    return datetime.strptime(path.stem.split("_")[-2], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


class _Tape:
    def __init__(self, symbol: str, expiry: date, session: date, strikes: list[float],
                 cache_root: Path | None = None) -> None:
        self.symbol, self.expiry, self.session = symbol, expiry, session
        self.strikes = strikes
        self.contracts = [(strike, kind) for strike in strikes for kind in ("C", "P")]
        self.ids = {occ_symbol(symbol, expiry, kind, strike): i for i, (strike, kind) in enumerate(self.contracts)}
        self.open = datetime.combine(session, TAPE_OPEN, tzinfo=ET).astimezone(timezone.utc)
        # ETF and index options trade 15 minutes past the equity close, and so do the designated stocks'
        # options in the after-hours session.
        self.close = (datetime.combine(session, session_close_time(session), tzinfo=ET)
                      + timedelta(minutes=15)).astimezone(timezone.utc)
        self.covered_to = self.open
        self.pending: dict[str, Any] | None = None
        self.frame = pd.DataFrame(columns=_COLUMNS)
        self.cancels = 0
        self.lock = threading.Lock()
        self.cache_dir = None
        if cache_root is not None:
            self.cache_dir = (Path(cache_root) / session.isoformat()
                              / f"{symbol}_{expiry:%Y%m%d}_{strikes[0]:g}-{strikes[-1]:g}")
            self._load_cache()

    def _load_cache(self) -> None:
        """Reload saved windows; they are contiguous from the open, so coverage is the latest part's end.

        A cache begun before the 07:30 open existed starts at 09:30: the tape then starts there too (its head is
        not filled in, so no window is fetched twice) and reports that start as tape_from."""
        parts = sorted(self.cache_dir.glob("part_*.parquet"), key=_part_end) if self.cache_dir.exists() else []
        if not parts:
            return
        self.open = max(self.open, _part_start(parts[0]))
        names = {name: i for name, i in self.ids.items()}
        frames = []
        for part in parts:
            frame = pd.read_parquet(part)
            if len(frame):
                frame["contract"] = frame.pop("symbol").map(names)
                frames.append(frame.dropna(subset=["contract"]).astype({"contract": int}))
        if frames:
            self.frame = pd.concat(frames, ignore_index=True)[_COLUMNS]
        self.covered_to = _part_end(parts[-1])

    def _save_part(self, start: datetime, end: datetime, part: pd.DataFrame | None) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"part_{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.parquet"
        if path.exists():
            return  # saved windows are never rewritten
        names = [name for name, _ in sorted(self.ids.items(), key=lambda kv: kv[1])]
        out = (part if part is not None else pd.DataFrame(columns=_COLUMNS)).copy()
        out["symbol"] = [names[int(i)] for i in out.pop("contract")]
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        tmp = path.with_suffix(".tmp")
        out.to_parquet(tmp, index=False)
        tmp.rename(path)

    def advance(self, client: Any, now: datetime) -> None:
        target = min(now - FEED_DELAY, self.close).replace(microsecond=0)
        fresh: list[pd.DataFrame] = []
        try:
            for _ in range(PAGES_PER_CALL):
                if self.pending is None:
                    behind = target - self.covered_to
                    if behind <= timedelta(0) or (behind < timedelta(seconds=20) and target < self.close):
                        break
                    self.pending = {"end": min(self.covered_to + WINDOW, target), "token": None, "rows": []}
                response = client.get_option_trades(
                    symbols=",".join(self.ids),
                    start=_api_time(self.covered_to, after=self.covered_to > self.open),
                    end=_api_time(self.pending["end"]),
                    limit=PAGE_LIMIT,
                    page_token=self.pending["token"],
                )
                for name, trades in (response.get("trades") or {}).items():
                    contract = self.ids.get(name)
                    if contract is None:
                        continue
                    for trade in trades:
                        code = str(trade.get("c") or "")
                        if code in CANCEL_CODES:
                            self.cancels += 1
                            continue
                        self.pending["rows"].append((trade["t"], contract, float(trade["p"]), int(trade["s"]), code))
                self.pending["token"] = response.get("next_page_token")
                if self.pending["token"]:
                    continue
                # A window is committed only once every contract's pages are in.
                part = None
                if self.pending["rows"]:
                    part = pd.DataFrame(self.pending["rows"], columns=_COLUMNS)
                    part["ts"] = pd.to_datetime(part["ts"], utc=True, format="ISO8601")
                    fresh.append(part)
                self._save_part(self.covered_to, self.pending["end"], part)
                self.covered_to = self.pending["end"]
                self.pending = None
        finally:
            if fresh:
                parts = ([self.frame] if len(self.frame) else []) + fresh
                self.frame = pd.concat(parts, ignore_index=True)

    def backfilling(self, now: datetime) -> bool:
        return self.pending is not None or min(now - FEED_DELAY, self.close) - self.covered_to > WINDOW


class OptionTapeStore:
    def __init__(self, client_factory: Callable[[], Any], clock: Callable[[], datetime] | None = None,
                 cache_root: Path | None = CACHE_ROOT) -> None:
        self._client_factory = client_factory
        self._cache_root = cache_root
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._client: Any = None
        self._tapes: dict[tuple[str, date, date], _Tape] = {}
        self._lock = threading.Lock()

    def _tape(self, symbol: str, expiry: date, session: date, spot: float, strikes: list[float]) -> _Tape:
        key = (symbol, expiry, session)
        with self._lock:
            tape = self._tapes.pop(key, None)
            # Re-anchor (and pull again from the open) once spot nears the edge of the tracked strikes.
            if tape is not None and len(tape.strikes) == MAX_STRIKES:
                margin = (tape.strikes[-1] - tape.strikes[0]) * 0.15
                if not tape.strikes[0] + margin <= spot <= tape.strikes[-1] - margin:
                    tape = None
            if tape is None:
                nearest = sorted(sorted(set(strikes), key=lambda k: abs(k - spot))[:MAX_STRIKES])
                if not nearest:
                    raise ValueError("no strikes to pull trades for")
                tape = _Tape(symbol, expiry, session, nearest, cache_root=self._cache_root)
            self._tapes[key] = tape  # most recently used last
            while len(self._tapes) > MAX_TAPES:
                self._tapes.pop(next(iter(self._tapes)))
            return tape

    def query(
        self,
        *,
        symbol: str,
        expiry: date,
        spot: float,
        strikes: list[float],
        advance: bool = True,
        minutes: int = 0,
        tier: str = "all",
        option_type: str = "all",
        include_multi: bool = True,
        sort: str = "time",
        strike: float | None = None,
        min_premium: float = 0.0,
        limit: int = 150,
    ) -> dict[str, Any]:
        now = self._clock()
        tape = self._tape(symbol, expiry, latest_session_date(now), spot, strikes)
        error = None
        with tape.lock:
            if advance:
                try:
                    if self._client is None:
                        self._client = self._client_factory()
                    tape.advance(self._client, now)
                except Exception as exc:  # keep showing what is already loaded, and say why it stopped
                    error = str(exc)
            frame, covered_to = tape.frame, tape.covered_to
            backfilling, cancels = tape.backfilling(now), tape.cancels

        out = {
            "symbol": symbol, "expiry": expiry.isoformat(), "session": tape.session.isoformat(),
            "strike_low": tape.strikes[0], "strike_high": tape.strikes[-1],
            "tape_from": tape.open.isoformat(),
            "complete_through": covered_to.isoformat() if covered_to > tape.open else None,
            "backfilling": backfilling, "cancel_messages": cancels, "error": error,
            "thresholds": None, "summary": None, "rows": [], "matched": 0, "markers": [],
        }
        if not len(frame):
            return out
        size = frame["size"].to_numpy(dtype=float)
        premium = frame["price"].to_numpy(dtype=float) * size * 100.0
        # Percentiles rank every loaded trade this session, so filters do not move the bar.
        p95, p99 = np.percentile(premium, [95, 99])
        contract = frame["contract"].to_numpy(dtype=int)
        strikes_all = np.array([c[0] for c in tape.contracts])[contract]
        is_call = np.array([c[1] == "C" for c in tape.contracts])[contract]
        cond = frame["cond"].to_numpy(dtype=str)
        multi = np.isin(cond, list(MULTI_LEG_CODES))

        scope = np.ones(len(frame), dtype=bool)
        if minutes > 0:
            scope &= (frame["ts"] > covered_to - timedelta(minutes=minutes)).to_numpy()
        if not include_multi:
            scope &= ~multi
        large = scope & (premium >= p99)

        def total(mask: np.ndarray, values: np.ndarray) -> float:
            return float(values[mask].sum())

        by_strike = pd.DataFrame({"strike": strikes_all[scope], "contracts": size[scope], "premium": premium[scope]})
        top = by_strike.groupby("strike", as_index=False).sum().nlargest(5, "contracts")
        out["summary"] = {
            "trades": int(scope.sum()),
            "call_contracts": total(scope & is_call, size), "put_contracts": total(scope & ~is_call, size),
            "call_premium": total(scope & is_call, premium), "put_premium": total(scope & ~is_call, premium),
            "large_call_premium": total(large & is_call, premium), "large_put_premium": total(large & ~is_call, premium),
            "multi_leg_share": total(scope & multi, size) / total(scope, size) if scope.any() else None,
            "top_strikes": top.to_dict(orient="records"),
        }
        out["thresholds"] = {"top5": float(p95), "top1": float(p99)}

        rows = scope.copy()
        if tier in {"5", "1"}:
            rows &= premium >= (p99 if tier == "1" else p95)
        if option_type in {"C", "P"}:
            rows &= is_call == (option_type == "C")
        if strike is not None:
            rows &= np.isclose(strikes_all, strike)
        if min_premium > 0:
            rows &= premium >= min_premium
        index = np.flatnonzero(rows)
        out["matched"] = int(len(index))
        keys = {"premium": premium, "size": size, "strike": strikes_all,
                "time": frame["ts"].astype("int64").to_numpy()}
        values = keys.get(sort, keys["time"])
        ordered = index[np.argsort(-values[index], kind="stable")][: max(1, min(int(limit), 500))]
        prices = frame["price"].to_numpy(dtype=float)

        def row(i: int) -> dict[str, Any]:
            return {
                "timestamp": frame["ts"].iloc[i].isoformat(), "symbol": symbol, "strike": float(strikes_all[i]),
                "type": "C" if is_call[i] else "P", "price": float(prices[i]), "size": int(size[i]),
                "premium": float(premium[i]), "multi_leg": bool(multi[i]), "side": None,
                "condition": "Multi-leg" if multi[i] else CONDITION_LABELS.get(cond[i], cond[i]),
                "tier": "1" if premium[i] >= p99 else "5" if premium[i] >= p95 else "",
            }

        out["rows"] = [row(i) for i in ordered]
        # Chart markers: the session's largest top-1% prints, whatever the table filters are.
        big = np.flatnonzero(premium >= p99)
        out["markers"] = [row(i) for i in big[np.argsort(-premium[big])][:60]]
        return out
