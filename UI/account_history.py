"""Account value history for the hub's overview chart (read-only).

Source: Alpaca ``GET /v2/account/portfolio/history`` for the account in ``.env``
(paper unless that file points elsewhere). The hub's equity card reads the same account.

Two valuation bases, never spliced together:

* Intraday ranges (1D at 5-minute points, 1W at 15-minute points, regular hours) use
  Alpaca's intraday marks. They agree with ``/v2/account`` equity.
* Daily ranges (1M, 3M, YTD, All: one point per session) use Alpaca's end-of-day equity,
  the figure it reports as ``last_equity``. A session's point appears after Alpaca's
  nightly run.

On the paper account the two bases disagree. Checked 2026-12-17: since late August 2026
the end-of-day equity has run $17k-$90k below the same session's last intraday mark,
and the intraday series is corrupt before about 2026-08-18 (values below zero and above
$1M). Every daily payload therefore carries ``basis_gap``, the latest session's two
figures side by side, so the page states the gap instead of hiding it.

Data rules:

* Points whose equity is null or not finite are dropped and counted (``dropped.null``).
* Leading zero-equity points (sessions before the account was funded) are dropped and
  counted (``dropped.pre_funding``). Later zeros are kept.
* Chart times: intraday points are New York wall clock written as UTC seconds (how the
  UI's Lightweight Charts pages place session ticks); daily points are the session date
  at 00:00 UTC. Alpaca stamps a daily point 4 hours after that session's close, so its
  New York date is the session date.
* Alpaca refuses intraday timeframes for windows over 30 days, so 1W is the longest
  intraday range.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
PORTFOLIO_HISTORY_PATH = "/v2/account/portfolio/history"

Fetch = Callable[[Mapping[str, str]], Mapping[str, Any]]


@dataclass(frozen=True)
class HistoryRange:
    key: str
    label: str
    intraday: bool
    timeframe: str
    period: str | None  # None: from Jan 1 (New York) of the current year to now
    ttl_seconds: float


RANGES: dict[str, HistoryRange] = {r.key: r for r in (
    # Two sessions: the latest one is drawn, the one before supplies the prior close.
    HistoryRange("1D", "1 day", True, "5Min", "2D", 60.0),
    HistoryRange("1W", "1 week", True, "15Min", "1W", 60.0),
    HistoryRange("1M", "1 month", False, "1D", "1M", 600.0),
    HistoryRange("3M", "3 months", False, "1D", "3M", 600.0),
    HistoryRange("YTD", "Year to date", False, "1D", None, 600.0),
    HistoryRange("ALL", "All time", False, "1D", "all", 600.0),
)}
DEFAULT_RANGE = "1D"
# Daily payloads compare their latest session with the last intraday mark of that session.
_GAP_SOURCE = RANGES["1W"]


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def session_date(ts: int) -> date:
    return datetime.fromtimestamp(ts, ET).date()


def chart_time(ts: int, *, intraday: bool) -> int:
    if intraday:
        return int(datetime.fromtimestamp(ts, ET).replace(tzinfo=timezone.utc).timestamp())
    d = session_date(ts)
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def parse_points(raw: Mapping[str, Any]) -> tuple[list[tuple[int, float]], dict[str, int]]:
    """(UTC seconds, equity) in time order, with the counts the data rules drop."""
    stamps = list(raw.get("timestamp") or [])
    equity = list(raw.get("equity") or [])
    if len(stamps) != len(equity):
        raise ValueError(
            f"portfolio history is misaligned: {len(stamps)} timestamps vs {len(equity)} equity values")
    points, nulls = [], 0
    for ts, value in zip(stamps, equity):
        v = _finite(value)
        if v is None:
            nulls += 1
            continue
        points.append((int(ts), v))
    points.sort()
    funded = next((i for i, (_, v) in enumerate(points) if v != 0.0), len(points))
    return points[funded:], {"null": nulls, "pre_funding": funded}


def last_mark_by_session(points: list[tuple[int, float]]) -> dict[date, float]:
    out: dict[date, float] = {}
    for ts, v in points:  # time order, so the last write per session wins
        out[session_date(ts)] = v
    return out


def summarize(points: list[tuple[int, float]], baseline: float, *, intraday: bool) -> dict[str, Any]:
    """Change against the baseline, high, low and the largest peak-to-trough fall on the drawn points."""
    t = lambda ts: chart_time(ts, intraday=intraday)  # noqa: E731
    hi = max(points, key=lambda p: p[1])
    lo = min(points, key=lambda p: p[1])
    peak_ts, peak = points[0]
    worst = {"abs": 0.0, "pct": 0.0, "peak_t": None, "trough_t": None}
    for ts, v in points:
        if v > peak:
            peak_ts, peak = ts, v
        fall = v - peak
        if fall < worst["abs"]:
            worst = {"abs": round(fall, 2), "pct": round(fall / peak, 6) if peak > 0 else None,
                     "peak_t": t(peak_ts), "trough_t": t(ts)}
    last_ts, last = points[-1]
    change = last - baseline
    return {
        "last": {"t": t(last_ts), "value": last},
        "change": {"abs": round(change, 2), "pct": round(change / baseline, 6) if baseline > 0 else None},
        "high": {"t": t(hi[0]), "value": hi[1]},
        "low": {"t": t(lo[0]), "value": lo[1]},
        "drawdown": worst,
    }


def build_payload(rng: HistoryRange, points: list[tuple[int, float]], dropped: dict[str, int], *,
                  account: str, fetched_at: datetime,
                  basis_gap: dict[str, Any] | None = None) -> dict[str, Any]:
    baseline_label = "Start of range"
    session: date | None = None
    if rng.key == "1D" and points:
        session = session_date(points[-1][0])
        earlier = [p for p in points if session_date(p[0]) < session]
        points = [p for p in points if session_date(p[0]) == session]
        if earlier:
            baseline = earlier[-1][1]
            baseline_label = "Prior close · " + session_date(earlier[-1][0]).strftime("%b %-d")
        else:
            baseline = points[0][1]
            baseline_label = "Session open"
    elif points:
        baseline = points[0][1]
    payload: dict[str, Any] = {
        "ok": True,
        "range": rng.key,
        "label": rng.label,
        "basis": "intraday" if rng.intraday else "daily",
        "timeframe": rng.timeframe,
        "account": account,
        "session": session.isoformat() if session else None,
        "points": [[chart_time(ts, intraday=rng.intraday), round(v, 2)] for ts, v in points],
        "dropped": dropped,
        "basis_gap": basis_gap,
        "fetched_at": fetched_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "baseline": None, "last": None, "change": None, "high": None, "low": None, "drawdown": None,
    }
    if points:
        payload["baseline"] = {"value": round(baseline, 2), "label": baseline_label}
        payload.update(summarize(points, baseline, intraday=rng.intraday))
    return payload


def basis_gap(daily: list[tuple[int, float]], intraday: list[tuple[int, float]]) -> dict[str, Any] | None:
    """The latest session present in both series: end-of-day equity vs last intraday mark."""
    eod = last_mark_by_session(daily)
    marks = last_mark_by_session(intraday)
    common = sorted(set(eod) & set(marks))
    if not common:
        return None
    day = common[-1]
    return {"session": day.isoformat(), "daily": eod[day], "intraday": marks[day],
            "diff": round(eod[day] - marks[day], 2)}


class AccountHistory:
    """Cached, read-only portfolio history. ``fetch`` performs one GET with the given query."""

    def __init__(self, fetch: Fetch, *, account: str,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._fetch = fetch
        self.account = account
        self._now = now
        self._clock = clock
        self._cache: dict[str, tuple[float, Mapping[str, Any]]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env_file: str = ".env") -> "AccountHistory":
        from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

        client = AlpacaOptionsClient(env_file=env_file)
        base = client._trading_base
        url = base + PORTFOLIO_HISTORY_PATH
        account = "paper" if "paper-api." in base else "live"
        # The client has no portfolio-history method; its _request adds retries and
        # strips the API keys from any error text.
        return cls(lambda params: client._request("GET", url, params=dict(params)), account=account)

    def _params(self, rng: HistoryRange) -> dict[str, str]:
        params = {"timeframe": rng.timeframe}
        if rng.intraday:
            params["intraday_reporting"] = "market_hours"
        if rng.period is not None:
            params["period"] = rng.period
        else:
            now = self._now()
            params["start"] = datetime(now.astimezone(ET).year, 1, 1, tzinfo=ET).isoformat()
            params["end"] = now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return params

    def _raw(self, rng: HistoryRange) -> Mapping[str, Any]:
        with self._lock:
            hit = self._cache.get(rng.key)
            if hit is not None and hit[0] > self._clock():
                return hit[1]
            raw = self._fetch(self._params(rng))
            if not isinstance(raw, Mapping):
                raise ValueError(f"portfolio history returned {type(raw).__name__}, expected an object")
            self._cache[rng.key] = (self._clock() + rng.ttl_seconds, raw)
            return raw

    def history(self, range_key: str) -> dict[str, Any]:
        rng = RANGES.get(str(range_key or DEFAULT_RANGE).upper())
        if rng is None:
            raise KeyError(f"unknown range {range_key!r}; expected one of {', '.join(RANGES)}")
        points, dropped = parse_points(self._raw(rng))
        gap = None
        if not rng.intraday and points:
            try:  # context for the caption only: the daily series stands without it
                gap = basis_gap(points, parse_points(self._raw(_GAP_SOURCE))[0])
            except Exception as exc:  # noqa: BLE001
                logger.warning("account history: basis gap unavailable: %s", exc)
        return build_payload(rng, points, dropped, account=self.account, fetched_at=self._now(),
                             basis_gap=gap)
