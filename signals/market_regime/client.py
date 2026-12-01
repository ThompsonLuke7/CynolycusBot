"""Read-only market-state client: one way for every module to read the market regime.

WHY. Only Meta reads the regime today, and only through the nervous system's
policy engine (as a size multiplier).  SPY, the 30m swing, HTF, intraday
structure, dealer and momentum (direct path) cannot see it.  This client gives
every module the same read, without a database dependency: the state store has
been down for whole sessions (2026-10-09, 11-10, 11-20, 11-23), and a module
that needs Docker to know the regime would go blind with it.

What it reads (producer files, never the database):

* daily  ``Data/shared/market_regime/daily_regime.parquet``, classified by
  ``regime_vote.classify_row``: the same row and the same function the nightly
  job publishes to the nervous system, so the client and the governed path
  cannot disagree on a label.
* intraday  ``Data/shared/market_regime/intraday/YYYYMMDD.jsonl``, written every
  30 minutes by ``intraday_state.publish`` (range/volatility only; no direction).

Time correctness. Every read takes a ``decision_time`` and returns only rows
with ``available_at <= decision_time``.  Nothing is forward-filled: a missing
or old row is reported (``stale``/``age``), not hidden.  The client applies no
policy: sizing by regime is each module's decision (E2 vs E7-M showed the same
state calls for different responses in different modules).

    from signals.market_regime.client import read_market_state
    state = read_market_state()          # now
    state.daily.regime, state.daily.vote_count, state.intraday["SPY"].range_state

    python -m signals.market_regime.client            # print the current state as JSON
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from core.calendar import is_trading_day, prev_trading_day

from .config import DAILY_REGIME_PATH
from .intraday_state import INTRADAY_DIR, SYMBOLS, session_file
from .regime_vote import VOTE_VERSION, classify_row

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

# A 30-minute clock published ~16 minutes after its bar closes is at most ~46
# minutes old just before the next one lands.
INTRADAY_MAX_AGE = timedelta(minutes=50)

# Daily metrics worth surfacing next to the vote (all present in the producer table).
DAILY_METRICS = (
    "spy_rv20_raw", "spy_rv20_z", "breadth_z", "risk_appetite_z", "credit_risk_z",
    "liquidity_stress_z", "sector_dispersion_z", "spy_trend_state",
)


@dataclass(frozen=True)
class DailyRegime:
    session: date
    available_at: datetime
    regime: str
    vote_count: int | None
    bearish_votes: tuple[str, ...]
    missing_inputs: tuple[str, ...]
    metrics: dict[str, float]
    expected_session: date
    age_sessions: int
    version: str = VOTE_VERSION
    source: str = str(DAILY_REGIME_PATH)

    @property
    def stale(self) -> bool:
        return self.age_sessions > 0


@dataclass(frozen=True)
class IntradayState:
    symbol: str
    session: date
    clock_et: str
    as_of: datetime
    available_at: datetime
    range_state: str
    range_ratio: float | None
    forecast_rest_range_pct: float | None
    forecast_rest_range_atr: float | None
    flags: dict[str, bool]
    features: dict[str, float | None]
    quality_issues: tuple[str, ...]
    age: timedelta
    version: str

    @property
    def stale(self) -> bool:
        return self.age > INTRADAY_MAX_AGE


@dataclass(frozen=True)
class MarketStateView:
    decision_time: datetime
    daily: DailyRegime
    intraday: dict[str, IntradayState | None] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        def enc(v: Any) -> Any:
            if isinstance(v, (datetime, date)):
                return v.isoformat()
            if isinstance(v, timedelta):
                return v.total_seconds()
            if isinstance(v, dict):
                return {k: enc(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [enc(x) for x in v]
            return v

        out = enc(asdict(self))
        out["daily"]["stale"] = self.daily.stale
        for sym, st in self.intraday.items():
            if st is not None:
                out["intraday"][sym]["stale"] = st.stale
        return out


def _decision_time(decision_time: datetime | None) -> datetime:
    t = decision_time or datetime.now(UTC)
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("decision_time must be timezone-aware")
    return t.astimezone(UTC)


def expected_daily_session(decision_time: datetime) -> date:
    """The newest session a decision at ``decision_time`` should see: the last
    trading day strictly before the decision's ET date.  (A session's own row
    is written by the nightly job hours after its close, so it is not expected
    until the next day.)"""
    d = decision_time.astimezone(ET).date()
    return prev_trading_day(d)


def _trading_days_between(older: date, newer: date) -> int:
    """Trading days in (older, newer]."""
    n, d = 0, older
    while d < newer:
        d += timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_daily_regime(decision_time: datetime | None = None, *, path: Path = DAILY_REGIME_PATH) -> DailyRegime:
    t = _decision_time(decision_time)
    if not path.exists():
        raise FileNotFoundError(f"daily regime table missing: {path}")
    frame = pd.read_parquet(path)
    avail = pd.to_datetime(frame["available_at"], utc=True)
    usable = frame[avail <= pd.Timestamp(t)]
    if usable.empty:
        raise LookupError(f"no daily regime row available at {t.isoformat()}")
    row = usable.sort_values("date").iloc[-1].to_dict()
    vote = classify_row(row)
    session = pd.Timestamp(row["date"]).date()
    expected = expected_daily_session(t)
    return DailyRegime(
        session=session,
        available_at=pd.Timestamp(row["available_at"]).to_pydatetime().astimezone(UTC),
        regime=vote.regime.value,
        vote_count=vote.votes,
        bearish_votes=vote.bearish,
        missing_inputs=vote.missing,
        metrics={k: v for k in DAILY_METRICS if (v := _finite(row.get(k))) is not None},
        expected_session=expected,
        age_sessions=_trading_days_between(session, expected) if session < expected else 0,
        source=str(path),
    )


def _parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def read_intraday_state(
    symbol: str, decision_time: datetime | None = None, *, root: Path = INTRADAY_DIR
) -> IntradayState | None:
    """Newest same-session intraday row for ``symbol`` available at ``decision_time``.
    None before the first clock of the session is published (or on a closed day)."""
    t = _decision_time(decision_time)
    path = session_file(t.astimezone(ET).date(), root)
    if not path.exists():
        return None
    best: dict[str, Any] | None = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["symbol"] != symbol or _parse_ts(rec["available_at"]) > t:
            continue
        if best is None or rec["as_of"] > best["as_of"]:
            best = rec
    if best is None:
        return None
    as_of = _parse_ts(best["as_of"])
    return IntradayState(
        symbol=symbol,
        session=date.fromisoformat(best["session"]),
        clock_et=best["clock_et"],
        as_of=as_of,
        available_at=_parse_ts(best["available_at"]),
        range_state=best["range_state"],
        range_ratio=best.get("range_ratio"),
        forecast_rest_range_pct=best.get("forecast_rest_range_pct"),
        forecast_rest_range_atr=best.get("forecast_rest_range_atr"),
        flags=dict(best.get("flags", {})),
        features=dict(best.get("features", {})),
        quality_issues=tuple(best.get("quality_issues", ())),
        age=t - as_of,
        version=best["schema_version"],
    )


def read_market_state(
    decision_time: datetime | None = None,
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    daily_path: Path = DAILY_REGIME_PATH,
    intraday_root: Path = INTRADAY_DIR,
) -> MarketStateView:
    t = _decision_time(decision_time)
    return MarketStateView(
        decision_time=t,
        daily=read_daily_regime(t, path=daily_path),
        intraday={s: read_intraday_state(s, t, root=intraday_root) for s in symbols},
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Print the market state a decision would see.")
    p.add_argument("--at", help="decision time, ISO-8601 with offset (default: now)")
    args = p.parse_args(argv)
    t = datetime.fromisoformat(args.at) if args.at else None
    print(json.dumps(read_market_state(t).as_dict(), indent=2, sort_keys=True))
    return 0


__all__ = [
    "DailyRegime",
    "INTRADAY_MAX_AGE",
    "IntradayState",
    "MarketStateView",
    "expected_daily_session",
    "read_daily_regime",
    "read_intraday_state",
    "read_market_state",
]


if __name__ == "__main__":
    raise SystemExit(main())
