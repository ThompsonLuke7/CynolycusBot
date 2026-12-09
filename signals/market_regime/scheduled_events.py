"""Scheduled US macro events for the current session: what every module can know in advance.

WHY. research/day_type_2026-12-08 (X7, 2016-2026, FRED release dates + the FOMC list) measured which scheduled
days move more after 10:00 ET. Average rest-of-day net move from 10:00, in ATR20, against 0.405 on days with no
listed event:

    FOMC 0.589 | PCE 0.495 | GDP 0.484 | jobs report 0.464 | PPI 0.460
    retail sales 0.414 | CPI 0.399 | JOLTS 0.365        (CPI's move is mostly in the 08:30 premarket gap)

On FOMC days the 09:30-14:00 range is quieter (0.53 vs 0.76 ATR) and the range after 14:00 is 1.08 vs 0.45 ATR,
with no predictable direction. So the useful fact is SIZE AND TIMING: a big scheduled move is coming at a known
minute. This module publishes facts only; what to do about them is each module's policy.

Tiers (from the numbers above, fixed 2026-12-08):
    big       FOMC rate decision / statement / projections / press conference
    elevated  PCE (personal income/spending), GDP, jobs report (payrolls/unemployment), PPI
    listed    every other high-importance event (CPI, retail sales, JOLTS, ISM, sentiment, housing,
              Fed chair speeches, FOMC minutes ...)

Sources: the TradingView economic calendar (``signals.news.main --stage economic-calendar``, refreshed nightly,
high-importance US rows) and, as a fallback that never goes stale, the hard-coded FOMC statement days in
``intraday_state.fomc_statement_days`` (statement at 14:00 ET). Read-only; no network.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CALENDAR_PATH = REPO_ROOT / "signals" / "news" / "data" / "processed" / "economic_calendar_tradingview.parquet"
ET = ZoneInfo("America/New_York")
FOMC_STATEMENT = time(14, 0)

_TIERS: tuple[tuple[str, str, str], ...] = (
    ("big", "FOMC", r"fed interest rate decision|^interest rate$|fomc economic projections|fed press conference"),
    ("elevated", "PCE", r"\bpce\b|personal income|personal spending"),
    ("elevated", "GDP", r"\bgdp\b"),
    ("elevated", "jobs report", r"non farm payrolls(?! annual)|unemployment rate"),
    ("elevated", "PPI", r"\bppi\b"),
)


@dataclass(frozen=True)
class ScheduledEvent:
    at: datetime          # ET
    name: str
    group: str            # FOMC, PCE, GDP, jobs report, PPI, or the event name
    tier: str             # big | elevated | listed


@dataclass(frozen=True)
class EventContext:
    session: date
    events: tuple[ScheduledEvent, ...]
    next_event: ScheduledEvent | None
    minutes_to_next: float | None
    next_big_or_elevated: ScheduledEvent | None
    minutes_to_next_big_or_elevated: float | None
    after_big_event: bool               # a big-tier event already happened today
    calendar_covers_session: bool       # False: only the FOMC fallback is known for this date

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("events",):
            d[k] = [{**e, "at": e["at"].isoformat()} for e in d[k]]
        for k in ("next_event", "next_big_or_elevated"):
            if d[k]:
                d[k] = {**d[k], "at": d[k]["at"].isoformat()}
        d["session"] = self.session.isoformat()
        return d


def classify(name: str) -> tuple[str, str]:
    low = name.strip().lower()
    for tier, group, rx in _TIERS:
        if re.search(rx, low):
            return tier, group
    return "listed", name.strip()


@lru_cache(maxsize=4)
def _calendar(path: str, mtime: float) -> pd.DataFrame:
    c = pd.read_parquet(path)
    c = c[(c["country"].astype(str) == "US") & (c["importance"].astype(str) == "1")].copy()
    c["at"] = pd.to_datetime(c["event_date"], utc=True).dt.tz_convert(ET)
    return c[["at", "event"]].drop_duplicates()


def _load(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return _calendar(str(path), path.stat().st_mtime)


def events_for(session: date, *, path: Path = CALENDAR_PATH) -> tuple[list[ScheduledEvent], bool]:
    """(events on the session in time order, whether the calendar file covers that date)."""
    from signals.market_regime.intraday_state import fomc_statement_days

    cal = _load(path)
    out: list[ScheduledEvent] = []
    covers = False
    if cal is not None and len(cal):
        covers = cal["at"].min().date() <= session <= cal["at"].max().date()
        for r in cal[cal["at"].dt.date == session].itertuples():
            tier, group = classify(r.event)
            out.append(ScheduledEvent(at=r.at.to_pydatetime(), name=r.event, group=group, tier=tier))
    if pd.Timestamp(session) in fomc_statement_days() and not any(e.group == "FOMC" for e in out):
        out.append(ScheduledEvent(at=datetime.combine(session, FOMC_STATEMENT, tzinfo=ET),
                                  name="FOMC statement (fallback list)", group="FOMC", tier="big"))
    return sorted(out, key=lambda e: e.at), covers


def event_context(decision_time: datetime, *, path: Path = CALENDAR_PATH) -> EventContext:
    """Scheduled events for the decision's ET session, relative to the decision time (must be tz-aware)."""
    if decision_time.tzinfo is None:
        raise ValueError("decision_time must be timezone-aware")
    now = decision_time.astimezone(ET)
    events, covers = events_for(now.date(), path=path)
    ahead = [e for e in events if e.at > now]
    ahead_big = [e for e in ahead if e.tier in ("big", "elevated")]

    def mins(e: ScheduledEvent | None) -> float | None:
        return None if e is None else (e.at - now).total_seconds() / 60.0

    nxt = ahead[0] if ahead else None
    nxt_big = ahead_big[0] if ahead_big else None
    return EventContext(
        session=now.date(), events=tuple(events), next_event=nxt, minutes_to_next=mins(nxt),
        next_big_or_elevated=nxt_big, minutes_to_next_big_or_elevated=mins(nxt_big),
        after_big_event=any(e.tier == "big" and e.at <= now for e in events),
        calendar_covers_session=covers,
    )


if __name__ == "__main__":  # python -m signals.market_regime.scheduled_events [YYYY-MM-DD HH:MM]
    import json
    import sys

    when = datetime.now(tz=ET) if len(sys.argv) < 2 else datetime.fromisoformat(" ".join(sys.argv[1:])).replace(tzinfo=ET)
    print(json.dumps(event_context(when).as_dict(), indent=2))
