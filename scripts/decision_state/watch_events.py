"""Point-in-time advisory events. Inputs and outputs are local research records."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd

from core.calendar import is_trading_day, session_close_time
from core.decision_state_archive import write_immutable
from scripts.decision_state.swing_watch import ET
from signals.group_state.watch_evidence import stories

EVENT_ROOT = Path("Data/research/swing_watch_events")


def timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("an observed, timezone-aware timestamp is required")
    return stamp.tz_convert("UTC")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class Event:
    event_id: str
    revision: int
    source: str
    kind: str
    security: str | None
    group: str | None
    members: tuple[str, ...]
    membership_at: pd.Timestamp | None
    occurred: pd.Timestamp
    received: pd.Timestamp
    scored: pd.Timestamp
    visible: pd.Timestamp
    expires: pd.Timestamp
    input_hash: str

    def __post_init__(self):
        for name in ("occurred", "received", "scored", "visible", "expires"):
            object.__setattr__(self, name, timestamp(getattr(self, name)))
        if not self.event_id or not self.source or self.revision < 0 or not self.input_hash:
            raise ValueError("event identity is incomplete")
        if self.kind not in {"story", "group", "completed_bar", "flow", "vwap_hold"}:
            raise ValueError("only external facts can trigger a review")
        if not self.occurred <= self.received <= self.scored <= self.visible:
            raise ValueError("event clocks are out of order")
        if self.expires <= self.occurred:
            raise ValueError("invalid expiry")
        if bool(self.security) == bool(self.group):
            raise ValueError("provide one security or one group")
        if self.security and (self.members or self.membership_at is not None):
            raise ValueError("security event cannot carry group membership")
        if self.group:
            object.__setattr__(self, "members", tuple(self.members))
            object.__setattr__(self, "membership_at", timestamp(self.membership_at))
            if not self.members or self.membership_at > self.visible:
                raise ValueError("group requires dated, available membership")

    @property
    def key(self):
        return (self.source, self.event_id)


def recheck(events, *, prior, security, module, model_hash, run_id, cutoff, bar_end):
    """One research proposal per completed, in-session decision with a fresh fact."""
    cutoff, bar_end = timestamp(cutoff), timestamp(bar_end)
    end = bar_end.tz_convert(ET)
    day = end.date()
    if not is_trading_day(day) or end.time() > session_close_time(day) or bar_end > cutoff:
        raise ValueError("anchor is not a completed session bar")
    if (not prior or prior["model"] != model_hash or prior["through"] < day
            or cutoff < prior["last"] or cutoff.tz_convert(ET).date() != day):
        return None

    latest = {}
    revisions = {}
    for event in events:
        if event.visible > cutoff:
            continue
        identity = (event.key, event.revision)
        if identity in revisions and revisions[identity] != event:
            raise ValueError(f"conflicting immutable revision {identity}")
        revisions[identity] = event
        existing = latest.get(event.key)
        if existing is None or event.revision > existing.revision:
            latest[event.key] = event

    updates = [
        event for event in latest.values()
        if prior["last"] < event.visible <= cutoff < event.expires
        and (event.security == security or security in event.members)
    ]
    if not updates:
        return None
    return {
        "proposal_id": fingerprint([module, run_id, security, model_hash]),
        "evidence": sorted((e.source, e.event_id, e.revision, e.input_hash) for e in updates),
        "first_visible": min(e.visible for e in updates),
        "cutoff": cutoff,
    }


def load_events(directory):
    """An immutable first receipt per source, event ID and revision."""
    events = {}
    for path in sorted(directory.glob("*.parquet")):
        for value in pd.read_parquet(path).payload_json:
            event = Event(**json.loads(value))
            key = (event.key, event.revision)
            existing = events.get(key)
            if existing and existing.input_hash != event.input_hash:
                raise ValueError(f"event changed without a revision {key}")
            if existing is None or event.visible < existing.visible:
                events[key] = event
    return list(events.values())


def observe_news(ledger, directory):
    """Capture new stories after reading the published file. Legacy clocks stay unknown."""
    frame = pd.read_parquet(ledger)
    seen_at = pd.Timestamp.now(tz="UTC")
    if "received_at" not in frame:
        return 0
    observed = {(e.key, e.revision) for e in load_events(directory)}
    return publish_news(frame, directory, seen_at=seen_at, observed=observed)


def publish_news(frame, directory, *, seen_at, observed=()):
    """Journal freshly published rows using the time their source became visible."""
    fresh = stories(frame)
    eligible = fresh[fresh.received_at.notna() & fresh.published.gt(seen_at - pd.Timedelta(hours=24))]
    events = []
    for row in eligible.itertuples():
        if ((str(row.source), str(row.record_id)), 0) in observed:
            continue
        event = Event(
            event_id=str(row.record_id), revision=0, source=str(row.source), kind="story",
            security=row.ticker, group=None, members=(), membership_at=None,
            occurred=row.published, received=row.received_at, scored=row.ready, visible=seen_at,
            expires=row.published + pd.Timedelta(hours=24), input_hash=str(row.content_hash),
        )
        events.append(json.dumps(asdict(event), default=str))
    if events:
        write_immutable(pd.DataFrame({"payload_json": events}),
                        directory / f"{seen_at.value}_{fingerprint(events)}.parquet")
    return len(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("New observed stories", observe_news(args.ledger, args.out))
