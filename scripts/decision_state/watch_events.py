"""Point-in-time advisory events. Inputs and outputs are local research records."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import pandas as pd

from core.calendar import is_trading_day, session_close_time
from scripts.decision_state.swing_watch import ET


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
