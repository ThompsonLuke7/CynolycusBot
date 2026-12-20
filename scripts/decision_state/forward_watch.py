"""Publish an immutable daily shadow watch from completed swing decisions."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from core.calendar import is_trading_day, prev_trading_day, session_close_time
from core.decision_state_archive import write_immutable
from scripts.decision_state.coordination_replay import join_lineage, lineage, transitions
from scripts.decision_state.swing_watch import ET, frames
from scripts.decision_state.watch_events import EVENT_ROOT, load_events

ROOT = Path("Data/research/swing_watch_forward")


def publish(day, *, now, output=ROOT, event_root=EVENT_ROOT):
    if not is_trading_day(day) or now < pd.Timestamp.combine(day, session_close_time(day)).tz_localize(ET):
        raise ValueError("the requested regular session has not closed")
    destination = output / f"{day.isoformat()}.parquet"
    if destination.exists():
        print(f"Shadow watch already recorded for {day}")
        return None
    start = day
    for _ in range(4):
        start = prev_trading_day(start)
    history = list(frames(day.isoformat(), start=start.isoformat()))
    if not history:
        print(f"No archived decisions through {day}")
        return None
    frame = pd.concat(history, ignore_index=True).sort_values("decision_ts", kind="stable")
    evidence = load_events(event_root) if event_root.is_dir() else None
    recorded = transitions(frame, evidence)
    _, orders, plans, exits = lineage(now)
    with_lineage = join_lineage(recorded, orders, plans, exits, now)
    session = with_lineage[with_lineage.endpoint.dt.date.eq(day)].copy()
    if session.empty:
        print(f"No archived decisions for {day}")
        return None
    session["recorded_at"] = now
    write_immutable(session.reset_index(drop=True), destination)
    print(f"{day} shadow watch: {len(session)} rows, {session.run_id.nunique()} runs, "
          f"{session.proposal_id.notna().sum()} proposals, {session.exits_n.sum()} linked exits")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=date.fromisoformat)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    now = pd.Timestamp.now(tz=ET)
    day = args.day or now.date()
    if args.day is None:
        while not is_trading_day(day) or (day == now.date() and now.time() < session_close_time(day)):
            day = prev_trading_day(day)
    publish(day, now=now, output=args.out)
