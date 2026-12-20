"""Replay a frozen entry batch whose capital and reservations were observed."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import pandas as pd

from core.decision_state_archive import write_immutable

from scripts.decision_state.watch_events import fingerprint, timestamp


def money(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("amount must be known") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError("amount must be finite and nonnegative")
    return amount


def capture_batch(*, observations, plans, observation_started, cutoff, stock_power, option_power,
                  positions, open_orders, ownership, risk_limits, slots):
    """Build a content-addressed reference to observed pre-order inputs.

    Powers are broker-reported residuals. Open-order reservations document what
    is already reflected in those fields. Observations must share the batch
    cutoff and include source times. No forward fill across runs.
    """
    cutoff, started = timestamp(cutoff), timestamp(observation_started)
    required = {"account", "portfolio", "open_orders", "ownership", "risk"}
    if not required <= observations.keys() or any(
        not started <= timestamp(record["observed_at"]) <= cutoff or not record["source_id"]
        for record in observations.values()
    ):
        raise ValueError("missing or future capacity observation")
    if any(value is None for value in (positions, open_orders, ownership, risk_limits, slots)):
        raise ValueError("missing capacity observation")
    if not isinstance(slots, int) or slots < 0:
        raise ValueError("invalid residual slot count")
    for order in open_orders:
        if not order["id"] or not order["security"]:
            raise ValueError("missing open-order identity or security")
        money(order["reserved"])
    stock_power, option_power = money(stock_power), money(option_power)

    ids = set()
    for plan in plans:
        if (plan["id"] in ids or plan["route"] not in {"equity", "option"}
                or not money(plan["cost"]) or timestamp(plan["available_at"]) > cutoff
                or not plan["decision_id"] or not isinstance(plan["eligible"], bool)):
            raise ValueError("invalid, duplicate or late plan")
        money(plan["priority"])
        ids.add(plan["id"])
    record = dict(observations=observations, plans=plans, observation_started=started,
                  cutoff=cutoff, positions=positions,
                  open_orders=open_orders, ownership=ownership, risk_limits=risk_limits,
                  stock_power=stock_power, option_power=option_power, slots=slots)
    return {**record, "snapshot_id": fingerprint(record)}


def allocate(batch, *, priority=False):
    """Allocate a simultaneous batch after the unchanged per-plan gates.

    Conservative shared-dollar constraint. Each option consumes total power as
    well as options power. Unused slots remain idle. The simulator requires
    observed baseline parity before reporting displaced historical entries.
    """
    stock, options = batch["stock_power"], batch["option_power"]
    slots = batch["slots"]
    held = set(batch["positions"]) | set(batch["ownership"])
    held.update(order["security"] for order in batch["open_orders"])
    plans = batch["plans"]
    if priority:
        # Stable ties preserve arrival order. Smaller priority is preferred.
        plans = sorted(plans, key=lambda p: money(p["priority"]))
    accepted = []
    for plan in plans:
        option = plan["route"] == "option"
        cost = money(plan["cost"])
        ticker = plan["security"]
        if (not plan["eligible"] or ticker in held or not slots or cost > stock
                or (option and cost > options)):
            continue
        accepted.append(plan["id"])
        held.add(ticker)
        slots -= 1
        stock -= cost
        if option:
            options -= cost
    return accepted


def compare(batch, accepted_in_order):
    baseline = allocate(batch)
    if baseline != accepted_in_order:
        return {"status": "baseline_mismatch", "baseline": baseline}
    alternative = allocate(batch, priority=True)
    return {"status": "matched", "baseline": baseline, "priority": alternative,
            "displaced": [p for p in baseline if p not in alternative],
            "added": [p for p in alternative if p not in baseline]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.batch.read_text())
    snapshot = capture_batch(**data["snapshot"])
    result = compare(snapshot, data["accepted_in_order"])
    artifact = json.dumps({"snapshot": snapshot, "comparison": result}, default=str, sort_keys=True)
    write_immutable(pd.DataFrame({"payload_json": [artifact]}),
                    args.out / f"{snapshot['snapshot_id']}.parquet")
    print(result)
