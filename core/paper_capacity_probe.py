"""Record capacity observations already made by a paper swing decision."""
from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

SLEEVES = {"momentum_expansion", "multi_ticker_swing_htf", "meta_ranker"}
BUFFER: ContextVar[dict | None] = ContextVar("paper_capacity_probe", default=None)
FIELDS = {
    "account": ("buying_power", "options_buying_power", "cash"),
    "positions": ("symbol", "qty", "asset_class"),
    "open_orders": ("id", "symbol", "qty", "filled_qty", "limit_price", "side", "status"),
}


def _paper_buffer(client):
    if str(getattr(client, "_trading_base", "")) == "https://paper-api.alpaca.markets":
        return BUFFER.get()
    return None


def observe(client, kind, response):
    """Copy the reported values. A missing field or read stays unknown."""
    buffer = _paper_buffer(client)
    if buffer is None:
        return
    fields = FIELDS[kind]
    if kind == "account" and isinstance(response, Mapping):
        values = {field: response.get(field) for field in fields}
    elif kind != "account" and isinstance(response, list) and all(isinstance(v, Mapping) for v in response):
        values = [{field: row.get(field) for field in fields} for row in response]
    else:
        return
    buffer["reads"].append({
        "kind": kind, "observed_at": datetime.now(timezone.utc).isoformat(), "values": values,
    })


def record_risk(*, managed, target_notional):
    buffer = BUFFER.get()
    if buffer is not None:
        buffer["module_ownership"] = sorted(managed)
        buffer["target_notional"] = target_notional


def order_request(client, payload):
    buffer = _paper_buffer(client)
    if buffer is not None:
        buffer["requests"].append({
            "observed_at": datetime.now(timezone.utc).isoformat(),
            **{field: payload.get(field) for field in ("symbol", "side", "qty", "limit_price")},
        })


def option_budget(client, *, symbol, available, cost):
    buffer = _paper_buffer(client)
    if buffer is not None:
        records = buffer.setdefault("local_option_budget", [])
        records.append({
            "observed_at": datetime.now(timezone.utc).isoformat(), "symbol": symbol,
            "remaining_before": available, "cost_basis": cost, "passes": cost <= available,
        })


def plan_observation(payload):
    buffer = BUFFER.get()
    if buffer is None or payload.get("submit") is not True or not buffer["reads"]:
        return None
    buys = [row for row in payload.get("planned", []) if row["side"] == "buy"]
    if not buys:
        return None
    # Option premiums from the existing execution audit, when present. Equity
    # reference prices are estimates because the paper plans use market orders.
    audits = payload.get("order_audits") or {}
    plans = []
    for row in buys:
        symbol = row["symbol"]
        entry = audits.get(symbol) or {}
        option = row["route"] == "option"
        unit = entry.get("limit_price") if option else entry.get("reference_price")
        cost = float(unit) * float(row["qty"]) * (100 if option else 1) if unit else None
        plans.append({"symbol": symbol, "side": row["side"], "qty": row["qty"],
                      "route": row["route"], "observed_unit_price": unit,
                      "estimated_plan_cost": cost,
                      "price_basis": "option_limit" if option else "equity_reference"})
    return {**buffer, "proposed_entries": plans, "reservations_observed": False}


def pending_open_observation(client, *, root, module, plan, decision_id, disposition):
    """Record one outcome from a flush under the original decision identity."""
    if module not in SLEEVES or not decision_id:
        return
    if str(getattr(client, "_trading_base", "")) != "https://paper-api.alpaca.markets":
        return
    from core.live_signal_audit import append_jsonl

    buffer = BUFFER.get() or {}
    unit = plan.get("limit") if plan.get("route") == "option" else plan.get("ref_price")
    append_jsonl(Path(root) / module / "pending_open_audit.jsonl", {
        "event": "pending_open_entry",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "decision_run_id": decision_id,
        "flush_run_id": buffer.get("decision_id"),
        "ticker": plan.get("ticker"),
        "symbol": plan.get("order_symbol"),
        "planned_qty": plan.get("qty"),
        "route_action": plan.get("route"),
        "observed_unit_price": unit,
        "disposition": disposition,
        "paper_capacity_observation": {**buffer, "reservations_observed": False},
    })
