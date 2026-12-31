"""Realized P/L per module, computed from Alpaca's own account activities.

Alpaca is the only source of prices, quantities, dates and P/L. Our records answer one question:
which module placed an order. They are read in this order: the order registry, the module trade
ledgers, then ``historical_order_owners.json`` (orders from before the registry covered every
module; built once by ``recover_order_owners.py``).

Cost is the average cost of the whole account's holding in a symbol, as Alpaca reports it. A sale
with no owner on record belongs to the module(s) holding the symbol, split by quantity held.
An exercised option passes its cost to the shares it became.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OCC = re.compile(r"^([A-Z]+)\d*?(\d{6})([CP])\d{8}$")
RENAMED = {"PSKY": "SKYD"}  # same shares, renamed 2026-10
OWNER_ALIASES = {"spy_day_trader": "spy_daytrader"}
HISTORICAL_OWNERS = Path(__file__).with_name("historical_order_owners.json")
CASH_ONLY = {"FEE", "DIV", "WH", "JNLC"}
EPS = 1e-6


@dataclass
class Sale:
    day: date
    opened: date | None
    symbol: str
    module: str | None  # None: no record of who bought it
    order_id: str | None  # None: expiry or merger
    qty: float
    cost: float
    pnl: float


def symbol_of(activity: dict[str, Any]) -> str:
    raw = activity.get("symbol") or ""
    return RENAMED.get(raw, raw)


def multiplier(symbol: str) -> int:
    return 100 if OCC.match(symbol) else 1


def day_of(activity: dict[str, Any]) -> date:
    stamp = activity.get("transaction_time")
    if stamp:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(ET).date()
    return date.fromisoformat(activity["date"])


def in_order(activities: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Time order; settlement events carry only a date and follow that day's fills."""
    rank = {"OPEXC": 0, "OPTRD": 1}
    return sorted(activities, key=lambda a: (
        a.get("transaction_time") or a["date"] + "T23:59:58Z", rank.get(a["activity_type"], 2), a["id"]))


def fetch_activities(client: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    while True:
        params = {"page_size": 100, "direction": "asc", **({"page_token": out[-1]["id"]} if out else {})}
        page = client.get_account_activities(**params)
        out += page
        if len(page) < 100:
            return out


def cash_balance(activities: Iterable[dict[str, Any]]) -> float:
    """The cash the activities add up to; it must match the account's."""
    total = 0.0
    for a in activities:
        if a["activity_type"] == "FILL":
            value = float(a["qty"]) * float(a["price"]) * multiplier(a["symbol"])
            total += value if a["side"].startswith("sell") else -value
        else:
            total += float(a.get("net_amount") or 0)
    return total


def order_owners(ledger_root: Path, historical: Path = HISTORICAL_OWNERS) -> dict[str, str]:
    """order id -> module."""
    owners: dict[str, str] = {}

    def add(order_id: Any, module: str) -> None:
        if order_id:
            owners.setdefault(str(order_id), OWNER_ALIASES.get(module, module))

    for r in _rows(ledger_root / "broker_reconciliation" / "paper" / "order_registry.jsonl"):
        add(r.get("order_id"), r["module"])
    for path in sorted(ledger_root.glob("*/closed_trades.jsonl")):
        for r in _rows(path):
            for key in ("order_id", "entry_order_id"):
                add(r.get(key), r.get("module") or path.parent.name)
    if historical.exists():
        for order_id, (module, _evidence) in json.loads(historical.read_text())["orders"].items():
            add(order_id, module)
    return owners


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # trade_library reports damaged lines
        if isinstance(row, dict):
            yield row


class _Holding:
    def __init__(self) -> None:
        self.qty = 0.0
        self.cost = 0.0
        self.by_module: dict[str | None, float] = defaultdict(float)
        self.opened: dict[str | None, date] = {}

    def add(self, module: str | None, qty: float, cost: float, day: date) -> None:
        if self.by_module.get(module, 0) <= EPS:
            self.opened[module] = day
        self.qty += qty
        self.cost += cost
        self.by_module[module] += qty

    def split(self, module: str | None, qty: float) -> dict[str | None, float]:
        """Which modules a sale of ``qty`` belongs to."""
        if module is not None:
            return {module: qty}
        held = {m: q for m, q in self.by_module.items() if q > EPS}
        total = sum(held.values())
        return {m: qty * q / total for m, q in held.items()} if total else {None: qty}

    def remove(self, module: str | None, qty: float) -> tuple[float, date | None]:
        cost = self.cost * qty / self.qty
        self.qty -= qty
        self.cost -= cost
        opened = self.opened.get(module) or min(self.opened.values(), default=None)
        # A module can sell shares another one is recorded as holding: take the rest from the largest.
        while qty > EPS:
            if self.by_module.get(module, 0) <= EPS:
                module = max(self.by_module, key=self.by_module.get, default=None)
                if self.by_module.get(module, 0) <= EPS:
                    break
            take = min(qty, self.by_module[module])
            self.by_module[module] -= take
            qty -= take
        return cost, opened


def replay(activities: Iterable[dict[str, Any]], owners: dict[str, str]) -> tuple[list[Sale], dict[str, float]]:
    """Every sale, expiry and cash merger with its P/L, and the quantity still held per symbol."""
    book: dict[str, _Holding] = defaultdict(_Holding)
    fills: dict[tuple[str, str | None, date], Sale] = {}
    sales: list[Sale] = []
    exercised: dict[tuple[str, date], tuple[dict[str | None, float], float]] = {}
    activities = in_order(activities)
    merger_cash: dict[tuple[str, date], float] = defaultdict(float)
    for a in activities:
        if a["activity_type"] == "MA":
            merger_cash[symbol_of(a), day_of(a)] += float(a.get("net_amount") or 0)

    def close(symbol: str, qty: float, value: float, order_id: str | None, day: date) -> None:
        held = book[symbol]
        if held.qty < qty - 1e-4:
            raise ValueError(f"{symbol}: sold {qty} on {day} but only {held.qty} held")
        for module, part in held.split(owners.get(order_id or ""), qty).items():
            cost, opened = held.remove(module, part)
            pnl = value * part / qty - cost
            # An order's partial fills are one sale.
            sale = fills.get((order_id, module, day)) if order_id else None
            if sale:
                sale.qty, sale.cost, sale.pnl = sale.qty + part, sale.cost + cost, sale.pnl + pnl
                continue
            sale = Sale(day, opened, symbol, module, order_id, part, cost, pnl)
            sales.append(sale)
            if order_id:
                fills[order_id, module, day] = sale

    for a in activities:
        kind, symbol, day, qty = a["activity_type"], symbol_of(a), day_of(a), float(a.get("qty") or 0)
        held = book[symbol]
        if kind == "FILL":
            value = qty * float(a["price"]) * multiplier(symbol)
            if a["side"] == "buy":
                held.add(owners.get(a["order_id"]), qty, value, day)
            else:
                close(symbol, qty, value, a["order_id"], day)
        elif kind == "OPEXP":
            close(symbol, -qty, 0.0, None, day)
        elif kind == "OPEXC":
            parts, cost = held.split(None, -qty), 0.0
            for module, part in parts.items():
                cost += held.remove(module, part)[0]
            exercised[OCC.match(symbol).group(1), day] = (parts, cost)
        elif kind == "OPTRD":
            parts, cost = exercised.pop((symbol, day))
            total = sum(parts.values())
            for module, part in parts.items():
                held.add(module, qty * part / total, (qty * float(a["price"]) + cost) * part / total, day)
        elif kind == "MA":
            if qty:
                close(symbol, -qty, merger_cash[symbol, day], None, day)
        elif kind == "SPLIT":
            # Alpaca books a removal of the old quantity, then an addition of the new one.
            if qty > 0:
                ratio, held.qty = qty / held.qty, qty
                for module in held.by_module:
                    held.by_module[module] *= ratio
        elif kind == "SPIN":
            pass  # quantity is unchanged; small cost shifts are left in the parent
        elif kind not in CASH_ONLY:
            raise ValueError(f"account activity {kind} for {symbol} on {day} is not handled")
    return sales, {s: h.qty for s, h in book.items() if h.qty > 1e-4}
