"""Find which module placed old buy orders that no registry or ledger names. Read-only except for its output.

    PYTHONPATH=. .venv/bin/python -m scripts.public_site.recover_order_owners

Orders were not all registered until 2026-12, so this reads what the modules wrote at the time.
Evidence, strongest first:
* ``log``     a server log line that carries the order id and names the module
* ``plan``    the module's own order plan with the same symbol and quantity, submitted within 29 hours
* ``filled``  Intraday Structure's own "BUY <contract> ... filled" line that day, and no other module's plan
* ``symbol``  only one module's logger mentions that option contract on that day
* ``sales``   only one module is on record as selling that symbol in the next 60 days
* ``spy``     one-contract SPY options from before any other module traded SPY
* ``manual``  read by hand; see MANUAL
Orders with two candidate modules are left out.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

from scripts.public_site.broker_pnl import (HISTORICAL_OWNERS, OCC, RENAMED, _rows, day_of, fetch_activities,
                                            order_owners, symbol_of)
from UI.trade_library import LEDGER_ROOT

LOGS = LEDGER_ROOT.parents[1] / "logs" / "live_server"
MODULES = {"multi_ticker_swing", "multi_ticker_swing_htf", "intraday_structure", "spy_daytrader", "momentum_expansion",
           "meta_ranker", "dealer_ranker"}
UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
CONTRACT = re.compile(r"\b[A-Z]{1,6}\d{6}[CP]\d{8}\b")
FIRST_OTHER_SPY = date(2026, 9, 1)
# Two modules planned the DELL contract; only the HTF order got an id and its sale is in the HTF ledger.
# The three from 2026-09-03 are same-week, midday entries, the way only Intraday Structure traded.
MANUAL = {("DELL260918C00470000", "2026-09-02"): "multi_ticker_swing_htf",
          ("BMNR260904C00026000", "2026-09-03"): "intraday_structure",
          ("CRDO260904C00170000", "2026-09-03"): "intraday_structure",
          ("SPY260903P00765000", "2026-09-03"): "intraday_structure"}


def line_module(line: str) -> str | None:
    if m := re.search(r"\[core\.live_4h_exec\] (\w+) ", line):
        return m.group(1) if m.group(1) in MODULES else None
    if m := re.search(r"\[strategies\.(\w+)", line):
        return m.group(1) if m.group(1) in MODULES else None
    return None


def read_logs(first: date) -> tuple[dict, dict, dict]:
    by_id, by_symbol, filled = defaultdict(set), defaultdict(set), defaultdict(set)
    for path in sorted(LOGS.glob("server_*.log")):
        day = datetime.strptime(path.stem[7:15], "%Y%m%d").date()
        if day < first:
            continue
        with path.open(errors="replace") as fh:
            for line in fh:
                if module := line_module(line):
                    for order_id in UUID.findall(line):
                        by_id[order_id].add(module)
                    for symbol in CONTRACT.findall(line):
                        by_symbol[symbol, day].add(module)
                        if "intraday execution: BUY" in line:
                            filled[symbol, day].add(module)
    return by_id, by_symbol, filled


def read_plans() -> dict[tuple[str, float], list[tuple[datetime, str]]]:
    plans = defaultdict(list)
    for path in LEDGER_ROOT.glob("*/live_signal_audit.jsonl"):
        for row in _rows(path):
            if row.get("event") != "order_plan":
                continue
            at = datetime.fromisoformat(str(row.get("ts") or row["bar"]).replace("Z", "+00:00"))
            for order in row.get("plan") or []:
                if order.get("side") == "buy":
                    symbol = RENAMED.get(order["symbol"], order["symbol"])
                    plans[symbol, float(order["qty"])].append((at, path.parent.name))
    return plans


def main() -> None:
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

    client = AlpacaOptionsClient(env_file=".env")
    fills = [a for a in fetch_activities(client) if a["activity_type"] == "FILL"]
    known = order_owners(LEDGER_ROOT, historical=LEDGER_ROOT / "absent")
    buys, qty = {}, defaultdict(float)
    sellers = defaultdict(list)
    for a in fills:
        if a["side"] == "buy":
            buys.setdefault(a["order_id"], a)
            qty[a["order_id"]] += float(a["qty"])
        elif a["order_id"] in known:
            sellers[symbol_of(a)].append((day_of(a), known[a["order_id"]]))
    by_id, by_symbol, filled = read_logs(min(day_of(a) for a in fills))
    plans = read_plans()

    def candidates(order_id: str, a: dict) -> tuple[str, set[str]]:
        symbol, day = symbol_of(a), day_of(a)
        at = datetime.fromisoformat(a["transaction_time"].replace("Z", "+00:00"))
        planned = {m for t, m in plans[symbol, qty[order_id]] if timedelta(minutes=-2) <= at - t <= timedelta(hours=29)}
        sold = {m for d, m in sellers[symbol] if day <= d <= day + timedelta(days=60)}
        one_spy = symbol.startswith("SPY2") and qty[order_id] == 1 and day < FIRST_OTHER_SPY
        manual = MANUAL.get((symbol, day.isoformat()))
        for evidence, found in (("manual", {manual} if manual else set()), ("log", by_id.get(order_id, set())),
                                ("plan", planned), ("filled", filled.get((symbol, day), set())),
                                ("symbol", by_symbol.get((symbol, day), set())),
                                ("sales", sold), ("spy", {"spy_daytrader"} if one_spy else set())):
            if len(found) == 1:
                return evidence, found
        return "none", set()

    check, orders, missing = Counter(), {}, []
    for order_id, a in buys.items():
        evidence, found = candidates(order_id, a)
        if order_id in known:
            check[evidence, "none" if not found else "right" if found == {known[order_id]} else "wrong"] += 1
        elif found:
            orders[order_id] = [next(iter(found)), evidence]
        else:
            missing.append((day_of(a).isoformat(), symbol_of(a), qty[order_id]))
    HISTORICAL_OWNERS.write_text(json.dumps(
        {"about": "Buy orders with no registry or ledger entry -> [module, evidence]. See recover_order_owners.py.",
         "orders": dict(sorted(orders.items()))}, indent=0) + "\n")
    print("against orders whose module is on record:", *sorted(check.items()), sep="\n  ")
    print("recovered", len(orders), Counter(e for _, e in orders.values()))
    print("no single candidate", len(missing), missing)


if __name__ == "__main__":
    main()
