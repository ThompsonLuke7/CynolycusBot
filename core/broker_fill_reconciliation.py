"""Account-wide, broker-authoritative fill journal and reconciliation gate.

Strategy ledgers are useful projections, but they are not execution evidence.
This module keeps the broker's immutable ``FILL`` activities separately and
certifies that each has an owner and that every registered exit is represented
in its module ledger.  A failed certificate is deliberately a reporting stop,
not a best-effort warning.
"""
from __future__ import annotations

import json
import logging
import math
import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from core.live_state import append_once, save_state
from core.paper_capacity_probe import BUFFER as CAPACITY_BUFFER, SLEEVES as CAPACITY_SLEEVES

logger = logging.getLogger(__name__)

DEFAULT_ROOT = "Data/inference"

# The decision an order belongs to: a correlation id, like a request id in a log.
# It only labels records; nothing reads it to decide anything. A ContextVar so a
# scope opened on one server thread (SPY's bar handler) never labels another
# thread's orders (the 30m swing or intraday structure).
_DECISION: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "order_decision", default=(None, None))


@contextmanager
def decision_scope(decision_id: str | None, *, module: str | None = None) -> Iterator[None]:
    """Label every order submitted inside this block with the decision behind it.

    ``decision_id`` is the decision-state ``run_id`` for the 4H modules, SPY and
    the 30m swing, and the ``setup_id`` for intraday structure. Ownership
    registrations and rejection records made inside the block carry it, which is
    what joins an archived decision to its orders, fills and refusals by id rather
    than by module + symbol + time. ``module`` names the owner for rejections from
    a client built without ``owner=`` (the 4H runners). ``None`` means unknown;
    an inner scope never inherits the outer id, because a wrong link is worse
    than a missing one.
    """
    token = _DECISION.set((str(decision_id) if decision_id else None, module or None))
    capture = {"decision_id": str(decision_id), "reads": [], "requests": []} \
        if decision_id and module in CAPACITY_SLEEVES else None
    capacity_token = CAPACITY_BUFFER.set(capture)
    try:
        yield
    finally:
        CAPACITY_BUFFER.reset(capacity_token)
        _DECISION.reset(token)


def current_decision() -> tuple[str | None, str | None]:
    """``(decision_id, module)`` of the innermost open ``decision_scope``."""
    return _DECISION.get()


#: How long an unattributed fill keeps failing the certificate after it leaves the fetch window.
UNATTRIBUTED_CARRY_DAYS = 30


def _n(value: Any) -> float | None:
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _root(root: str | Path | None, account_label: str) -> Path:
    return Path(root or DEFAULT_ROOT) / "broker_reconciliation" / str(account_label)


def account_label_for_client(client: Any) -> str:
    """Derive the account partition from Alpaca's configured trading endpoint."""
    endpoint = str(getattr(client, "_trading_base", "")).lower()
    return "paper" if "paper-api" in endpoint else "live"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def register_order_ownership(*, order_id: str | None, module: str, symbol: str,
                             side: str, qty: float, route: str,
                             entry_avg_price: float | None = None,
                             reason: str | None = None, account_label: str = "paper",
                             root: str | Path | None = None,
                             client_order_id: str | None = None,
                             ledger: str | None = None,
                             decision_id: str | None = None,
                             submitted_at: str | None = None) -> bool:
    """Durably register an accepted order before its module state can be lost.

    The order id is the global identity.  Conflicting duplicate registrations
    are retained as evidence and surfaced by the certificate rather than being
    silently reassigned.

    ``ledger="none"`` marks an owner without an ``exit_fills.jsonl`` ledger (the
    SPY day trader and 30m swing keep their own books): the certificate attributes
    its fills but does not compare them with a ledger it does not write.

    ``decision_id`` defaults to the open ``decision_scope``; it is omitted from
    the record when unknown.
    """
    oid = str(order_id or "").strip()
    if not oid or oid == "?":
        return False
    record = {
        "recorded_at": _now(), "order_id": oid, "module": str(module),
        "symbol": str(symbol), "side": str(side).lower(), "qty": float(qty),
        "route": str(route), "entry_avg_price": _n(entry_avg_price),
        "reason": reason,
    }
    if client_order_id:
        record["client_order_id"] = str(client_order_id)
    if submitted_at:
        record["submitted_at"] = str(submitted_at)
    if ledger:
        record["ledger"] = str(ledger)
    did = decision_id if decision_id is not None else current_decision()[0]
    if did:
        record["decision_id"] = str(did)
    return append_once(_root(root, account_label) / "order_registry.jsonl", record,
                       identity=f"order:{oid}")


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def rejection_reason(error: BaseException) -> dict:
    """What the broker (or our own entry gate) said when it refused an order.

    ``AlpacaOptionsClient._request`` folds Alpaca's response body into the
    raised ``HTTPError`` ("Forbidden: {"code": 40310000, "message": ...}"), and
    the trading-controls gate raises the same shape with its own code. Returns
    ``outcome`` ("rejected" for a 4xx, where nothing exists at the broker;
    "error" for a 5xx, a timeout or anything else, where the order may still
    have landed), ``http_status``, ``code``, ``message`` and ``detail`` (the
    body's other fields, e.g. Alpaca's ``cost_basis`` and ``options_buying_power``
    on a buying-power refusal).
    """
    status = getattr(error, "code", None)
    status = status if isinstance(status, int) else None
    text = str(getattr(error, "reason", None) or getattr(error, "msg", None) or error or "")
    code: Any = None
    detail: dict | None = None
    message = text
    match = _JSON_OBJECT.search(text)
    if match:
        try:
            body = json.loads(match.group(0))
        except (TypeError, ValueError):
            body = None
        if isinstance(body, dict):
            code = body.get("code")
            message = str(body.get("message") or text)
            detail = {str(k): v for k, v in body.items() if k not in ("code", "message")} or None
    if status is None and not match:
        message = f"{type(error).__name__}: {text}" if text else type(error).__name__
    return {
        "outcome": "rejected" if status is not None and 400 <= status < 500 else "error",
        "http_status": status,
        "code": None if code is None else str(code),
        "message": message.strip()[:300],
        "detail": detail,
    }


def rejection_summary(error: BaseException) -> str:
    """One short line for a disposition: ``403 insufficient options buying power``."""
    why = rejection_reason(error)
    if why["http_status"] is None:
        return why["message"][:160].strip()  # already "<ErrorType>: <text>"
    return f"{why['http_status']} {why['message']}"[:160].strip()


def register_order_rejection(*, symbol: str, side: str, qty: Any, route: str, error: BaseException,
                             module: str | None = None, reason: str | None = None,
                             decision_id: str | None = None, account_label: str = "paper",
                             root: str | Path | None = None) -> dict | None:
    """Append one refused or failed order submission, with the broker's reason.

    Nothing reached the broker's book for a ``rejected`` row, so there is no
    order id; each row gets its own ``rejection_id``. Module and decision come
    from the arguments, else the open ``decision_scope``. Never raises: it is
    called while the original error is being handled, and must not replace it.
    """
    try:
        scope_id, scope_module = current_decision()
        record = {
            "recorded_at": _now(), "rejection_id": uuid.uuid4().hex,
            "module": str(module or scope_module or "unknown"),
            "symbol": str(symbol), "side": str(side).lower(), "qty": _n(qty),
            "route": str(route), "reason": reason, "error_type": type(error).__name__,
            **rejection_reason(error),
        }
        did = decision_id if decision_id is not None else scope_id
        if did:
            record["decision_id"] = str(did)
        append_once(_root(root, account_label) / "order_rejections.jsonl", record,
                    identity=f"rejection:{record['rejection_id']}")
        return record
    except Exception as exc:  # noqa: BLE001 - bookkeeping must not mask the order error
        logger.warning("order rejection for %s %s %s not recorded: %s", side, qty, symbol, exc)
        return None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def ingest_fills(client, *, account_label: str = "paper", root: str | Path | None = None,
                 after: str | None = None, until: str | None = None,
                 max_pages: int = 20) -> list[dict]:
    """Fetch and durably journal broker FILL activities, idempotently.

    Paging uses Alpaca's activity-id cursor.  Failure is raised: a partial
    activity read must never certify an account as reconciled.
    """
    if not hasattr(client, "get_account_activities"):
        raise RuntimeError("Broker client cannot retrieve account activities")
    end = until or _now()
    start = after or (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    journal = _root(root, account_label) / "fills.jsonl"
    seen: list[dict] = []
    token = None
    for _ in range(max_pages):
        page = client.get_account_activities(activity_types="FILL", after=start, until=end,
                                             direction="asc", page_size=100, page_token=token)
        if not isinstance(page, list):
            raise RuntimeError("Broker activities response is not a list")
        for raw in page:
            aid = str(raw.get("id") or "").strip()
            if not aid:
                raise RuntimeError("Broker fill missing activity id")
            record = {"ingested_at": _now(), "activity": raw}
            append_once(journal, record, identity=f"fill:{aid}")
            seen.append(raw)
        if len(page) < 100:
            return seen
        token = page[-1].get("id")
        if not token:
            raise RuntimeError("Broker activities page is missing its cursor")
    raise RuntimeError("Broker fill pagination exceeded max_pages")


def _module_exit_totals(root: Path, order_id: str) -> tuple[float, float]:
    qty = proceeds = 0.0
    for path in root.glob("*/exit_fills.jsonl"):
        for row in _read_jsonl(path):
            if str(row.get("order_id")) == order_id:
                q, p = _n(row.get("qty")), _n(row.get("proceeds"))
                if q is not None and p is not None:
                    qty += q
                    proceeds += p
    return qty, proceeds


def _open_quarantined_fills(base: Path, owners: dict, *, seen: set[str]) -> list[dict]:
    """Recent quarantined fills that still have no owner but have left the fetch window.

    ``ingest_fills`` looks back 7 days, so the three 2026-12-18 broker sales (+$21,840 in no
    ledger) turned the certificate from FAIL to PASS on 12-28 by ageing out, unresolved.
    """
    since = datetime.now(timezone.utc) - timedelta(days=UNATTRIBUTED_CARRY_DAYS)
    still_open: dict[str, dict] = {}
    for row in _read_jsonl(base / "quarantine.jsonl"):
        fill = row.get("activity") or {}
        fid = str(fill.get("id") or "")
        if not fid or fid in seen or str(fill.get("order_id") or "") in owners:
            continue
        when = fill.get("transaction_time")
        if when and datetime.fromisoformat(str(when).replace("Z", "+00:00")) >= since:
            still_open[fid] = fill
    return list(still_open.values())


def reconcile_account(client, *, account_label: str = "paper", root: str | Path | None = None,
                      after: str | None = None, until: str | None = None) -> dict:
    """Return a durable PASS/FAIL certificate; never repair a strategy ledger."""
    base = _root(root, account_label)
    fills = ingest_fills(client, account_label=account_label, root=root, after=after, until=until)
    registry_rows = _read_jsonl(base / "order_registry.jsonl")
    owners: dict[str, dict] = {}
    duplicate_owners: list[str] = []
    for row in registry_rows:
        oid = str(row.get("order_id") or "")
        if oid in owners and owners[oid] != row:
            duplicate_owners.append(oid)
        owners.setdefault(oid, row)

    unmatched, ledger_mismatches, checked = [], [], []
    if after is None:
        unmatched.extend(_open_quarantined_fills(base, owners, seen={str(f.get("id")) for f in fills}))
    by_order: dict[str, list[dict]] = {}
    for fill in fills:
        by_order.setdefault(str(fill.get("order_id") or ""), []).append(fill)
    for oid, rows in by_order.items():
        owner = owners.get(oid)
        if owner is None:
            unmatched.extend(rows)
            continue
        fill_qty = sum(_n(x.get("qty")) or 0.0 for x in rows)
        fill_proceeds = sum(
            (_n(x.get("qty")) or 0.0) * (_n(x.get("price")) or 0.0)
            for x in rows
        )
        side = str(owner.get("side", "")).lower()
        if side == "sell" and owner.get("ledger") != "none":
            ledger_qty, ledger_proceeds = _module_exit_totals(Path(root or DEFAULT_ROOT), oid)
            # Options exit_fills stores dollar proceeds (already x100); shares do not.
            multiplier = 100.0 if owner.get("route") == "option" else 1.0
            if not (math.isclose(fill_qty, ledger_qty, abs_tol=1e-8)
                    and math.isclose(fill_proceeds * multiplier, ledger_proceeds, abs_tol=0.01)):
                ledger_mismatches.append({"order_id": oid, "module": owner.get("module"),
                    "broker_qty": fill_qty, "ledger_qty": ledger_qty,
                    "broker_proceeds": round(fill_proceeds * multiplier, 2),
                    "ledger_proceeds": round(ledger_proceeds, 2)})
        checked.append(oid)

    quarantine = base / "quarantine.jsonl"
    for fill in unmatched:
        append_once(quarantine, {"detected_at": _now(), "reason": "unattributed_broker_fill",
                                 "activity": fill}, identity=f"quarantine:{fill['id']}")
    certificate = {
        "generated_at": _now(), "account_label": account_label, "after": after,
        "until": until, "fill_count": len(fills), "checked_order_ids": sorted(set(checked)),
        "unattributed_fills": unmatched, "ledger_mismatches": ledger_mismatches,
        "duplicate_order_owners": sorted(set(duplicate_owners)),
    }
    certificate["status"] = "PASS" if not (unmatched or ledger_mismatches or duplicate_owners) else "FAIL"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    save_state(base / "certificates" / f"reconciliation_{stamp}.json", certificate)
    save_state(base / "latest_certificate.json", certificate)
    return certificate


def order_fills(*, account_label: str = "paper", root: str | Path | None = None) -> list[dict]:
    """Each registered order joined with what the broker actually filled. Pure read.

    One row per registered order id (first registration wins, as in the certificate):
    module, symbol, side, route, reason, when it was registered, the ordered qty, and from
    the broker FILL journal the filled qty, the volume-weighted fill price, the first and
    last fill time and the number of fills. ``status`` is ``filled`` / ``partial`` /
    ``unfilled`` (no fill in the journal, which only reaches the last reconciliation).
    Fills of unregistered orders are the certificate's ``unattributed_fills``.
    ``decision_id`` is the decision that placed the order (None for orders
    registered before 2026-12-01 or outside any ``decision_scope``).
    """
    base = _root(root, account_label)
    by_order: dict[str, list[dict]] = {}
    for row in _read_jsonl(base / "fills.jsonl"):
        act = row.get("activity") or {}
        by_order.setdefault(str(act.get("order_id") or ""), []).append(act)
    out, seen = [], set()
    for reg in _read_jsonl(base / "order_registry.jsonl"):
        oid = str(reg.get("order_id") or "")
        if not oid or oid in seen:
            continue
        seen.add(oid)
        fills = by_order.get(oid, [])
        qty = sum(_n(f.get("qty")) or 0.0 for f in fills)
        notional = sum((_n(f.get("qty")) or 0.0) * (_n(f.get("price")) or 0.0) for f in fills)
        times = sorted(str(f.get("transaction_time")) for f in fills if f.get("transaction_time"))
        ordered = _n(reg.get("qty")) or 0.0
        out.append({
            "order_id": oid, "decision_id": reg.get("decision_id"),
            "module": reg.get("module"), "symbol": reg.get("symbol"),
            "side": reg.get("side"), "route": reg.get("route"), "reason": reg.get("reason"),
            "registered_at": reg.get("recorded_at"), "submitted_at": reg.get("submitted_at"),
            "ordered_qty": ordered,
            "filled_qty": qty, "avg_fill_price": (notional / qty) if qty else None,
            "first_fill_at": times[0] if times else None, "last_fill_at": times[-1] if times else None,
            "n_fills": len(fills),
            "status": "unfilled" if not qty else ("filled" if qty >= ordered - 1e-9 else "partial"),
        })
    return out


def order_rejections(*, account_label: str = "paper", root: str | Path | None = None) -> list[dict]:
    """Every recorded refused or failed submission, oldest first. Pure read."""
    return _read_jsonl(_root(root, account_label) / "order_rejections.jsonl")


def require_clean_certificate(*, account_label: str = "paper", root: str | Path | None = None) -> dict:
    """Reporting guard: final realized-P&L claims require a current PASS."""
    path = _root(root, account_label) / "latest_certificate.json"
    if not path.exists():
        raise RuntimeError("Broker reconciliation certificate is missing; report is provisional")
    certificate = json.loads(path.read_text())
    if certificate.get("status") != "PASS":
        raise RuntimeError("Broker reconciliation failed; report is blocked pending fill review")
    return certificate


def main(argv: list[str] | None = None) -> int:
    """Refresh the certificate from the broker (read-only) and summarize order -> fill.

        .venv/bin/python -m core.broker_fill_reconciliation              # paper account
        .venv/bin/python -m core.broker_fill_reconciliation --since 2026-11-24
    """
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser(description="Broker fill reconciliation and order -> fill summary")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--account", default="paper")
    ap.add_argument("--since", default=None, help="summarize orders registered on/after this date")
    ap.add_argument("--no-refresh", action="store_true", help="use the journal as is (no broker read)")
    args = ap.parse_args(argv)
    if not args.no_refresh:
        from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

        cert = reconcile_account(AlpacaOptionsClient(env_file=args.env_file), account_label=args.account)
        print(f"certificate {cert['status']}: fills={cert['fill_count']} "
              f"unattributed={len(cert['unattributed_fills'])} mismatches={len(cert['ledger_mismatches'])}")
        for f in cert["unattributed_fills"]:
            print(f"  unattributed {f.get('transaction_time')} {f.get('side')} {f.get('qty')} "
                  f"{f.get('symbol')} @ {f.get('price')}")
    rows = [r for r in order_fills(account_label=args.account)
            if not args.since or str(r["registered_at"] or "") >= args.since]
    counts = Counter((r["module"], r["side"], r["status"]) for r in rows)
    linked = sum(1 for r in rows if r.get("decision_id"))
    print(f"{len(rows)} registered orders" + (f" since {args.since}" if args.since else "")
          + f", {linked} linked to a decision")
    for (module, side, status), n in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        print(f"  {module:<24} {side:<4} {status:<8} {n}")
    refused = [r for r in order_rejections(account_label=args.account)
               if not args.since or str(r.get("recorded_at") or "") >= args.since]
    print(f"{len(refused)} rejected/failed submissions" + (f" since {args.since}" if args.since else ""))
    by_reason = Counter((r.get("module"), r.get("outcome"), r.get("http_status"), r.get("message")) for r in refused)
    for (module, outcome, status, message), n in by_reason.most_common(15):
        print(f"  {str(module):<24} {str(outcome):<8} {str(status or '-'):<4} x{n}  {message}")
    return 0 if args.no_refresh or cert["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
