"""A queued entry is capped to the module's current entry size at the flush.

2026-11-30: Meta left the governed path, whose policy had re-sized every Meta
entry to $1,875 at submit time. Its queue still held entries planned at the old
$5,000 setting, which the direct flush would have sent as queued. The cap uses
the price each entry was planned at and the plan's own rounding.
"""

from __future__ import annotations

import json

import pytest

from core.live_4h_exec import (
    capped_pending_entry,
    pending_open_path,
    submit_pending_open_entries,
)


def _last_session_bar() -> str:
    from datetime import datetime, timezone

    from core.calendar import prev_trading_day

    return f"{prev_trading_day(datetime.now(timezone.utc).date()).isoformat()}T20:00:00Z"


BAR = _last_session_bar()


def _equity(symbol="BNAI", qty=467, ref=10.716) -> dict:
    return {
        "order_symbol": symbol, "side": "buy", "qty": qty, "route": "equity", "limit": None,
        "ticker": symbol, "bar": BAR,
        "managed": {"route": "equity", "symbol": symbol, "shares": qty, "u_entry": ref,
                    "order_audit": {"reference_price": ref, "qty": qty}},
    }


def _option(occ="OKTA261218C00220000", qty=3, limit=20.28) -> dict:
    return {
        "order_symbol": occ, "side": "buy", "qty": qty, "route": "option", "limit": limit,
        "ticker": "OKTA", "bar": BAR,
        "managed": {"route": "option", "occ": occ, "contracts": qty,
                    "order_audit": {"premium": limit, "qty": qty}},
    }


class _Client:
    def __init__(self):
        self.sent: list[tuple[str, int]] = []

    def get_orders(self, **_):
        return []

    def submit_order(self, **kw):
        self.sent.append((kw["symbol"], kw["qty"]))
        return {"id": f"ok-{len(self.sent)}"}

    def submit_option_order(self, **kw):
        self.sent.append((kw["symbol"], kw["qty"]))
        return {"id": f"ok-{len(self.sent)}"}


@pytest.fixture
def readiness_ok(monkeypatch):
    import core.live_4h_exec as engine

    monkeypatch.setattr(engine, "filter_entry_orders_for_readiness", lambda plan, **_: (plan, {}, "ok"))
    monkeypatch.setattr(engine, "mark_entry_unconfirmed", lambda *a, **k: None)


def _queue(tmp_path, entries):
    path = pending_open_path("m", str(tmp_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"updated": "x", "entries": entries}))


def test_an_equity_entry_is_resized_at_its_planned_price():
    out = capped_pending_entry(_equity(qty=467, ref=10.716), 1875.0)

    assert out["qty"] == round(1875.0 / 10.716) == 175
    assert out["managed"]["shares"] == 175


def test_an_option_entry_is_resized_in_contracts_off_its_limit():
    # $2,028 per contract: round(1875 / 2028) = round(0.92) = 1, as the plan sizes it.
    out = capped_pending_entry(_option(qty=3, limit=20.28), 1875.0)

    assert out["qty"] == 1
    assert out["managed"]["contracts"] == 1


def test_an_entry_already_within_the_cap_is_unchanged():
    rec = _equity(qty=100, ref=10.0)

    assert capped_pending_entry(rec, 1875.0) is rec


def test_an_entry_without_a_planned_price_cannot_be_capped():
    rec = _equity()
    rec["managed"] = {"route": "equity", "shares": 467}

    assert capped_pending_entry(rec, 1875.0) is None


def test_the_flush_sends_the_capped_size(tmp_path, readiness_ok):
    _queue(tmp_path, [_equity("BNAI", 467, 10.716), _option("OKTA261218C00220000", 3, 20.28)])
    client = _Client()

    result = submit_pending_open_entries(
        client, "m", ["BNAI", "OKTA"], equity_tif_fn=lambda: "day", pos_lookup={},
        ledger_root=str(tmp_path), max_notional=1875.0,
    )

    assert client.sent == [("BNAI", 175), ("OKTA261218C00220000", 1)]
    assert result["count"] == 2


def test_without_max_notional_the_queue_is_sent_as_queued(tmp_path, readiness_ok):
    _queue(tmp_path, [_equity("BNAI", 467, 10.716)])
    client = _Client()

    submit_pending_open_entries(client, "m", ["BNAI"], equity_tif_fn=lambda: "day",
                                pos_lookup={}, ledger_root=str(tmp_path))

    assert client.sent == [("BNAI", 467)]


def test_an_unpriced_entry_is_skipped_and_kept_not_guessed(tmp_path, readiness_ok):
    rec = _equity("BNAI")
    rec["managed"] = {"route": "equity", "shares": 467}
    _queue(tmp_path, [rec])
    client = _Client()

    result = submit_pending_open_entries(client, "m", ["BNAI"], equity_tif_fn=lambda: "day",
                                         pos_lookup={}, ledger_root=str(tmp_path), max_notional=1875.0)

    assert client.sent == []
    assert [s["skip"] for s in result["skipped"]] == ["max_notional_unpriced"]
    remaining = json.loads(pending_open_path("m", str(tmp_path)).read_text())["entries"]
    assert [e["order_symbol"] for e in remaining] == ["BNAI"]
