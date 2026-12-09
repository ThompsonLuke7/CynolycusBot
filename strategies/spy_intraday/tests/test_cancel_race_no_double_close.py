"""A cancel that loses the race to a fill must not be followed by a second order.

2026-12-03 13:37 and 2026-12-04 09:45 ET: the close of a 0DTE call filled while
the verify poll still read `new`. The retry ladder cancelled it, the cancel came
back 422 "order is already in filled state", that was logged as a warning, and
the ladder sold the same contract again. The broker refused it with 403 "account
not eligible to trade uncovered option contracts"; on an account allowed naked
options it would have opened a short call. Neither round trip reached the ledger.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import core.live_4h_exec as exec_mod
import strategies.spy_intraday.Policy.order_policy as op
from strategies.spy_intraday.Policy.order_policy import OptionOrderPolicy, OptionOrderPolicyConfig

SYMBOL = "SPY261204C00736000"
QUIET = lambda _m: None  # noqa: E731


class _Broker:
    """One working order whose fate is decided when the cancel arrives."""

    def __init__(self, *, on_cancel: str, fill_price: str = "1.09"):
        self.on_cancel = on_cancel          # "filled" | "canceled" | "stuck"
        self.fill_price = fill_price
        self.submitted: list[dict] = []
        self.status: dict[str, dict] = {}

    def submit_option_order(self, *, symbol, qty, side, **kw):
        oid = f"o{len(self.submitted) + 1}"
        self.submitted.append({"id": oid, "symbol": symbol, "qty": qty, "side": side, **kw})
        self.status[oid] = {"id": oid, "status": "new", "filled_qty": "0"}
        return {"id": oid, "status": "pending_new"}

    def get_order(self, order_id):
        return dict(self.status[order_id])

    def cancel_order(self, order_id):
        if self.on_cancel == "filled":
            self.status[order_id] = {"id": order_id, "status": "filled", "filled_qty": "1",
                                     "filled_avg_price": self.fill_price}
            raise RuntimeError('HTTP Error 422: {"code":42210000,"message":"order is already in '
                               '\\"filled\\" state"}')
        if self.on_cancel == "canceled":
            self.status[order_id] = {"id": order_id, "status": "canceled", "filled_qty": "0"}
            return
        raise RuntimeError("HTTP Error 500: cancel failed")   # stuck: still `new`

    def get_positions(self):
        return [{"symbol": SYMBOL, "qty": "1", "side": "long"}]   # still held at the verify timeout


@pytest.fixture(autouse=True)
def _fast_clock(monkeypatch):
    now = {"t": 0.0}
    monkeypatch.setattr(op.time_mod, "sleep", lambda s: now.__setitem__("t", now["t"] + s))
    monkeypatch.setattr(op.time_mod, "monotonic", lambda: now["t"])


def _policy(broker):
    pol = OptionOrderPolicy(OptionOrderPolicyConfig(submit_orders=True, max_resubmit_attempts=2))
    pol._client = broker
    pol.set_contract_price_provider(lambda symbol, mode=None: 1.09)
    pol._long_symbol, pol._long_contracts, pol._long_avg_entry_price = SYMBOL, 1, 1.46
    return pol


def _ledger_rows() -> list[dict]:
    path = Path(exec_mod.DEFAULT_LEDGER_ROOT) / "spy_daytrader" / "closed_trades.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_a_close_that_filled_before_the_cancel_is_not_sent_again():
    broker = _Broker(on_cancel="filled")
    pol = _policy(broker)
    result = pol._submit_order_inner(symbol=SYMBOL, side="sell", intent="close", qty=1, logger=QUIET)
    assert len(broker.submitted) == 1
    assert result["verification"]["verified"] is True
    assert result["verification"]["via"] == "cancel_race"
    pol._append_closed_trade_ledger(symbol=SYMBOL, qty=1, result=result, logger=QUIET)
    (row,) = _ledger_rows()
    assert row["exit_fill_price"] == pytest.approx(1.09)
    assert row["realized_pnl"] == pytest.approx(-37.0)      # (1.09 - 1.46) * 100


def test_an_order_the_cancel_killed_is_still_retried():
    broker = _Broker(on_cancel="canceled")
    pol = _policy(broker)
    result = pol._submit_order_inner(symbol=SYMBOL, side="sell", intent="close", qty=1, logger=QUIET)
    assert len(broker.submitted) == 3                        # 1 + max_resubmit_attempts
    assert result["pending_broker_reconcile"] is True        # the last one rests, as before


def test_an_order_neither_filled_nor_cancelled_is_left_to_reconcile():
    broker = _Broker(on_cancel="stuck")
    pol = _policy(broker)
    result = pol._submit_order_inner(symbol=SYMBOL, side="sell", intent="close", qty=1, logger=QUIET)
    assert len(broker.submitted) == 1
    assert result["pending_broker_reconcile"] is True
    assert pol.has_pending_broker_reconcile()
