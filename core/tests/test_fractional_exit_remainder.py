"""A complete whole-share exit that leaves under one share is a closed position.

2026-11-05: HTF stopped out ENHA. The claim was 343.6 shares (a corporate action
left the fraction); the sell was for 343 and filled in full. The runners read
broker quantities through int(), so the 0.6 share still at the broker looked like
a vanished position, and "disappearance requires activity evidence" kept the exit
`unresolved`, logging an ERROR every 5 minutes for a month.
"""
from __future__ import annotations

import json

from core.live_4h_exec import reconcile_pending_exit


class _Client:
    def __init__(self, filled_qty="343", price="7.02"):
        self.filled_qty, self.price = filled_qty, price

    def get_order(self, order_id):
        return {"id": order_id, "status": "filled", "filled_qty": self.filled_qty,
                "filled_avg_price": self.price}


def _state(position_qty=343.6, qty=343.0):
    return {"route": "equity", "symbol": "ENHA", "shares": position_qty,
            "entry_avg_price": 12.8,
            "exit_pending": {"order_id": "enha-oid", "reason": "stop_-39%", "route": "equity",
                             "qty": qty, "position_qty": position_qty, "full_exit": True,
                             "entry_avg_price": 12.8}}


def _run(tmp_path, state, client=None):
    return reconcile_pending_exit(client or _Client(), module="multi_ticker_swing_htf",
                                  ticker="ENHA", symbol="ENHA", state=state,
                                  bar="2026-11-05T09:31:00-05:00", held_qty=0,
                                  ledger_root=str(tmp_path))


def test_a_filled_exit_with_a_fractional_remainder_closes(tmp_path):
    state = _state()
    result, row = _run(tmp_path, state)
    assert result == "closed"
    assert "reconciliation_required" not in state
    assert row["qty"] == 343.0
    assert row["fractional_remainder_left"] == 0.6
    rows = [json.loads(x) for x in
            (tmp_path / "multi_ticker_swing_htf" / "closed_trades.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["fractional_remainder_left"] == 0.6


def test_a_whole_share_shortfall_is_still_unresolved(tmp_path):
    """Only the sub-share fraction is forgiven: a full share missing still needs evidence."""
    state = _state(position_qty=344.6)
    result, _ = _run(tmp_path, state)
    assert result == "unresolved"
    assert state["reconciliation_required"] == "exit_evidence_incomplete"


def test_a_partial_fill_is_not_a_fractional_close(tmp_path):
    state = _state()
    result, _ = _run(tmp_path, state, client=_Client(filled_qty="300"))
    assert result != "closed"
