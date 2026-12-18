"""A partial exit must reduce the size persisted in managed state.

Plans cap the order by both broker and owned quantity. Confirmed fills
decrement state during reconciliation. This matters for book valuation. On
2026-08-13 the Dealer Ranker trimmed 30 of 61 FIG contracts, kept saying 61, and
overstated that one position by $6,360 in the daily report.
"""
from __future__ import annotations

from core.live_4h_exec import ExecPolicy, build_mixed_plan, mark_exit_unconfirmed, reconcile_pending_exit


def _no_entries(*args, **kwargs):
    raise AssertionError("this test manages an existing position; no entry routing expected")


def _plan(managed, pos_info, targets=("AAA",)):
    return build_mixed_plan(
        object(),
        targets=list(targets),
        managed=managed,
        pos_info=pos_info,
        bar="2026-08-13 18:00:00+00:00",
        signal_audits={},
        policy=ExecPolicy(),
        route_fn=_no_entries,
        ref_price_fn=lambda ticker: 10.0,
        verbose=False,
    )


def _settle(plan, tmp_path, qty, status="filled", order_id="trim1"):
    item = plan.plan[0]
    sym = item[0]
    state = plan.new_managed["AAA"]
    if "exit_pending" not in state:
        mark_exit_unconfirmed(plan.new_managed, sym, {"id": order_id}, item=item,
                              exit_context=plan.exit_context, pos_lookup={}, bar="2026-08-13T18:00:00Z")
    class Broker:
        def get_order(self, oid):
            assert oid == order_id
            return {"id": oid, "status": status, "filled_qty": qty, "filled_avg_price": 2.92}
    return reconcile_pending_exit(Broker(), module="test", ticker="AAA", symbol=sym, state=state,
                                  bar="2026-08-13T18:01:00Z", ledger_root=tmp_path)


def test_option_trim_decrements_contracts(tmp_path):
    # take_profit 0.30 with scale_frac 0.16 -> trim floor(0.16 * 61) = 9 of 61.
    managed = {"AAA": {"route": "option", "occ": "AAA260821C00023500", "contracts": 61,
                       "runs_held": 1, "bars_out": 0, "trimmed": False,
                       "entry_bar": "2026-08-12 18:00:00+00:00"}}
    res = _plan(managed, {"AAA260821C00023500": {"qty": 61, "avg_entry": 0.80, "current": 2.92}})

    sells = [p for p in res.plan if p[1] == "sell"]
    assert len(sells) == 1
    sold_qty = sells[0][2]
    assert sold_qty == 9
    state = res.new_managed["AAA"]
    assert state["contracts"] == 61 and not state["trimmed"]
    _settle(res, tmp_path, sold_qty)
    assert state["trimmed"] is True
    assert state["contracts"] == 61 - sold_qty


def test_equity_trim_decrements_shares(tmp_path):
    managed = {"AAA": {"route": "equity", "symbol": "AAA", "shares": 100,
                       "runs_held": 1, "bars_out": 0, "trimmed": False,
                       "entry_bar": "2026-08-12 18:00:00+00:00"}}
    res = _plan(managed, {"AAA": {"qty": 100, "avg_entry": 10.0, "current": 14.0}})

    sold_qty = [p for p in res.plan if p[1] == "sell"][0][2]
    assert sold_qty == 16
    assert res.new_managed["AAA"]["shares"] == 100
    _settle(res, tmp_path, sold_qty)
    assert res.new_managed["AAA"]["shares"] == 100 - sold_qty


def test_trim_is_capped_by_ownership(tmp_path):
    """The account can include contracts owned by a sibling strategy."""
    managed = {"AAA": {"route": "option", "occ": "AAA260821C00023500", "contracts": 10,
                       "runs_held": 1, "bars_out": 0, "trimmed": False,
                       "entry_bar": "2026-08-12 18:00:00+00:00"}}
    res = _plan(managed, {"AAA260821C00023500": {"qty": 61, "avg_entry": 0.80, "current": 2.92}})

    sold_qty = [p for p in res.plan if p[1] == "sell"][0][2]
    assert sold_qty == 1
    _settle(res, tmp_path, sold_qty)
    assert res.new_managed["AAA"]["contracts"] == 9


def test_trim_size_never_goes_negative(tmp_path):
    managed = {"AAA": {"route": "option", "occ": "AAA260821C00023500", "contracts": 2,
                       "runs_held": 1, "bars_out": 0, "trimmed": False,
                       "entry_bar": "2026-08-12 18:00:00+00:00"}}
    res = _plan(managed, {"AAA260821C00023500": {"qty": 61, "avg_entry": 0.80, "current": 2.92}})
    assert res.plan[0][2] == 1
    _settle(res, tmp_path, 1)
    assert res.new_managed["AAA"]["contracts"] == 1


def test_partial_fill_cancellation_and_retry(tmp_path):
    managed = {"AAA": dict(route="equity", symbol="AAA", shares=100, trimmed=False)}
    plan = _plan(managed, {"AAA": dict(qty=100, avg_entry=10., current=14.)})
    assert plan.plan[0][2] == 16
    for _ in range(2):
        assert _settle(plan, tmp_path, 6, "partially_filled")[0] == "pending"
        assert plan.new_managed["AAA"]["shares"] == 94
    assert _settle(plan, tmp_path, 6, "canceled")[0] == "retry"
    assert plan.new_managed["AAA"]["trim_remaining_qty"] == 10
    retry = _plan(plan.new_managed, {"AAA": dict(qty=94, avg_entry=10., current=14.)})
    assert retry.plan[0][2] == 10
    _settle(retry, tmp_path, 10, order_id="trim2")
    assert retry.new_managed["AAA"]["trimmed"]
    assert retry.new_managed["AAA"]["shares"] == 84


def test_full_exit_leaves_no_managed_state_to_decrement():
    """A stop is a full exit — the position leaves `new_managed` entirely."""
    managed = {"AAA": {"route": "option", "occ": "AAA260821C00023500", "contracts": 61,
                       "runs_held": 1, "bars_out": 0, "trimmed": False,
                       "entry_bar": "2026-08-12 18:00:00+00:00"}}
    # targets=() so the fully-exited name is not immediately routed as a new entry.
    res = _plan(managed, {"AAA260821C00023500": {"qty": 61, "avg_entry": 0.80, "current": 0.40}},
                targets=())

    assert [p[3] for p in res.plan] == ["stop_-39%"]
    assert "AAA" not in res.new_managed
    assert "AAA260821C00023500" in res.exit_context
