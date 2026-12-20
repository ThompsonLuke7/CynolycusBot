"""Decision -> order -> fill links, and broker rejection reasons (2026-12-01).

Before this, an archived decision joined to its orders only by module + symbol
+ time, and a refused order kept nothing but its exception type
(``submit_failed:RuntimeError``), so "why did Meta not buy?" meant grepping the
server log for the broker's 403 body.
"""
from __future__ import annotations

import json
import threading
import urllib.error

import pytest

import core.broker_fill_reconciliation as bfr
import core.live_4h_exec as engine
from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
from core.decision_state_archive import decision_orders

BUYING_POWER_403 = urllib.error.HTTPError(
    "https://paper-api.alpaca.markets/v2/orders", 403,
    'Forbidden: {"code":40310000,"cost_basis":"5025.01",'
    '"message":"insufficient options buying power","options_buying_power":"0"}', None, None)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _base(tmp_path):
    return tmp_path / "broker_reconciliation" / "paper"


# --- the scope -------------------------------------------------------------

def test_a_scope_labels_and_then_releases():
    assert bfr.current_decision() == (None, None)
    with bfr.decision_scope("run-1", module="meta_ranker"):
        assert bfr.current_decision() == ("run-1", "meta_ranker")
        with bfr.decision_scope(None, module="meta_ranker"):
            # An inner unknown decision never inherits the outer id: a wrong
            # link is worse than a missing one.
            assert bfr.current_decision() == (None, "meta_ranker")
        assert bfr.current_decision() == ("run-1", "meta_ranker")
    assert bfr.current_decision() == (None, None)


def test_a_scope_on_one_thread_does_not_label_another():
    """SPY's bar handler, the 30m swing and intraday structure share a process."""
    seen = {}
    ready, done = threading.Event(), threading.Event()

    def other_thread():
        ready.wait()
        seen["other"] = bfr.current_decision()
        done.set()

    t = threading.Thread(target=other_thread)
    t.start()
    with bfr.decision_scope("spy-run", module="spy_day_trader"):
        ready.set()
        done.wait(5)
    t.join(5)
    assert seen["other"] == (None, None)


# --- registration ----------------------------------------------------------

def test_registration_takes_the_decision_from_the_scope(tmp_path):
    with bfr.decision_scope("run-7", module="htf"):
        bfr.register_order_ownership(order_id="o-1", module="htf", symbol="AAPL", side="buy",
                                     qty=10, route="equity", root=tmp_path)
    bfr.register_order_ownership(order_id="o-2", module="htf", symbol="AAPL", side="sell",
                                 qty=10, route="equity", root=tmp_path)
    bfr.register_order_ownership(order_id="o-3", module="htf", symbol="AAPL", side="buy",
                                 qty=10, route="equity", root=tmp_path, decision_id="explicit")

    rows = {r["order_id"]: r for r in _rows(_base(tmp_path) / "order_registry.jsonl")}
    assert rows["o-1"]["decision_id"] == "run-7"
    assert "decision_id" not in rows["o-2"]
    assert rows["o-3"]["decision_id"] == "explicit"


# --- rejection reasons -----------------------------------------------------

def test_the_broker_reason_is_parsed_from_the_error():
    why = bfr.rejection_reason(BUYING_POWER_403)

    assert why == {"outcome": "rejected", "http_status": 403, "code": "40310000",
                   "message": "insufficient options buying power",
                   "detail": {"cost_basis": "5025.01", "options_buying_power": "0"}}
    assert bfr.rejection_summary(BUYING_POWER_403) == "403 insufficient options buying power"


def test_a_server_error_or_timeout_is_not_called_a_rejection():
    """A 5xx or timeout on POST may mean the order landed; it is an `error`."""
    assert bfr.rejection_reason(urllib.error.HTTPError("u", 503, "Service Unavailable", None, None))["outcome"] == "error"
    timeout = bfr.rejection_reason(TimeoutError("timed out"))
    assert timeout["outcome"] == "error" and timeout["message"] == "TimeoutError: timed out"


def test_a_rejection_record_never_raises(monkeypatch):
    monkeypatch.setattr(bfr, "append_once", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert bfr.register_order_rejection(symbol="X", side="buy", qty=1, route="equity",
                                        error=BUYING_POWER_403) is None


# --- the broker client records every refusal -------------------------------

def _client(owner=None):
    client = AlpacaOptionsClient.__new__(AlpacaOptionsClient)
    client._trading_base = "https://paper-api.alpaca.markets"
    client.owner = owner
    return client


def test_a_refused_order_is_recorded_with_the_scope_module_and_re_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(bfr, "DEFAULT_ROOT", str(tmp_path))
    client = _client()

    def refuse(*_a, **_k):
        raise BUYING_POWER_403

    client._request = refuse
    with bfr.decision_scope("run-9", module="meta_ranker"):
        with pytest.raises(urllib.error.HTTPError):
            client.submit_option_order(symbol="OKTA261218C00220000", qty=1, side="buy",
                                       order_type="limit", limit_price=20.28)

    [row] = _rows(_base(tmp_path) / "order_rejections.jsonl")
    assert (row["module"], row["decision_id"], row["route"], row["outcome"], row["code"]) == (
        "meta_ranker", "run-9", "option", "rejected", "40310000")
    assert row["message"] == "insufficient options buying power"


def test_an_owner_client_registers_accepted_orders_against_the_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(bfr, "DEFAULT_ROOT", str(tmp_path))
    client = _client(owner="spy_day_trader")
    client._request = lambda *_a, **_k: {"id": "spy-order-1"}

    with bfr.decision_scope("spy-bar-run", module="spy_day_trader"):
        client.submit_order(symbol="SPY", qty=5, side="buy")

    [row] = _rows(_base(tmp_path) / "order_registry.jsonl")
    assert (row["order_id"], row["module"], row["decision_id"]) == ("spy-order-1", "spy_day_trader", "spy-bar-run")


# --- the 4H queue keeps the deciding pass ----------------------------------

def test_a_deferred_entry_carries_its_decision_and_the_flush_registers_it(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "pending_open_path", lambda module, root=None: tmp_path / "pending_open.json")
    monkeypatch.setattr("core.calendar.is_market_open_now", lambda now=None: False)
    monkeypatch.setattr(engine, "filter_entry_orders_for_readiness", lambda plan, **_: (plan, {}, "ok"))
    managed = {"AAPL": {"route": "equity", "symbol": "AAPL", "shares": 10}}
    bar = engine.now_utc_iso()

    with bfr.decision_scope("decided-at-1620", module="meta_ranker"):
        engine.defer_entries_if_market_closed("meta_ranker", bar, [("AAPL", "buy", 10, "entry", "equity")],
                                              managed, {})
    [queued] = json.loads((tmp_path / "pending_open.json").read_text())["entries"]
    assert queued["decision_id"] == "decided-at-1620"

    class Client:
        _trading_base = "https://paper-api.alpaca.markets"

        def get_orders(self, **_):
            return []

        def submit_order(self, **_):
            return {"id": "flushed-1"}

    # The flush runs as its own pass with its own id; the order still belongs to
    # the 16:20 decision that sized it.
    with bfr.decision_scope("flush-pass-0935", module="meta_ranker"):
        engine.submit_pending_open_entries(Client(), "meta_ranker", ["AAPL"], equity_tif_fn=lambda: "day",
                                           pos_lookup={}, ledger_root=str(tmp_path))
    rows = _rows(_base(tmp_path) / "order_registry.jsonl")
    assert [(r["order_id"], r["decision_id"]) for r in rows] == [("flushed-1", "decided-at-1620")]
    probe, = _rows(tmp_path / "meta_ranker" / "pending_open_audit.jsonl")
    assert (probe["decision_run_id"], probe["flush_run_id"], probe["disposition"]) == (
        "decided-at-1620", "flush-pass-0935", "submitted")
    assert probe["paper_capacity_observation"]["reservations_observed"] is False


def test_a_record_queued_before_the_change_falls_back_to_its_signal_audit():
    rec = {"managed": {"signal_audit": {"decision_run_id": "from-signal-audit"}}}
    assert engine.queued_decision_id(rec) == "from-signal-audit"
    assert engine.queued_decision_id({"decision_id": "own", **rec}) == "own"
    assert engine.queued_decision_id({"managed": {}}) is None


def test_an_execute_plan_failure_keeps_the_broker_reason(tmp_path, monkeypatch):
    monkeypatch.setattr("core.calendar.is_market_open_now", lambda now=None: True)
    monkeypatch.setattr(engine, "filter_entry_orders_for_readiness", lambda plan, **_: (plan, {}, "ok"))

    class Client:
        _trading_base = "https://paper-api.alpaca.markets"

        def submit_order(self, **_):
            raise BUYING_POWER_403

    dispositions = {}
    engine.execute_plan(Client(), plan=[("AAPL", "buy", 10, "entry", "equity")], limits={}, submit=True,
                        equity_tif_fn=lambda: "day", new_managed={"AAPL": {"symbol": "AAPL"}},
                        module="meta_ranker", ledger_root=str(tmp_path), dispositions=dispositions)

    assert dispositions["AAPL"] == "submit_failed:403 insufficient options buying power"


# --- the join ---------------------------------------------------------------

def test_decision_orders_joins_orders_fills_and_rejections(tmp_path):
    with bfr.decision_scope("run-1", module="meta_ranker"):
        bfr.register_order_ownership(order_id="o-opt", module="meta_ranker", symbol="OKTA261218C00220000",
                                     side="buy", qty=2, route="option", reason="entry", root=tmp_path)
        bfr.register_order_rejection(symbol="PSIG", side="buy", qty=5716, route="equity",
                                     error=BUYING_POWER_403, root=tmp_path)
    fills = _base(tmp_path) / "fills.jsonl"
    fills.write_text("\n".join(json.dumps({"activity": a}) for a in (
        {"id": "f1", "order_id": "o-opt", "qty": "1", "price": "20.00", "transaction_time": "2026-12-01T14:35:00Z"},
        {"id": "f2", "order_id": "o-opt", "qty": "1", "price": "21.00", "transaction_time": "2026-12-01T14:36:00Z"},
    )) + "\n")

    df = decision_orders(root=tmp_path).set_index("ticker")

    assert set(df["decision_id"]) == {"run-1"}
    assert df.loc["OKTA", "status"] == "filled"
    assert df.loc["OKTA", "avg_fill_price"] == pytest.approx(20.5)
    assert df.loc["PSIG", "status"] == "rejected"
    assert df.loc["PSIG", "reject_message"] == "insufficient options buying power"
    assert df.loc["PSIG", "module"] == "meta_ranker"
