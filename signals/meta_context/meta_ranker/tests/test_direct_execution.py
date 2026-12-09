"""Meta submits straight to the broker, like HTF/Momentum/Dealer (since 2026-11-30).

Meta traded through the nervous-system gateway 2026-08-08..11-30. A Postgres
outage there queued the WHOLE plan, exits included (2026-09-09: 14 exits held;
2026-11-30: 3), so the user moved Meta back to the shared direct path and parked
the database. These pin the direct loop in `_execute`: orders reach the client,
failures keep exits claimed and drop entries, every row of the decision is
audited, and nothing in the runner touches the database.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import core.live_4h_exec as exec_mod
import signals.meta_context.meta_ranker.live_runner as lr

BAR = pd.Timestamp("2026-08-20 14:00:00+00:00")
OCC = "AAA260717C00050000"


def _args(tmp_path):
    return SimpleNamespace(
        submit=True,
        mode="options",
        signal_audit_log=str(tmp_path / "audit.jsonl"),
        matrix="signals/meta_context/meta_ranker/meta_ranker_matrix.parquet",
    )


class FakeClient:
    """Records every order; raises for (symbol, side) pairs listed in `fail`."""

    def __init__(self, fail=()):
        self.calls: list[tuple[str, dict]] = []
        self.fail = set(fail)

    def _submit(self, kind, kwargs):
        self.calls.append((kind, kwargs))
        if (kwargs["symbol"], kwargs["side"]) in self.fail:
            raise RuntimeError("broker rejected")
        return {"id": f"o-{kwargs['symbol']}"}

    def submit_order(self, **kwargs):
        return self._submit("equity", kwargs)

    def submit_option_order(self, **kwargs):
        return self._submit("option", kwargs)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Temp pending queues, stubbed readiness, market open, and recorded
    bookkeeping hooks (their own behaviour is tested in core/tests).

    The readiness gate reads Data/readiness/latest_success.json, which exists in
    a live tree and not in a fresh checkout, so it is stubbed to keep these
    about routing rather than readiness.
    """

    monkeypatch.setattr(exec_mod, "pending_open_path",
                        lambda module, root=None: tmp_path / f"{module}_pending_open.json")
    monkeypatch.setattr(exec_mod, "pending_exit_path",
                        lambda module, root=None: tmp_path / f"{module}_pending_exit.json")
    monkeypatch.setattr(lr, "filter_entry_orders_for_readiness",
                        lambda plan, **_kwargs: (plan, [], "readiness stubbed for this test"))
    monkeypatch.setattr("core.calendar.is_market_open_now", lambda now=None: True)
    monkeypatch.setattr(lr, "equity_order_tif", lambda: "day")
    hooks = SimpleNamespace(saved={}, unconfirmed=[], tracked=[], laddered=[])
    monkeypatch.setattr(lr, "_save_state", lambda state: hooks.saved.update(state))
    monkeypatch.setattr(lr, "mark_entry_unconfirmed",
                        lambda new_managed, sym, resp, **_k: hooks.unconfirmed.append((sym, resp["id"])))
    monkeypatch.setattr(lr, "track_exit_submission",
                        lambda client, **k: hooks.tracked.append(k["item"]))

    def _ladder(client, *, symbol, qty):
        hooks.laddered.append((symbol, qty))
        return {"id": f"ladder-{symbol}"}

    monkeypatch.setattr(lr, "submit_option_exit_with_ladder", _ladder)
    return hooks


def _audit_rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines() if line.strip()]


def test_exits_and_entries_go_straight_to_the_broker(tmp_path, isolated):
    client = FakeClient()
    held = {"route": "equity", "symbol": "VKTX", "shares": 55}

    lr._execute(
        _args(tmp_path), client, plan=[("VKTX", "sell", 55, "horizon", "equity"),
                                       ("CRWD", "buy", 26, "entry", "equity")],
        state={"managed": {"VKTX": held}, "history": []},
        new_managed={"CRWD": {"route": "equity", "symbol": "CRWD", "shares": 26}},
        bar=BAR, targets=["CRWD"], is_option=False, module="meta_ranker",
        exit_context={"VKTX": ("VKTX", held)},
    )

    assert [(kind, kw["symbol"], kw["side"], kw["qty"]) for kind, kw in client.calls] == [
        ("equity", "VKTX", "sell", 55),
        ("equity", "CRWD", "buy", 26),
    ]
    assert isolated.unconfirmed == [("CRWD", "o-CRWD")]
    assert [item[0] for item in isolated.tracked] == ["VKTX"]
    assert [p["disposition"] for p in _audit_rows(tmp_path)[0]["planned"]] == ["submitted", "submitted"]


def test_a_failed_exit_keeps_the_position_claimed(tmp_path, isolated):
    """The broker never closed it, so the runner must still own it."""
    held = {"route": "equity", "symbol": "MSTR", "shares": 50}
    new_managed: dict = {}

    lr._execute(
        _args(tmp_path), FakeClient(fail={("MSTR", "sell")}),
        plan=[("MSTR", "sell", 50, "horizon", "equity")],
        state={"managed": {"MSTR": held}, "history": []}, new_managed=new_managed,
        bar=BAR, targets=[], is_option=False, module="meta_ranker",
        exit_context={"MSTR": ("MSTR", held)},
    )

    assert new_managed == {"MSTR": held}
    assert isolated.saved["managed"] == {"MSTR": held}
    assert isolated.tracked == []
    assert _audit_rows(tmp_path)[0]["planned"][0]["disposition"] == "submit_failed:RuntimeError: broker rejected"


def test_a_failed_entry_is_not_claimed(tmp_path, isolated):
    new_managed = {"PSIG": {"route": "equity", "symbol": "PSIG", "shares": 1845}}

    lr._execute(
        _args(tmp_path), FakeClient(fail={("PSIG", "buy")}),
        plan=[("PSIG", "buy", 1845, "entry", "equity")],
        state={"managed": {}, "history": []}, new_managed=new_managed,
        bar=BAR, targets=["PSIG"], is_option=False, module="meta_ranker",
    )

    assert "PSIG" not in new_managed
    assert isolated.unconfirmed == []


def test_a_share_exit_in_an_options_mode_plan_is_tracked_as_equity(tmp_path, isolated):
    """EQPT 2026-09-24: a share sale in an options-mode plan was booked at the
    x100 contract multiplier (-$90,611 recorded for -$906.11). Each row's own
    route reaches the exit ledger."""
    client = FakeClient()
    lr._execute(
        _args(tmp_path), client,
        plan=[(OCC, "sell", 5, "take_profit_+30%", "option"), ("EQPT", "sell", 251, "horizon", "equity")],
        state={"managed": {}, "history": []}, new_managed={}, bar=BAR, targets=[],
        is_option=True, limits={OCC: 1.25}, module="meta_ranker",
    )

    assert [(item[0], item[4]) for item in isolated.tracked] == [(OCC, "option"), ("EQPT", "equity")]
    assert [(kind, kw["symbol"]) for kind, kw in client.calls] == [("option", OCC), ("equity", "EQPT")]


def test_an_unpriced_option_exit_uses_the_ladder(tmp_path, isolated):
    """A bare market sell is rejected when the contract has no quote."""
    client = FakeClient()
    lr._execute(
        _args(tmp_path), client, plan=[(OCC, "sell", 3, "horizon", "option")],
        state={"managed": {}, "history": []}, new_managed={}, bar=BAR, targets=[],
        is_option=True, module="meta_ranker",
    )

    assert isolated.laddered == [(OCC, 3)]
    assert client.calls == []


def test_audit_records_the_planned_rows_and_their_disposition(tmp_path, isolated, monkeypatch):
    """`plan` is the residue; `planned` is the decision. Both 2026-08-20 and
    08-21 16:20 ET logged `plan: []` while deferring 5 and 8 orders."""
    monkeypatch.setattr("core.calendar.is_market_open_now", lambda now=None: False)

    lr._execute(
        _args(tmp_path), FakeClient(),
        plan=[("CRWD", "buy", 26, "entry", "equity"), ("PSIG", "buy", 1845, "entry", "equity")],
        state={"managed": {}, "history": []},
        new_managed={"CRWD": {"route": "equity", "symbol": "CRWD", "shares": 26},
                     "PSIG": {"route": "equity", "symbol": "PSIG", "shares": 1845}},
        bar=BAR, targets=["CRWD", "PSIG"], is_option=False, module="meta_ranker",
    )

    row = _audit_rows(tmp_path)[0]
    assert row["plan"] == []
    assert {p["symbol"] for p in row["planned"]} == {"CRWD", "PSIG"}
    assert {p["disposition"] for p in row["planned"]} == {"deferred_entry_market_closed"}


def test_the_runner_has_no_database_dependency():
    """A Postgres outage must not be able to hold a Meta order again."""
    source = Path(lr.__file__).read_text(encoding="utf-8")
    assert "gateway_execution" not in source
    assert "core.nervous_system.persistence" not in source
    assert "publish_ticker_states" not in source
