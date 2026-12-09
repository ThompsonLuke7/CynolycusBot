"""Repo-wide pytest guards.

Keeps the test suite from writing into live trading artefacts.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_live_ledgers(tmp_path, monkeypatch):
    """Point every 4H ledger/queue write at tmp_path for the duration of a test.

    core/tests/test_live_4h_exec_race_guard.py and
    core/tests/test_live_4h_exec_persist_on_fill.py call
    execute_plan(module="dealer_ranker") without a ledger_root. That default used
    to be the literal "Data/inference", so each pytest run appended synthetic
    "AAA" fills to the REAL Data/inference/dealer_ranker/closed_trades.jsonl:
    by 2026-08-03 that live P&L ledger held 38 test rows against 3 genuine
    trades (PSKY, BE, FIG), and a run at 22:09 ET that evening added more.

    Redirecting the module default rather than fixing those two call sites means
    a future test cannot reintroduce the leak by forgetting the argument.
    """
    # The live entry freeze (Data/runtime/trading_controls.json) must not leak
    # into tests that submit through a mocked AlpacaOptionsClient.
    monkeypatch.setenv("CYNOLYCUS_TRADING_CONTROLS", str(tmp_path / "trading_controls.json"))
    # Runner tests score synthetic universes; their decision-state rows must not
    # land in the real append-only archive (Data/research/decision_state).
    monkeypatch.setenv("CYNOLYCUS_DECISION_ARCHIVE_ROOT", str(tmp_path / "decision_state"))
    # Every refused order through a real AlpacaOptionsClient is recorded
    # (order_rejections.jsonl, 2026-12-01), and owner clients register accepted
    # ones; neither may reach the live Data/inference/broker_reconciliation files.
    try:
        import core.broker_fill_reconciliation as broker_fill_reconciliation
    except Exception:  # module not importable in this environment — nothing to guard
        broker_fill_reconciliation = None
    if broker_fill_reconciliation is not None:
        # Same relative layout as the live default, so a test that chdirs to
        # tmp_path and reads Data/inference/... still finds what it wrote.
        monkeypatch.setattr(broker_fill_reconciliation, "DEFAULT_ROOT", str(tmp_path / "Data" / "inference"))
    try:
        import core.live_4h_exec as live_4h_exec
    except Exception:  # module not importable in this environment — nothing to guard
        return
    monkeypatch.setattr(live_4h_exec, "DEFAULT_LEDGER_ROOT", str(tmp_path / "ledger"))
