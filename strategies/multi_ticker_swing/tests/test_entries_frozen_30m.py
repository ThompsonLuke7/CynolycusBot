"""30m exits-only switch: a module freeze stops entries before any contract lookup."""
from __future__ import annotations

from types import SimpleNamespace

from core.trading_controls import controls_path, write_module_control
from strategies.multi_ticker_swing.live import runner as R


def _runner(owner="multi_ticker_swing_30m"):
    r = R.SwingLiveRunner.__new__(R.SwingLiveRunner)
    r._client = SimpleNamespace(owner=owner)
    r.events = []
    r._emit = lambda kind, payload: r.events.append((kind, payload))
    return r


def test_module_freeze_skips_entry_before_contract_selection(monkeypatch):
    write_module_control(module="multi_ticker_swing_30m", entries="frozen", reason="leak retrain",
                         set_at_utc="2026-11-27T07:00:00Z", path=controls_path())

    def boom(*a, **k):
        raise AssertionError("contract selection must not run while frozen")

    monkeypatch.setattr(R, "_select_contract", boom)
    r = _runner()
    r._enter_trade(SimpleNamespace(ticker="AMD", direction=1), {"close": 200.0})
    kind, payload = r.events[-1]
    assert kind == "entry_skipped" and payload["reason"] == "entries_frozen"
    assert "leak retrain" in payload["detail"]


def test_other_modules_freeze_does_not_stop_30m(monkeypatch):
    write_module_control(module="spy_day_trader", entries="frozen", reason="x",
                         set_at_utc="2026-11-27T07:00:00Z", path=controls_path())
    reached = []
    monkeypatch.setattr(R, "_select_contract", lambda *a, **k: (reached.append(1), (None, {}))[1])
    monkeypatch.setattr(R, "_challenger_policy_enabled", lambda: False)
    r = _runner()
    r._enter_trade(SimpleNamespace(ticker="AMD", direction=1), {"close": 200.0})
    assert reached == [1] and r.events[-1][1]["reason"] == "no_contract_found"
