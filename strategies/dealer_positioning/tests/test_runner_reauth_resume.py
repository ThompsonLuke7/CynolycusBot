"""A re-auth done elsewhere must bring dealer polling back without a restart.

2026-12-10: the refresh token minted 12-07 10:08 ET expires 12-14 10:08 ET, mid
session. Before this, the runner halted for the life of the process on the first
``invalid_grant`` and recovery needed a re-auth *and* a server restart, so a
mid-session expiry cost the rest of that day's dealer capture.
"""

from __future__ import annotations

import datetime as dt
import queue
import threading

import pytest

from strategies.dealer_positioning import runner as dealer_runner
from strategies.dealer_positioning.config import DealerPositioningConfig
from strategies.dealer_positioning.runner import DealerPositioningRunner


class _Status:
    def __init__(self, *, expired=False, expiring_soon=False, message="valid"):
        self.expired = expired
        self.expiring_soon = expiring_soon
        self.message = message
        self.expires_at = dt.datetime(2026, 12, 14, 15, 8, tzinfo=dt.timezone.utc)


@pytest.fixture()
def harness(monkeypatch, tmp_path):
    state = {"generation": 1.0, "status": _Status(), "builds": 0, "reads": 0}

    def generation():
        state["reads"] += 1
        return state["generation"]

    def build(config):
        state["builds"] += 1
        return object()

    monkeypatch.setattr(dealer_runner, "token_generation", generation)
    monkeypatch.setattr(dealer_runner, "SchwabDealerDataClient", build)
    monkeypatch.setattr("core.schwab_token_status.schwab_token_status", lambda *a, **k: state["status"])
    config = DealerPositioningConfig(
        symbols=("SPY", "QQQ"), poll_seconds=60, market_hours_only=False,
        output_root=tmp_path / "dealer",
    )
    inst = DealerPositioningRunner(config=config, data_client=object(), event_sink=None,
                                   bar_queue=queue.Queue())
    inst._stop = threading.Event()
    events: list[tuple[str, dict]] = []
    polls: list[str] = []
    monkeypatch.setattr(inst, "_emit", lambda kind, payload: events.append((kind, payload)))
    monkeypatch.setattr(inst, "_poll_symbol", lambda s: polls.append(s))
    monkeypatch.setattr(inst, "_drain_bar_queue", lambda: None)
    monkeypatch.setattr(inst, "_finalize_expired_trades", lambda now: None)
    monkeypatch.setattr(inst, "snapshot", lambda: {})
    return inst, state, events, polls


def _one_pass(inst, monkeypatch):
    def wait_then_stop(timeout=None):
        inst._stop.set()
        return False

    monkeypatch.setattr(inst._stop, "wait", wait_then_stop)
    inst.start()


def _halt(inst, state):
    inst._auth_dead_reason = "invalid_grant"
    inst._halted_generation = state["generation"]


def test_new_login_resumes_polling_in_the_same_pass(harness, monkeypatch):
    inst, state, events, polls = harness
    _halt(inst, state)
    state["generation"] = 2.0          # --reauth in another terminal minted a new token

    _one_pass(inst, monkeypatch)

    assert inst._auth_dead_reason is None
    assert polls == ["SPY", "QQQ"]
    assert state["builds"] == 1, "the client must be rebuilt from the new token file"
    assert [k for k, _ in events].count("auth_restored") == 1


def test_same_token_never_resumes_even_if_the_file_looks_valid(harness, monkeypatch):
    """A revoked token whose 7-day clock has not run out must not be retried."""
    inst, state, events, polls = harness
    _halt(inst, state)

    _one_pass(inst, monkeypatch)

    assert inst._auth_dead_reason == "invalid_grant"
    assert polls == [] and state["builds"] == 0


def test_new_but_already_expired_token_does_not_resume(harness, monkeypatch):
    inst, state, events, polls = harness
    _halt(inst, state)
    state["generation"] = 2.0
    state["status"] = _Status(expired=True, message="EXPIRED")

    _one_pass(inst, monkeypatch)

    assert inst._auth_dead_reason is not None and polls == []


def test_failed_rebuild_stays_paused_and_retries_later(harness, monkeypatch):
    inst, state, events, polls = harness
    _halt(inst, state)
    state["generation"] = 2.0

    def boom(config):
        raise RuntimeError("token mid-write")

    monkeypatch.setattr(dealer_runner, "SchwabDealerDataClient", boom)
    inst._maybe_resume_after_reauth()
    assert inst._auth_dead_reason is not None

    monkeypatch.setattr(dealer_runner, "SchwabDealerDataClient", lambda config: object())
    inst._next_reauth_check = 0.0       # a minute later
    inst._maybe_resume_after_reauth()
    assert inst._auth_dead_reason is None


def test_token_file_is_rechecked_at_most_once_a_minute(harness):
    inst, state, events, polls = harness
    _halt(inst, state)
    state["reads"] = 0
    for _ in range(5):
        inst._maybe_resume_after_reauth()
    assert state["reads"] == 1


def test_halt_records_the_generation_it_halted_on(harness, monkeypatch):
    inst, state, events, polls = harness
    state["generation"] = 7.0
    inst._halt_polling_for_dead_credential("SPY", RuntimeError("invalid_grant"))
    assert inst._halted_generation == 7.0


def test_expiring_token_warns_once_per_day(harness):
    inst, state, events, polls = harness
    state["status"] = _Status(expiring_soon=True, message="expires in 1d 23h")
    monday = dt.datetime(2026, 12, 11, 10, 0, tzinfo=dealer_runner._ET)

    inst._warn_if_token_expiring(monday)
    inst._next_expiry_check = 0.0
    inst._warn_if_token_expiring(monday.replace(hour=14))
    assert [k for k, _ in events] == ["auth_expiring"]
    assert events[0][1]["reauth_command"].endswith("--reauth")

    inst._next_expiry_check = 0.0
    inst._warn_if_token_expiring(monday + dt.timedelta(days=1))
    assert [k for k, _ in events] == ["auth_expiring", "auth_expiring"]


def test_healthy_token_emits_no_warning(harness):
    inst, state, events, polls = harness
    inst._warn_if_token_expiring(dt.datetime(2026, 12, 11, 10, 0, tzinfo=dealer_runner._ET))
    assert events == []
