"""The horizon exit must count trading sessions, not passes that happened to run.

2026-12-10: Dealer Ranker runs once a session at 15:15 ET and aged a position by
one per pass. Every missed pass (server down, failed job, aborted scan) left it
un-aged: entries of 10-08 exited on "25 runs" after ~42 sessions, and QXO
(entered 10-14) showed 24 runs after 39 sessions.
"""
from __future__ import annotations

from core.live_4h_exec import ExecPolicy, build_mixed_plan, exit_action, sessions_since_entry


def test_sessions_count_the_exchange_calendar():
    # Fri 12-04 15:27 ET entry -> Mon 12-07 is the next session
    assert sessions_since_entry("2026-12-04T20:27:00+00:00", "2026-12-07T20:15:00+00:00") == 1
    # same day -> 0
    assert sessions_since_entry("2026-12-04T15:00:00+00:00", "2026-12-04T20:15:00+00:00") == 0
    # Thanksgiving 11-26 is not a session; the 11-27 half day is
    assert sessions_since_entry("2026-11-25T20:30:00+00:00", "2026-11-27T17:15:00+00:00") == 1
    # QXO: 10-14 entry, 12-09 pass -> 39 sessions (it showed 24 runs)
    assert sessions_since_entry("2026-10-14T19:27:33.519472+00:00", "2026-12-09T20:15:00+00:00") == 39


def test_late_evening_utc_stamp_lands_on_its_exchange_date():
    # 23:30 UTC on 12-03 is 18:30 ET on 12-03 (naive stamps are read as UTC)
    assert sessions_since_entry("2026-12-03T23:30:00", "2026-12-04T20:00:00") == 1


def test_unreadable_stamps_give_none():
    assert sessions_since_entry(None, "2026-12-04T20:00:00+00:00") is None
    assert sessions_since_entry("not a time", "2026-12-04T20:00:00+00:00") is None


def test_session_horizon_ignores_the_run_count():
    p = ExecPolicy(horizon_bars=25, horizon_sessions=25, stop_loss=None, trail_stop=None)
    assert exit_action(0.01, runs_held=3, bars_out=0, trimmed=False, policy=p,
                       sessions_held=25) == ("exit", "horizon")
    assert exit_action(0.01, runs_held=40, bars_out=0, trimmed=False, policy=p,
                       sessions_held=24) == ("hold", "")


def test_unknown_age_falls_back_to_runs():
    p = ExecPolicy(horizon_bars=25, horizon_sessions=25, stop_loss=None, trail_stop=None)
    assert exit_action(0.01, runs_held=25, bars_out=0, trimmed=False, policy=p,
                       sessions_held=None) == ("exit", "horizon")


def test_default_policy_still_counts_runs():
    """The 4H modules do not set horizon_sessions and keep their behavior."""
    p = ExecPolicy(horizon_bars=53, stop_loss=None)
    assert exit_action(0.01, runs_held=53, bars_out=0, trimmed=False, policy=p,
                       sessions_held=2) == ("exit", "horizon")
    assert exit_action(0.01, runs_held=10, bars_out=0, trimmed=False, policy=p,
                       sessions_held=99) == ("hold", "")


def _plan(managed, policy):
    return build_mixed_plan(
        None, targets=[], managed=managed,
        pos_info={"QXO": {"qty": 100, "avg_entry": 20.0, "current": 20.2}},
        bar="2026-12-10T20:15:00+00:00", signal_audits={}, policy=policy,
        route_fn=lambda *a, **k: ("skip", None, "n/a"), ref_price_fn=lambda _t: None,
        verbose=False, underlying_fn=lambda _t, _at=None: (None, None),
    )


def test_plan_exits_a_position_past_its_session_horizon_despite_few_runs():
    managed = {"QXO": {"route": "equity", "symbol": "QXO", "runs_held": 24, "bars_out": 0,
                       "entry_bar": "2026-10-14T19:27:33.519472+00:00", "last_mark_price": 20.1}}
    res = _plan(managed, ExecPolicy(take_profit=0.20, scale_frac=0.5, horizon_bars=25,
                                    horizon_sessions=25, stop_loss=0.50, trail_stop=0.35))
    assert [(i[0], i[1], i[3]) for i in res.plan] == [("QXO", "sell", "horizon")]


def test_plan_holds_and_records_age_inside_the_horizon():
    managed = {"QXO": {"route": "equity", "symbol": "QXO", "runs_held": 2, "bars_out": 0,
                       "entry_bar": "2026-12-03T20:34:02+00:00", "last_mark_price": 20.1}}
    res = _plan(managed, ExecPolicy(take_profit=0.20, scale_frac=0.5, horizon_bars=25,
                                    horizon_sessions=25, stop_loss=0.50, trail_stop=0.35))
    assert res.plan == []
    assert res.new_managed["QXO"]["sessions_held"] == 5
