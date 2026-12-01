"""Read-only market-state client: causal reads and explicit staleness."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from signals.market_regime import client as C
from signals.market_regime.regime_vote import VOTE_INPUT_COLUMNS

ET = ZoneInfo("America/New_York")


def _daily(path, rows):
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["available_at"] = [
        datetime.combine(d.date(), datetime.min.time(), tzinfo=ET).replace(hour=16, minute=30).astimezone(timezone.utc)
        for d in frame["date"]
    ]
    frame.to_parquet(path)
    return path


BEAR = {"qqq_fast_down": 1.0, "qqq_below_sma50": 1.0, "spy_trend_state": -1.0, "breadth_z": -1.0,
        "risk_appetite_z": -1.0, "credit_risk_z": -1.0, "spy_rv20_z": 2.0}
CALM = {"qqq_fast_down": 0.0, "qqq_below_sma50": 0.0, "spy_trend_state": 1.0, "breadth_z": 1.0,
        "risk_appetite_z": 1.0, "credit_risk_z": 1.0, "spy_rv20_z": 0.0}


def test_daily_read_is_causal_and_matches_the_vote(tmp_path):
    path = _daily(tmp_path / "d.parquet", [{"date": "2026-11-23", **CALM}, {"date": "2026-11-24", **BEAR}])
    # 11-24 15:00 ET: the 11-24 row (available 16:30) must not be seen yet.
    early = C.read_daily_regime(datetime(2026, 11, 24, 15, 0, tzinfo=ET), path=path)
    assert early.session == date(2026, 11, 23) and early.regime == "RISK_ON" and early.vote_count == 0
    assert not early.stale
    nxt = C.read_daily_regime(datetime(2026, 11, 25, 10, 0, tzinfo=ET), path=path)
    assert nxt.session == date(2026, 11, 24) and nxt.regime == "CRISIS" and nxt.vote_count == 7
    assert set(nxt.bearish_votes) == {"qqq_fast_down", "qqq_below_sma50", "spy_trend", "breadth",
                                      "appetite", "credit", "vol"}


def test_daily_stale_counts_missed_sessions(tmp_path):
    path = _daily(tmp_path / "d.parquet", [{"date": "2026-11-20", **CALM}])
    # Wednesday 11-25: expected 11-24; the 11-23 and 11-24 rows are missing.
    st = C.read_daily_regime(datetime(2026, 11, 25, 10, 0, tzinfo=ET), path=path)
    assert st.expected_session == date(2026, 11, 24) and st.age_sessions == 2 and st.stale
    # Thanksgiving: expected is still 11-25 (holiday skipped by the calendar).
    assert C.expected_daily_session(datetime(2026, 11, 27, 10, 0, tzinfo=ET)) == date(2026, 11, 25)


def test_daily_missing_input_is_unknown(tmp_path):
    row = {"date": "2026-11-24", **BEAR}
    row["credit_risk_z"] = float("nan")
    st = C.read_daily_regime(datetime(2026, 11, 25, 10, 0, tzinfo=ET), path=_daily(tmp_path / "d.parquet", [row]))
    assert st.regime == "UNKNOWN" and st.vote_count is None and st.missing_inputs == ("credit",)


def test_daily_errors_fail_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        C.read_daily_regime(datetime(2026, 11, 25, tzinfo=timezone.utc), path=tmp_path / "missing.parquet")
    with pytest.raises(ValueError):
        C.read_daily_regime(datetime(2026, 11, 25))  # naive
    path = _daily(tmp_path / "d.parquet", [{"date": "2026-11-24", **CALM}])
    with pytest.raises(LookupError):
        C.read_daily_regime(datetime(2026, 11, 24, 12, 0, tzinfo=ET), path=path)


def _intraday_row(sym, clock, *, delay_min=16, state="ACTIVE"):
    as_of = datetime(2026, 11, 25, int(clock[:2]), int(clock[3:]), tzinfo=ET).astimezone(timezone.utc)
    return {"schema_version": "intraday-market-state@1", "model_version": "x", "symbol": sym,
            "session": "2026-11-25", "clock_et": clock, "as_of": as_of.isoformat(),
            "available_at": (as_of + timedelta(minutes=delay_min)).isoformat(), "feed": "SIP",
            "range_state": state, "range_ratio": 1.5, "forecast_rest_range_pct": 0.8,
            "forecast_rest_range_atr": 0.6, "flags": {"fomc_day": False}, "features": {"s_gap": -0.01},
            "close": 700.0, "atr20": 9.0, "direction": None, "quality_issues": []}


def test_intraday_read_is_causal_and_ages(tmp_path):
    rows = [_intraday_row("SPY", "10:00", state="NORMAL"), _intraday_row("SPY", "10:30", state="VOLATILE"),
            _intraday_row("QQQ", "10:00")]
    (tmp_path / "20261125.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    at = lambda h, m: datetime(2026, 11, 25, h, m, tzinfo=ET)  # noqa: E731
    assert C.read_intraday_state("SPY", at(10, 10), root=tmp_path) is None  # 10:00 row lands 10:16
    s = C.read_intraday_state("SPY", at(10, 40), root=tmp_path)
    assert s.clock_et == "10:00" and s.range_state == "NORMAL" and not s.stale  # 10:30 row lands 10:46
    s = C.read_intraday_state("SPY", at(10, 50), root=tmp_path)
    assert s.clock_et == "10:30" and s.range_state == "VOLATILE"
    old = C.read_intraday_state("QQQ", at(11, 0), root=tmp_path)
    assert old.age == timedelta(minutes=60) and old.stale
    assert C.read_intraday_state("SPY", datetime(2026, 11, 24, 12, 0, tzinfo=ET), root=tmp_path) is None


def test_market_state_view_serialises(tmp_path):
    path = _daily(tmp_path / "d.parquet", [{"date": "2026-11-24", **BEAR}])
    (tmp_path / "20261125.jsonl").write_text(json.dumps(_intraday_row("SPY", "10:00")) + "\n")
    v = C.read_market_state(datetime(2026, 11, 25, 10, 20, tzinfo=ET), daily_path=path, intraday_root=tmp_path)
    out = json.loads(json.dumps(v.as_dict()))
    assert out["daily"]["regime"] == "CRISIS" and out["daily"]["stale"] is False
    assert out["intraday"]["SPY"]["range_state"] == "ACTIVE" and out["intraday"]["QQQ"] is None


def test_vote_inputs_are_what_the_fixture_supplies():
    assert set(VOTE_INPUT_COLUMNS) == set(BEAR) == set(CALM)
