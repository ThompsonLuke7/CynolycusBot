"""Momentum scores the last decision bar, not a half-day's after-hours bar (2026-12-30)."""
import pandas as pd

from strategies.momentum_expansion.live import runner


def _bars(*stamps):
    idx = pd.DatetimeIndex([pd.Timestamp(s, tz="America/New_York").tz_convert("UTC") for s in stamps])
    return pd.DataFrame({"close": range(len(idx))}, index=idx)


def test_after_hours_bar_is_trimmed_only_at_the_live_edge(monkeypatch):
    edge = _bars("2026-12-23 14:00", "2026-12-24 10:00", "2026-12-24 14:00")
    monkeypatch.setattr(runner, "load_4h", lambda t: edge)
    assert len(runner.load_4h_for_scoring("AAA")) == 2
    later = _bars("2026-12-24 10:00", "2026-12-24 14:00", "2026-12-28 10:00")
    monkeypatch.setattr(runner, "load_4h", lambda t: later)
    assert len(runner.load_4h_for_scoring("AAA")) == 3        # history, as in the research build
