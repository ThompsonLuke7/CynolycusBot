from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from signals.market_regime.scheduled_events import classify, event_context, events_for

ET = ZoneInfo("America/New_York")


@pytest.fixture()
def cal(tmp_path):
    rows = [
        ("Fed Interest Rate Decision", "2026-12-09T19:00:00Z", "1"),
        ("Fed Press Conference", "2026-12-09T19:30:00Z", "1"),
        ("Existing Home Sales", "2026-12-09T15:00:00Z", "1"),
        ("MBA Mortgage Applications", "2026-12-09T12:00:00Z", "-1"),   # low importance: ignored
        ("Inflation Rate YoY", "2026-12-10T13:30:00Z", "1"),
        ("Core PCE Price Index MoM", "2026-12-23T13:30:00Z", "1"),
    ]
    df = pd.DataFrame(rows, columns=["event", "event_date", "importance"]).assign(country="US", actual=None)
    p = tmp_path / "cal.parquet"
    df.to_parquet(p)
    return p


def test_classify_tiers():
    assert classify("Fed Interest Rate Decision") == ("big", "FOMC")
    assert classify("Interest Rate") == ("big", "FOMC")
    assert classify("Non Farm Payrolls") == ("elevated", "jobs report")
    assert classify("Non Farm Payrolls Annual Revision Prel")[0] == "listed"
    assert classify("Core PCE Price Index MoM") == ("elevated", "PCE")
    assert classify("GDP Growth Rate QoQ Adv") == ("elevated", "GDP")
    assert classify("Inflation Rate YoY") == ("listed", "Inflation Rate YoY")
    assert classify("FOMC Minutes")[0] == "listed"


def test_fomc_day_context_before_and_after(cal):
    before = event_context(datetime(2026, 12, 9, 11, 0, tzinfo=ET), path=cal)
    assert [e.name for e in before.events] == ["Existing Home Sales", "Fed Interest Rate Decision", "Fed Press Conference"]
    assert before.next_big_or_elevated.group == "FOMC"
    assert before.minutes_to_next_big_or_elevated == pytest.approx(180.0)
    assert before.after_big_event is False and before.calendar_covers_session is True
    after = event_context(datetime(2026, 12, 9, 14, 10, tzinfo=ET), path=cal)
    assert after.after_big_event is True
    assert after.next_event.name == "Fed Press Conference"


def test_fomc_fallback_when_calendar_missing(tmp_path):
    events, covers = events_for(date(2026, 12, 9), path=tmp_path / "missing.parquet")
    assert covers is False
    assert len(events) == 1 and events[0].tier == "big" and events[0].at.hour == 14


def test_naive_time_rejected(cal):
    with pytest.raises(ValueError):
        event_context(datetime(2026, 12, 9, 11, 0), path=cal)
