"""The macro calendar holds the published release dates, not date rules.

Until 2026-12-14 NFP was "first Friday" and CPI "weekday nearest the 12th": the jobs report landed
on New Year's Day 2021 and 2027 (BLS released 01-08 both times), and the rules were wrong in 27
and 114 of the 144 months of 2015-2026.
"""
from __future__ import annotations

import logging

import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar

from signals.events.economic_calendar import (
    CPI_EVENT,
    EVENT_SCHEDULES,
    FOMC_EVENT,
    NFP_EVENT,
    build_economic_calendar,
)

pytestmark = pytest.mark.safe


def _dates(event: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(EVENT_SCHEDULES[event]))


def test_jobs_report_is_never_on_new_years_day():
    nfp = set(_dates(NFP_EVENT))
    assert pd.Timestamp("2021-01-08") in nfp and pd.Timestamp("2021-01-01") not in nfp
    assert pd.Timestamp("2027-01-08") in nfp and pd.Timestamp("2027-01-01") not in nfp


@pytest.mark.parametrize("event", [NFP_EVENT, CPI_EVENT, FOMC_EVENT])
def test_no_release_on_a_weekend_or_federal_holiday_and_no_duplicates(event):
    d = _dates(event)
    holidays = USFederalHolidayCalendar().holidays(d.min(), d.max())
    assert not (d.weekday >= 5).any()
    assert not d.isin(holidays).any()
    assert d.is_monotonic_increasing and not d.duplicated().any()


@pytest.mark.parametrize("event, skipped_month", [(NFP_EVENT, "2025-10"), (CPI_EVENT, "2025-11")])
def test_one_monthly_report_per_month_except_the_2025_appropriations_lapse(event, skipped_month):
    """BLS published no October 2025 report; the late September report took the next free month."""
    d = _dates(event)
    per_month = pd.Series(1, index=d.to_period("M")).groupby(level=0).sum()
    months = pd.period_range("2015-01", "2027-12", freq="M")
    counts = per_month.reindex(months, fill_value=0)
    assert set(counts[counts == 0].index.astype(str)) == {skipped_month}
    assert counts.max() == 1


def test_build_keeps_the_window_and_schema():
    cal = build_economic_calendar(start="2026-01-01", forward_months=3, today=pd.Timestamp("2026-12-14"))
    assert list(cal.columns) == ["date", "event", "impact", "country"]
    assert cal["date"].min() >= pd.Timestamp("2026-01-01")
    assert cal["date"].max() <= pd.Timestamp("2027-03-14")
    assert cal["date"].is_monotonic_increasing
    nxt = cal[cal["date"] >= "2026-12-14"].groupby("event")["date"].min()
    assert nxt[NFP_EVENT] == pd.Timestamp("2027-01-08")
    assert nxt[CPI_EVENT] == pd.Timestamp("2027-01-13")
    assert nxt[FOMC_EVENT] == pd.Timestamp("2027-01-27")


def test_build_warns_once_a_schedule_runs_out(caplog):
    with caplog.at_level(logging.WARNING, logger="signals.events.economic_calendar"):
        build_economic_calendar(today=pd.Timestamp("2026-12-14"))
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="signals.events.economic_calendar"):
        build_economic_calendar(today=pd.Timestamp("2027-11-01"))
    warned = " ".join(r.getMessage() for r in caplog.records)
    assert all(e in warned for e in (NFP_EVENT, CPI_EVENT, FOMC_EVENT))
