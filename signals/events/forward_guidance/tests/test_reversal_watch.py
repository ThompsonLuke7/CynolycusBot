from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from signals.events.forward_guidance.features.guidance_language import (
    annual_ranges,
    classify_guidance,
    classify_range_revision,
    compare_annual_ranges,
)


def test_range_revisions_distinguish_narrowing_and_widening():
    assert classify_range_revision(1.73, 1.77, 1.74, 1.76) == "narrowed"
    assert classify_range_revision(10.75, 11.00, 10.85, 11.00) == "raised"
    assert classify_range_revision(10.0, 11.0, 9.5, 11.5) == "widened"
    assert classify_range_revision(10.0, 11.0, 9.5, 11.0) == "lowered"
    assert classify_range_revision(10.0, 11.0, 10.0, 11.0) == "unchanged"
    with pytest.raises(ValueError, match="ordered"):
        classify_range_revision(2, 1, 1, 2)
from signals.events.forward_guidance.reversal_watch import (
    close_timestamp,
    guidance_at_cutoff,
    reaction,
    recovery,
    watch_class,
)


def test_guidance_language_distinguishes_periods_and_historical_claims():
    label, evidence = classify_guidance(
        "Raises FY26 Total Revenue and Non-GAAP EPS Targets &#8226; Lowers next quarter guidance. "
        "We previously raised Q2 guidance. We may lower full-year guidance. "
        "If conditions improve, we might raise the outlook. Sales rose 12%."
    )
    assert label == "mixed"
    assert [(e.direction, e.period) for e in evidence] == [("raised", "full_year"), ("lowered", "quarter")]
    assert classify_guidance("We suspended our guidance.")[0] == "withdrawn"
    label, [headline] = classify_guidance(
        "Second Quarter Results Lowers fiscal year 2026 financial guidance due to lower U.S. demand."
    )
    assert (label, headline.period) == ("lowered", "full_year")
    _, [headline] = classify_guidance("Management raised guidance for the full year.")
    assert headline.period == "full_year"
    assert classify_guidance("Revenue rose, and demand may increase.")[0] == "no_revision_detected"


def test_annual_ranges_compare_same_year_and_basis_only():
    old = annual_ranges(
        "For fiscal 2026, we expect net revenue to be in the range of $9.8 billion to $10 billion. "
        "Adjusted EPS is expected to be in the range of $4.00 to $4.20 for the year."
    )
    new = annual_ranges(
        "For the second quarter of 2026, we expect net revenue to be $2 billion to $2.2 billion. "
        "For 2026, we now expect net revenue to be $9,300 million to $9,500 million. "
        "GAAP EPS is now expected to be $2.30 to $2.40 for the year. "
        "For 2027, we expect net revenue to be $11 billion to $12 billion."
    )
    [revenue] = compare_annual_ranges(new, old)
    assert revenue["fiscal_year"] == 2026
    assert revenue["prior_low"] == 9800
    assert revenue["low"] == 9300
    assert revenue["midpoint_change_pct"] == pytest.approx(-5.050505)


def test_guidance_uses_only_filed_exhibits_and_cut_can_override_eps_beat(tmp_path):
    symbol_dir = tmp_path / "XYZ"
    symbol_dir.mkdir()
    for accession, value in [("1", "10"), ("2", "9")]:
        with gzip.open(symbol_dir / f"{accession}.txt.gz", "wt") as f:
            f.write(f"For 2026, we expect net revenue to be ${value} billion to ${value} billion.")
    prior = pd.DataFrame([{"ticker": "XYZ", "cik": "0001", "accession": "1", "exhibit": "ex99.htm",
                           "acceptance_ts": pd.Timestamp("2026-02-20T22:30:00Z")}])
    current = prior.assign(accession="2", acceptance_ts=pd.Timestamp("2026-05-20T21:30:00Z"))
    day = pd.Timestamp("2026-05-20")
    assert guidance_at_cutoff(current, prior, tmp_path, close_timestamp(day))["text_status"] == "exhibit_pending"
    cutoff = close_timestamp(day + pd.Timedelta(days=1))
    result = guidance_at_cutoff(current, prior, tmp_path, cutoff)
    assert result["guidance_direction"] == "lowered"
    assert json.loads(result["annual_guidance_revisions"])[0]["midpoint_change_pct"] == -10
    assert watch_class(-8, 0.05, result["guidance_direction"]) == "downside_review"
    assert watch_class(-8, 0.05, "raised") == "reversal_review"
    assert watch_class(-8, 0.05, None) == "needs_context"


def test_reaction_severity_uses_only_bars_through_reaction_day():
    sessions = pd.bdate_range("2026-05-01", periods=24)
    benchmark = pd.Series(100.0, index=sessions)
    stock = pd.Series(100 + np.sin(np.arange(24)) * 2, index=sessions)
    stock.iloc[21:23] = [90, 70]
    observed = reaction(stock, benchmark, sessions[21])
    assert observed["reaction_vol_units"] < -4
    stock.iloc[22:] = [150, 150]
    assert reaction(stock, benchmark, sessions[21]) == observed


def test_recovery_handles_censoring_and_uses_session_closes():
    days = pd.bdate_range("2026-05-01", periods=8)
    closes = pd.Series([100, 90, 93, 100, 98, 98, 98, 98], index=days)
    benchmark = pd.Series(100.0, index=days)
    result = recovery(closes, benchmark, days[1], pd.NaT, 100)
    assert result["outcome_first_recovery"] == days[3]
    assert result["outcome_recovered_by_5d"] is True
    assert result["outcome_last_vs_pre_report_pct"] == pytest.approx(-2)
    for truncated, next_report in [(closes, days[3]), (closes.drop(days[3]), pd.NaT)]:
        result = recovery(truncated, benchmark, days[1], next_report, 100)
        assert pd.isna(result["outcome_first_recovery"])
        assert pd.isna(result["outcome_recovered_by_5d"])
        assert result["outcome_sessions_observed"] == 1


def test_early_close_timestamp():
    assert close_timestamp(pd.Timestamp("2026-11-27")) == pd.Timestamp("2026-11-27T18:00:00Z")
