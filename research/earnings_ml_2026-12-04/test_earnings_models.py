import pandas as pd
import pytest

from earnings_models import TASKS, join_transcripts, require_device, split_rows, task_rows, xgb_classifier
from signals.events.forward_guidance.features.management_reasons import management_reasons, reason_features
from signals.events.forward_guidance.ml_export import guidance_features, price_inputs, release_context


def test_clocks_and_transcript_availability():
    ts = pd.Timestamp("2025-03-06 13:00Z")
    opening = pd.Timestamp("2025-03-06 14:30Z")
    close = pd.Timestamp("2025-03-06 21:00Z")
    panel = pd.DataFrame({"ticker": ["TEST"], "report_ts": [ts], "release_available_at": [ts],
                          "open_at": [opening], "reaction_at": [close], "open_gap": [-0.09],
                          "open_gap_xs": [-0.08], "intraday_xs": [0.01], "reaction_pct": [-8],
                          "reaction_session": [pd.Timestamp("2025-03-06")], "outcome_recovered_by_5d": [1],
                          "outcome_sessions_observed": [5],
                          "label_end_5d": [pd.Timestamp("2025-03-13")]})
    transcripts = pd.DataFrame({"ticker": ["TEST"], "report_ts": [ts], "transcript_available_at": [opening],
                                "transcript_text": ["We cut guidance following weak demand."]})
    result = join_transcripts(panel, transcripts)
    assert task_rows(result, TASKS[0], transcripts=True).empty
    assert task_rows(result, TASKS[1], transcripts=True).empty
    assert task_rows(result, TASKS[2], transcripts=True).target.to_list() == [1]
    assert task_rows(result.assign(outcome_sessions_observed=4), TASKS[2]).empty
    assert "open_gap_xs" not in TASKS[0].features
    assert "intraday_xs" not in TASKS[1].features
    assert task_rows(result.assign(release_available_at=opening), TASKS[0]).empty
    with pytest.raises(ValueError, match="timezone-aware"):
        join_transcripts(panel, transcripts.assign(transcript_available_at=opening.tz_localize(None)))


def test_split_censors_windows_that_cross_rollovers():
    rows = pd.DataFrame({"reaction_session": pd.to_datetime(["2022-12-27", "2022-12-28", "2023-01-03"]),
                         "label_end": pd.to_datetime(["2022-12-30", "2023-01-04", "2023-01-09"])})
    splits = split_rows(rows)
    assert splits["train"].index.to_list() == [0]
    assert splits["validation"].index.to_list() == [2]


def test_prior_features_are_invariant_to_reaction_close():
    days = pd.bdate_range("2024-01-01", periods=32)
    spy = pd.DataFrame({"open": 99.0, "close": 100.0, "volume": 500_000.0}, index=days)
    stock = spy.copy()
    stock.loc[days[-1], ["open", "close"]] = [90, 95]
    before = price_inputs(stock, spy).iloc[-1]
    stock.loc[days[-1], "close"] = 60
    after = price_inputs(stock, spy).iloc[-1]
    pd.testing.assert_series_equal(before.filter(regex="^prior|^open_gap"), after.filter(regex="^prior|^open_gap"))
    assert before.intraday_xs > after.intraday_xs


def test_release_context_and_guidance_periods():
    text = "Management cut guidance because of weaker demand. This press release contains forward-looking statements."
    assert "weaker demand" in release_context(text)
    assert "forward-looking statements" not in release_context(text)
    features = guidance_features('[{"period":"quarter","direction":"lowered"}]', "[]")
    assert features["guidance_quarter_lowered"] == 1 and features["guidance_full_year_lowered"] == 0


def test_reason_extraction_distinguishes_management_attribution_and_duration():
    reasons = management_reasons(
        "We lowered our full-year guidance due to a one-time restructuring charge and persistent weak demand. "
        "Financing costs rose during the quarter. We may lower guidance due to tariffs. "
        "This press release contains forward-looking statements. We cut guidance due to FX."
    )
    assert {(r.reason, r.duration) for r in reasons} >= {("restructuring", "temporary"), ("demand", "persistent")}
    flags = reason_features(reasons)
    assert flags["reason_cut_temporary"] == flags["reason_cut_persistent"] == 1
    assert flags["reason_currency"] == flags["reason_financing"] == flags["reason_policy"] == 0


def test_reason_can_follow_guidance_and_stays_unknown_when_duration_is_missing():
    [reason] = management_reasons("Our guidance was lowered because of foreign exchange.")
    assert (reason.reason, reason.duration, reason.direction) == ("currency", "unstated", "lowered")
    assert management_reasons("Guidance does not reflect any potential tariff refunds.") == []
    assert management_reasons("We are raising EPS guidance. Restructuring charges increased.") == []
    assert management_reasons("Our results came in below prior guidance due to margins.") == []


def test_gpu_mode_rejects_a_cpu_booster():
    cpu = xgb_classifier("cpu", n_estimators=1).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    with pytest.raises(RuntimeError, match="trained on cpu"):
        require_device(cpu, "cuda")
