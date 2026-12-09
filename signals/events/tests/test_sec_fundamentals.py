import pandas as pd

from signals.events.sec_earnings_releases import earnings_8ks, pick_exhibit
from signals.events.sec_fundamentals import extract_quarterly_facts


def _fact(start, end, val, filed, form="10-Q", accn="a"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "accn": accn}


def _facts(tag, rows):
    return {"facts": {"us-gaap": {tag: {"units": {"USD": rows}}}}}


def test_first_reported_value_wins_over_restatement():
    cf = _facts("Revenues", [
        _fact("2024-01-01", "2024-03-31", 100.0, "2024-05-01", accn="q1"),
        # Same period re-reported (restated) a year later as a comparative.
        _fact("2024-01-01", "2024-03-31", 90.0, "2025-05-01", accn="q1_next_year"),
    ])
    out = extract_quarterly_facts(cf, "TST", "0000000001")
    row = out[out["metric"] == "revenue"].iloc[0]
    assert row["value"] == 100.0
    assert row["available_at"] == pd.Timestamp("2024-05-01")


def test_q4_derived_from_annual_and_available_at_10k_filing():
    cf = _facts("Revenues", [
        _fact("2024-01-01", "2024-03-31", 10.0, "2024-05-01"),
        _fact("2024-04-01", "2024-06-30", 20.0, "2024-08-01"),
        _fact("2024-07-01", "2024-09-30", 30.0, "2024-11-01"),
        _fact("2024-01-01", "2024-12-31", 100.0, "2025-02-20", form="10-K"),
    ])
    out = extract_quarterly_facts(cf, "TST", "0000000001")
    q4 = out[out["derived"]]
    assert len(q4) == 1
    assert q4.iloc[0]["value"] == 40.0
    assert q4.iloc[0]["available_at"] == pd.Timestamp("2025-02-20")
    assert q4.iloc[0]["period_end"] == pd.Timestamp("2024-12-31")


def test_higher_priority_tag_wins_within_one_filing():
    cf = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [_fact("2024-01-01", "2024-03-31", 5.0, "2024-05-01")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {"USD": [_fact("2024-01-01", "2024-03-31", 7.0, "2024-05-01")]}},
    }}}
    out = extract_quarterly_facts(cf, "TST", "0000000001")
    assert out[out["metric"] == "revenue"]["value"].tolist() == [7.0]


def test_earliest_filing_wins_across_tags():
    # NVDA shape: the 10-Q used Revenues; the ASC 606 tag first carried the quarter as a
    # comparative in the 10-K ~15 months later. The quarter was known at the 10-Q date.
    cf = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [_fact("2017-07-31", "2017-10-29", 2636.0, "2017-11-21")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {"USD": [_fact("2017-07-31", "2017-10-29", 2636.0, "2019-02-21", form="10-K")]}},
    }}}
    row = extract_quarterly_facts(cf, "TST", "0000000001").query("metric == 'revenue'").iloc[0]
    assert row["available_at"] == pd.Timestamp("2017-11-21")
    assert row["tag"] == "Revenues"


def test_earnings_8k_filter_and_exhibit_pick():
    filings = pd.DataFrame({
        "form": ["8-K", "8-K", "10-Q", "8-K"],
        "items": ["2.02,9.01", "5.02", "", "2.02"],
        "filingDate": ["2024-05-01", "2024-05-02", "2024-05-03", "2015-01-01"],
        "accessionNumber": ["a", "b", "c", "d"],
    })
    assert earnings_8ks(filings)["accessionNumber"].tolist() == ["a"]
    items = [{"name": "nvda-20240522.htm"}, {"name": "q1fy25pr-ex99_2.htm"},
             {"name": "q1fy25pr-ex99_1.htm"}, {"name": "R1.htm"}]
    assert pick_exhibit(items) == "q1fy25pr-ex99_1.htm"
    assert pick_exhibit([{"name": "cover.htm"}]) is None


# --- extract_pit_facts: cash-flow YTD differencing, balance-sheet instants, share counts ---------------
from signals.events.sec_fundamentals import extract_pit_facts  # noqa: E402


def _instant(end, val, filed, form="10-Q", accn="a"):
    return {"end": end, "val": val, "filed": filed, "form": form, "accn": accn}


def test_cash_flow_quarters_from_year_to_date_differences():
    # 10-Q cash-flow statements report year-to-date totals: Q1 (3m), H1 (6m), 9M; the 10-K the year.
    cf = _facts("NetCashProvidedByUsedInOperatingActivities", [
        _fact("2024-01-01", "2024-03-31", 10.0, "2024-05-01", accn="q1"),
        _fact("2024-01-01", "2024-06-30", 25.0, "2024-08-01", accn="q2"),
        _fact("2024-01-01", "2024-09-30", 45.0, "2024-11-01", accn="q3"),
        _fact("2024-01-01", "2024-12-31", 70.0, "2025-02-20", form="10-K", accn="k"),
    ])
    out = extract_pit_facts(cf, "0000000001").query("metric == 'cfo'").set_index("period_end")
    assert out["value"].tolist() == [10.0, 15.0, 20.0, 25.0]
    assert out["derived"].tolist() == [False, True, True, True]
    assert out.loc[pd.Timestamp("2024-06-30"), "available_at"] == pd.Timestamp("2024-08-01")
    assert out.loc[pd.Timestamp("2024-12-31"), "available_at"] == pd.Timestamp("2025-02-20")
    assert out.loc[pd.Timestamp("2024-09-30"), "period_start"] == pd.Timestamp("2024-07-01")


def test_direct_quarter_wins_tie_and_earlier_derivation_wins_otherwise():
    cf = _facts("Revenues", [
        _fact("2024-01-01", "2024-03-31", 10.0, "2024-05-01"),
        _fact("2024-04-01", "2024-06-30", 21.0, "2024-08-01"),       # direct Q2
        _fact("2024-01-01", "2024-06-30", 30.0, "2024-08-01"),       # H1 -> derived Q2 = 20, same day
        _fact("2024-01-01", "2024-09-30", 60.0, "2024-11-01"),       # 9M -> derived Q3 = 30 (Nov)
        _fact("2024-07-01", "2024-09-30", 31.0, "2025-02-20", form="10-K"),  # direct Q3 only later
    ])
    out = extract_pit_facts(cf, "0000000001").query("metric == 'revenue'").set_index("period_end")
    assert out.loc[pd.Timestamp("2024-06-30"), "value"] == 21.0
    assert not out.loc[pd.Timestamp("2024-06-30"), "derived"]
    assert out.loc[pd.Timestamp("2024-09-30"), "value"] == 30.0
    assert out.loc[pd.Timestamp("2024-09-30"), "available_at"] == pd.Timestamp("2024-11-01")


def test_balance_sheet_instant_first_reported_and_duration_facts_ignored():
    cf = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [
        _instant("2024-12-31", 500.0, "2025-02-20", form="10-K", accn="k"),
        _instant("2024-12-31", 480.0, "2025-05-01", accn="q1_comparative"),   # restated comparative
        _instant("2025-03-31", 520.0, "2025-05-01", accn="q1"),
        _fact("2025-01-01", "2025-03-31", 999.0, "2025-05-01"),               # has a start: not an instant
    ]}}}}}
    out = extract_pit_facts(cf, "0000000001").query("metric == 'total_assets'")
    assert out["value"].tolist() == [500.0, 520.0]
    assert out["available_at"].tolist() == [pd.Timestamp("2025-02-20"), pd.Timestamp("2025-05-01")]
    assert out["kind"].unique().tolist() == ["instant"]
    assert out["period_start"].isna().all()


def test_diluted_shares_use_share_units_and_full_year_fallback_for_q4():
    rows = [
        _fact("2024-01-01", "2024-03-31", 100.0, "2024-05-01"),
        _fact("2024-04-01", "2024-06-30", 102.0, "2024-08-01"),
        _fact("2024-07-01", "2024-09-30", 104.0, "2024-11-01"),
        _fact("2024-01-01", "2024-12-31", 103.0, "2025-02-20", form="10-K"),
    ]
    cf = {"facts": {"us-gaap": {"WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": rows}}}}}
    out = extract_pit_facts(cf, "0000000001").query("metric == 'shares_diluted'")
    assert out["value"].tolist() == [100.0, 102.0, 104.0, 103.0]   # never differenced
    assert out["derived"].tolist() == [False, False, False, True]
