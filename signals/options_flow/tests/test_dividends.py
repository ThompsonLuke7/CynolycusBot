from __future__ import annotations

import pandas as pd
import pytest

from signals.options_flow import dividends as divs

pytestmark = pytest.mark.safe


class _Client:
    """Two pages of Alpaca's cash_dividends shape, with a CUSIP row that must be dropped."""

    def __init__(self):
        self.calls = []

    def get_corporate_actions(self, **params):
        self.calls.append(params)
        if "page_token" not in params:
            return {"corporate_actions": {"cash_dividends": [
                {"symbol": "UNH", "ex_date": "2026-12-07", "record_date": "2026-12-07", "payable_date": "2026-12-15",
                 "rate": 2.32, "special": False},
                {"symbol": "09175M705", "ex_date": "2026-11-30", "record_date": "2026-11-30",
                 "payable_date": "2026-12-10", "rate": 0.2, "special": False}]}, "next_page_token": "p2"}
        return {"corporate_actions": {"cash_dividends": [
            {"symbol": "WMT", "ex_date": "2026-12-11", "record_date": "2026-12-11", "payable_date": "2027-01-04",
             "rate": 0.2475, "special": False}]}, "next_page_token": None}


def test_refresh_pages_drops_cusips_and_keeps_the_latest_fetch(tmp_path):
    from datetime import date

    path = tmp_path / "div.parquet"
    client = _Client()
    divs.refresh(client, path, back_days=10, ahead_days=20, today=date(2026, 12, 8))
    merged = divs.refresh(client, path, back_days=10, ahead_days=20, today=date(2026, 12, 8))

    assert [c.get("page_token") for c in client.calls] == [None, "p2", None, "p2"]
    assert client.calls[0]["start"] == "2026-11-28" and client.calls[0]["end"] == "2026-12-28"
    assert sorted(merged["symbol"]) == ["UNH", "WMT"]  # one row each after two fetches; no CUSIP


def test_ex_dividend_next_session_and_dividend_play():
    dividends = pd.DataFrame({"symbol": ["UNH", "UNH"], "ex_date": ["2026-12-07", "2026-12-07"],
                              "rate": [2.32, 1.0], "special": [False, True]})
    symbols = pd.Series(["UNH", "UNH", "MSFT"])
    days = pd.Series(["2026-12-04", "2026-12-07", "2026-12-04"])  # Friday -> Monday ex-date counts

    rate = divs.ex_dividend_next_session(dividends, symbols, days)
    assert rate.iloc[0] == pytest.approx(3.32) and rate.iloc[1:].isna().all()

    play = divs.dividend_play(pd.Series(["C", "C", "C", "P"]), pd.Series([250.0, 250.0, 340.0, 400.0]),
                              pd.Series([330.0] * 4), pd.Series([80.5, 85.0, 1.0, 70.5]), pd.Series([3.32] * 4))
    # deep ITM call with $0.50 time value < $3.32 dividend; $5 time value is not; OTM call and put are not
    assert play.tolist() == [True, False, False, False]
