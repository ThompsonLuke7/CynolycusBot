import numpy as np
import pandas as pd
import pytest

from strategies.big_win_shadow import runner


def _sessions(n=60):
    return pd.bdate_range("2026-01-02", periods=n)


def test_latest_reports_ignore_the_future_and_old_reports(monkeypatch, tmp_path):
    d = pd.Timestamp("2026-08-14")
    e = pd.DataFrame([
        ("AAA", "2026-05-01", 1.0, 0.9), ("AAA", "2026-08-17", 1.0, 2.0),   # the beat lands after the decision
        ("BBB", "2026-08-14", 1.0, 1.1), ("CCC", "2026-03-01", 1.0, 1.1),   # CCC is older than 100 days
    ], columns=["ticker", "available_date", "eps_estimate", "reported_eps"])
    e["available_date"] = pd.to_datetime(e.available_date)
    e["ticker"] = e.ticker.astype(str)
    f = tmp_path / "e.parquet"
    e[e.ticker != "AAA"].to_parquet(f)
    monkeypatch.setattr(runner, "EARNINGS", f)
    got = runner.latest_reports(d, ["AAA", "BBB", "CCC"])
    assert list(got.index) == ["BBB"] and got.surp["BBB"] == 1
    e.to_parquet(f)
    got = runner.latest_reports(d, ["AAA"])
    assert got.empty or got.surp["AAA"] == -1        # never the August 17 beat


def test_stale_earnings_table_is_refused(monkeypatch, tmp_path):
    f = tmp_path / "e.parquet"
    pd.DataFrame(dict(ticker=["AAA"], available_date=[pd.Timestamp("2026-07-01")], eps_estimate=[1.], reported_eps=[2.])).to_parquet(f)
    monkeypatch.setattr(runner, "EARNINGS", f)
    with pytest.raises(RuntimeError, match="stale"):
        runner.latest_reports(pd.Timestamp("2026-08-14"), ["AAA"])


def test_sales_only_keeps_nothing_but_sales():
    doc = {"facts": {"us-gaap": {"Revenues": 1, "GrossProfit": 2}, "dei": {"X": 3}}}
    assert runner.sales_only(doc) == {"facts": {"us-gaap": {"Revenues": 1}, "dei": {}}}


def test_strikes_asked_depend_only_on_price_and_past_volatility():
    w = runner._load("rn_wide_t", "01_fetch_wide.py")
    a = w.asked(100.0, .5, .12)
    k = [np.mean(a[d]) for d in w.DEL]
    assert k == sorted(k) and k[0] > 95              # further out of the money as the delta falls
    assert all(abs(np.log(x / w.k_of(100., .5, .12, d))) < .06 for d in w.DEL for x in a[d])
