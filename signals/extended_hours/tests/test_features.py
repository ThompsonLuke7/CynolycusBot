from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from signals.extended_hours.features import aggregate_session_minutes, extended_hours_features

ET = "America/New_York"


def _sessions(n_end: str, n: int) -> list[date]:
    days = pd.bdate_range(end=n_end, periods=n + 5)
    from core.calendar import is_trading_day
    out = [d.date() for d in days if is_trading_day(d.date())]
    return out[-n:]


def _daily(symbol: str, days: list[date], close=100.0, high=101.0, low=99.0, volume=1_000_000.0):
    return pd.DataFrame({"symbol": symbol, "session_date": days, "open": close, "high": high, "low": low,
                         "close": close, "volume": volume})


def _minutes(symbol: str, day: date, start: str, end: str, px: float, vol: float = 1000.0, step: float = 0.0):
    idx = pd.date_range(f"{day} {start}", f"{day} {end}", freq="1min", tz=ET, inclusive="left")
    p = px + step * np.arange(len(idx))
    return pd.DataFrame({"symbol": symbol, "timestamp": idx.tz_convert("UTC"), "open": p, "high": p + 0.5,
                         "low": p - 0.5, "close": p, "volume": vol, "trade_count": 5, "vwap": p})


@pytest.fixture
def setup():
    days = _sessions("2026-11-25", 30)          # ends Wed 11-25; previous session 11-24
    today, prev = days[-1], days[-2]
    daily = _daily("AAA", days)
    minutes = pd.concat([
        _minutes("AAA", prev, "16:00", "18:00", px=102.0, vol=500.0),            # prior evening, +2%
        _minutes("AAA", today, "07:00", "09:30", px=104.0, step=0.01),           # pre-market 07:00-09:29
        _minutes("AAA", today, "09:30", "10:00", px=200.0, vol=9e9),             # regular session: must not leak
    ], ignore_index=True)
    return days, daily, minutes


def test_block_values_and_timing(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes)
    f = extended_hours_features(pre, post, daily)
    row = f[f["session_date"] == days[-1]].iloc[0]
    n_pm = 150
    last = 104.0 + 0.01 * (n_pm - 1)
    assert row["pm_has_data"] and row["pm_bars"] == n_pm and row["pm_volume"] == n_pm * 1000
    assert row["pm_gap_pct"] == pytest.approx(last / 100 - 1)
    assert row["pm_high"] == pytest.approx(last + 0.5) and row["pm_low"] == pytest.approx(103.5)
    assert row["pm_broke_pdh"] == 1.0 and row["pm_broke_pdl"] == 0.0
    assert row["pm_drift_0800"] == pytest.approx(last / (104.0 + 0.01 * 59) - 1)   # 07:59 bar ends 08:00
    assert row["ah_has_data"] and row["ah_return"] == pytest.approx(0.02)
    assert row["ah_volume"] == 119 * 500                  # 16:00 minute = closing auction, not after-hours
    assert row["available_at"] == pd.Timestamp(f"{days[-1]} 09:46", tz=ET).tz_convert("UTC")
    assert row["atr_prior"] == pytest.approx(2.0)


def test_regular_session_bars_never_enter_premarket(setup):
    days, daily, minutes = setup
    pre, _ = aggregate_session_minutes(minutes)
    assert pre["pm_high"].max() < 200                      # the 09:30 bars (px 200) are excluded


def test_earlier_cutoff_excludes_later_premarket(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes, pm_end=time(9, 0))
    f = extended_hours_features(pre, post, daily, pm_end=time(9, 0))
    row = f[f["session_date"] == days[-1]].iloc[0]
    assert row["pm_bars"] == 120                            # 07:00-08:59
    assert row["available_at"] == pd.Timestamp(f"{days[-1]} 09:16", tz=ET).tz_convert("UTC")


def test_after_hours_belongs_to_next_session(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes)
    f = extended_hours_features(pre, post, daily).set_index("session_date")
    assert not f.loc[days[-2], "ah_has_data"]               # the evening of 11-24 is NOT 11-24's feature
    assert f.loc[days[-1], "ah_has_data"]


def test_missing_premarket_is_not_zero(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes)
    f = extended_hours_features(pre, post, daily).set_index("session_date")
    r = f.loc[days[-3]]
    assert not r["pm_has_data"] and r["pm_volume"] == 0
    assert np.isnan(r["pm_gap_pct"]) and np.isnan(r["pm_broke_pdh"]) and np.isnan(r["pm_range_atr"])
    first = f.iloc[0]
    assert np.isnan(first["ah_volume"]) and not first["ah_has_data"]   # no prior session at all


def test_no_lookahead_in_daily_context(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes)
    base = extended_hours_features(pre, post, daily).set_index("session_date")
    shocked = daily.copy()
    shocked.loc[shocked["session_date"] == days[-1], ["high", "volume"]] = [500.0, 9e12]
    alt = extended_hours_features(pre, post, shocked).set_index("session_date")
    cols = ["atr_prior", "adv_prior", "prior_high", "pm_volume_vs_adv", "pm_broke_pdh"]
    pd.testing.assert_series_equal(base.loc[days[-1], cols], alt.loc[days[-1], cols])


def test_relative_volume_uses_previous_sessions_only(setup):
    days, daily, minutes = setup
    extra = pd.concat([_minutes("AAA", d, "08:00", "08:10", px=100.0, vol=100.0) for d in days[-8:-1]])
    pre, post = aggregate_session_minutes(pd.concat([minutes, extra], ignore_index=True))
    f = extended_hours_features(pre, post, daily).set_index("session_date")
    # previous 20 sessions: 7 with 1,000 shares, 13 with 0 -> mean 350
    assert f.loc[days[-1], "pm_volume_rel"] == pytest.approx(150_000 / 350)


def test_duplicate_daily_raises(setup):
    days, daily, minutes = setup
    pre, post = aggregate_session_minutes(minutes)
    with pytest.raises(ValueError, match="duplicate"):
        extended_hours_features(pre, post, pd.concat([daily, daily.tail(1)]))
