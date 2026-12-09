import numpy as np
import pandas as pd
import pytest

from strategies.momentum_expansion.features.hourly_block import FEATURES, hourly_block

TZ = "America/New_York"
ENDS = ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00"]
STARTS = ["09:30"] + ENDS[:-1]


def _bars(days, rng):
    rows = []
    px = 100.0
    for d in days:
        px *= 1 + rng.normal(scale=0.01)               # overnight gap
        for s, e in zip(STARTS, ENDS):
            o = px
            c = o * (1 + rng.normal(scale=0.004))
            rows.append({"timestamp": pd.Timestamp(f"{d} {s}", tz=TZ).tz_convert("UTC"),
                         "bar_end": pd.Timestamp(f"{d} {e}", tz=TZ).tz_convert("UTC"),
                         "open": o, "high": max(o, c) * 1.001, "low": min(o, c) * 0.999, "close": c,
                         "volume": 1000.0 + rng.integers(0, 500)})
            px = c
    return pd.DataFrame(rows)


def _daily(bars):
    s = bars.assign(session=bars["timestamp"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d"))
    d = s.groupby("session").agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    d.index = pd.to_datetime(d.index)
    return d


def test_values_and_causality():
    rng = np.random.default_rng(0)
    days = [str(x.date()) for x in pd.bdate_range("2024-01-02", periods=40)]
    bars = _bars(days, rng)
    out = hourly_block(bars, _daily(bars))
    assert list(out.columns) == FEATURES and len(out) == len(bars)
    last_day = bars[bars["timestamp"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d") == days[-1]].reset_index(drop=True)
    o = out.loc[pd.DatetimeIndex(last_day["bar_end"])]
    assert o["h_minutes"].tolist() == [30, 90, 150, 210, 270, 330, 390]
    # range position and running range use only bars up to the decision
    hi, lo = last_day["high"].cummax(), last_day["low"].cummin()
    np.testing.assert_allclose(o["h_range_pos"], (last_day["close"] - lo) / (hi - lo))
    # changing the LAST bar of the day must not move any earlier decision's features
    bars2 = bars.copy()
    i = bars2.index[-1]
    bars2.loc[i, ["high", "close"]] = bars2.loc[i, "close"] * 1.2
    out2 = hourly_block(bars2, _daily(bars))     # same (lagged) daily inputs
    pd.testing.assert_frame_equal(out.iloc[:-1], out2.iloc[:-1])


def test_daily_inputs_are_lagged_one_session():
    rng = np.random.default_rng(1)
    days = [str(x.date()) for x in pd.bdate_range("2024-01-02", periods=30)]
    bars = _bars(days, rng)
    daily = _daily(bars)
    out = hourly_block(bars, daily)
    daily2 = daily.copy()
    daily2.iloc[-1] = daily2.iloc[-1] * 3          # today's daily bar (not known intraday)
    pd.testing.assert_frame_equal(out, hourly_block(bars, daily2))
    prev_close = daily["close"].iloc[-2]                # the previous session's close
    first_today, first_bar = out.iloc[-7], bars.iloc[-7]
    # ATR cancels in the ratio: (close - prior) / (open - prior)
    assert np.isfinite(first_today["h_gap_atr"]) and first_today["h_gap_atr"] != 0
    assert first_today["h_ret_prev_atr"] / first_today["h_gap_atr"] == pytest.approx(
        (first_bar["close"] - prev_close) / (first_bar["open"] - prev_close))


def test_time_of_day_volume_norm_uses_prior_sessions_only():
    rng = np.random.default_rng(2)
    days = [str(x.date()) for x in pd.bdate_range("2024-01-02", periods=30)]
    bars = _bars(days, rng)
    bars["volume"] = 1000.0
    out = hourly_block(bars, _daily(bars))
    assert out["h_vol_tod"].iloc[-7:].round(6).tolist() == [1.0] * 7
    bars.loc[bars.index[-1], "volume"] = 8000.0       # the day's last bar: only its own row moves
    out2 = hourly_block(bars, _daily(bars))
    assert out2["h_vol_tod"].iloc[-1] > 1.5 and out2["h_vol_tod"].iloc[-2] == pytest.approx(1.0)
