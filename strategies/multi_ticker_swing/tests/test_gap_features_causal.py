"""distance_to_gap_above/below must be causal on intraday bars (leak found 2026-11-26).

The old research computation picked each session's gaps against the session's FINAL close,
so an intraday bar could carry a negative distance that revealed where the day would close.
"""
import numpy as np
import pandas as pd

from signals.location_features import add_daily_high_low_gap_features


def _bars() -> pd.DataFrame:
    """Three sessions of 30m bars: a gap up on day 2 (mid 101.5), then day 3 trades through it."""
    rows = []
    def session(day, prices):
        start = pd.Timestamp(f"2026-03-0{day} 09:30", tz="America/New_York")
        for i, p in enumerate(prices):
            rows.append((start + pd.Timedelta(minutes=30 * i), p, p + 0.2, p - 0.2, p))
    session(2, [100.0, 100.5, 100.8, 100.6])          # high 101.0
    session(3, [102.5, 103.0, 103.2, 102.8])          # low 102.3 > 101.0: gap up, mid 101.65
    session(4, [103.0, 102.0, 101.0, 100.0])          # crosses the gap mid during the day
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).set_index("ts")
    df.index = df.index.tz_convert("UTC")
    df["volume"] = 1000.0
    return df


def test_no_negative_gap_distances_intraday():
    out, _ = add_daily_high_low_gap_features(_bars())
    assert (out["distance_to_gap_above"].dropna() >= 0).all()
    assert (out["distance_to_gap_below"].dropna() >= 0).all()


def test_each_bar_equals_a_frame_truncated_at_that_bar():
    """What live computes (a frame ending at the bar) must equal the research value."""
    bars = _bars()
    full, _ = add_daily_high_low_gap_features(bars)
    for t in range(len(bars)):
        part, _ = add_daily_high_low_gap_features(bars.iloc[: t + 1])
        for col in ("distance_to_gap_above", "distance_to_gap_below"):
            assert np.isclose(part[col].iloc[-1], full[col].iloc[t], equal_nan=True), (col, t)


def test_gap_is_above_then_below_as_price_crosses_it():
    out, _ = add_daily_high_low_gap_features(_bars())
    day4 = out[out.index.tz_convert("America/New_York").day == 4]
    mid = (102.3 + 101.0) / 2
    # 103.0 and 102.0 are above the mid: gap below; 101.0 and 100.0 are under it: gap above
    assert np.allclose(day4["distance_to_gap_below"].iloc[:2], (day4["close"].iloc[:2] - mid) / day4["close"].iloc[:2])
    assert np.allclose(day4["distance_to_gap_above"].iloc[2:], (mid - day4["close"].iloc[2:]) / day4["close"].iloc[2:])
    assert day4["distance_to_gap_above"].iloc[:2].isna().all()


# ---------------------------------------------------------------------------
# Retrain audit 2026-12-14: the session gap (gap_pct) and the opening-gap fill rate
# ---------------------------------------------------------------------------

def _gap_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Three sessions of 30m bars; day 2 also has an after-hours 16:00 bar that must not be the close."""
    rows = []
    def session(day, opens, closes, after_hours_close=None):
        start = pd.Timestamp(f"2026-03-0{day} 09:30", tz="America/New_York")
        for i, (o, c) in enumerate(zip(opens, closes)):
            rows.append((start + pd.Timedelta(minutes=30 * i), o, c))
        if after_hours_close is not None:
            rows.append((pd.Timestamp(f"2026-03-0{day} 16:00", tz="America/New_York"), closes[-1], after_hours_close))
    session(2, [100.0, 100.4, 100.9], [100.4, 100.9, 101.0], after_hours_close=105.0)
    session(3, [102.0, 101.5, 101.2], [101.5, 101.2, 100.8])
    session(4, [99.0, 99.5, 100.0], [99.5, 100.0, 100.5])
    df = pd.DataFrame(rows, columns=["ts", "open", "close"]).set_index("ts")
    df.index = df.index.tz_convert("UTC")
    df["high"], df["low"], df["volume"], df["atr_14"] = df[["open", "close"]].max(1), df[["open", "close"]].min(1), 1e3, 0.5
    return df, pd.Series(df.index.tz_convert("America/New_York").date, index=df.index)


def test_gap_pct_is_the_session_open_vs_the_previous_regular_close():
    from strategies.multi_ticker_swing.features.build_features import _add_cat7_gap

    df, sd = _gap_frame()
    out = _add_cat7_gap(df.copy(), sd)
    day = out.index.tz_convert("America/New_York").day
    assert out.loc[day == 2, "gap_pct"].isna().all()                      # no previous session in the frame
    assert np.allclose(out.loc[day == 3, "gap_pct"], 102.0 / 101.0 - 1)  # 101.0 = last REGULAR close, not 105
    assert np.allclose(out.loc[day == 4, "gap_pct"], 99.0 / 100.8 - 1)
    assert np.allclose(out["overnight_ret"].dropna(), out["gap_pct"].dropna())


def test_gap_pct_at_each_bar_equals_a_frame_truncated_at_that_bar():
    from strategies.multi_ticker_swing.features.build_features import _add_cat7_gap

    df, sd = _gap_frame()
    full = _add_cat7_gap(df.copy(), sd)
    for t in range(len(df)):
        part = _add_cat7_gap(df.iloc[: t + 1].copy(), sd.iloc[: t + 1])
        assert np.isclose(part["gap_pct"].iloc[-1], full["gap_pct"].iloc[t], equal_nan=True), t


def test_gap_fill_rate_counts_opening_gaps_that_trade_back():
    """Day k opens above the prior high; it trades back to that high on even days only."""
    rows, prev_high = [], 100.0
    for k in range(12):
        start = pd.Timestamp("2026-02-02 09:30", tz="America/New_York") + pd.tseries.offsets.BDay(k)
        o = prev_high + 1.0
        low = prev_high - 0.1 if k % 2 == 0 else prev_high + 0.5
        for i, (lo, hi) in enumerate([(low, o + 0.5), (o, o + 1.0)]):
            rows.append((start + pd.Timedelta(minutes=30 * i), o, hi, lo, o))
        prev_high = o + 1.0
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).set_index("ts")
    df.index = df.index.tz_convert("UTC")
    out, _ = add_daily_high_low_gap_features(df)
    rate = out.groupby(out.index.tz_convert("America/New_York").date)["gap_fill_rate_20d"].first()
    assert rate.notna().sum() >= 5 and rate.dropna().nunique() > 1      # was always 0
    # day 4 sees the fills of days 1..3 (day 0 has no prior day): odd, even, odd -> 1/3
    assert np.isclose(rate.iloc[4], 1 / 3)
