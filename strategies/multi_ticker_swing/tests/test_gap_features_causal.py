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
