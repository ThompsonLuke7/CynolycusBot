from datetime import date, time

import pandas as pd
import pytest

from core.session_bars import CLOCKS, label_sessions, regular_session_bars

ET = "America/New_York"


def _bars(stamps, minutes=None, symbol=None, base=100.0):
    ts = pd.DatetimeIndex([pd.Timestamp(s, tz=ET) for s in stamps]).tz_convert("UTC")
    df = pd.DataFrame({"timestamp": ts, "open": base, "high": base + 1, "low": base - 1, "close": base,
                       "volume": 10.0})
    if minutes is not None:
        df["bar_end"] = df["timestamp"] + pd.to_timedelta(minutes, unit="m")
    if symbol is not None:
        df["symbol"] = symbol
    return df


def _day_30m(day: str, close: str = "16:00", base: float = 100.0):
    """30-minute bars 04:00 .. close+4h with a rising close so open/close order is checkable."""
    idx = pd.date_range(f"{day} 04:00", f"{day} 19:30", freq="30min", tz=ET)
    end_post = pd.Timestamp(f"{day} {close}", tz=ET) + pd.Timedelta(hours=4)
    idx = idx[idx < end_post]
    n = len(idx)
    px = base + pd.Series(range(n), dtype=float)
    return pd.DataFrame({"timestamp": idx.tz_convert("UTC"), "open": px - 0.5, "high": px + 1, "low": px - 1,
                         "close": px, "volume": 100.0, "vwap": px})


def test_segments_normal_day_and_bounds():
    b = _bars(["2026-11-30 03:59", "2026-11-30 04:00", "2026-11-30 09:29", "2026-11-30 09:30",
               "2026-11-30 15:59", "2026-11-30 16:00", "2026-11-30 19:59", "2026-11-30 20:00"])
    lab = label_sessions(b, bar_minutes=1)
    local = lab["timestamp"].dt.tz_convert(ET).dt.strftime("%H:%M").tolist()
    assert local == ["04:00", "09:29", "09:30", "15:59", "16:00", "19:59"]
    assert lab["segment"].tolist() == ["pre", "pre", "rth", "rth", "post", "post"]
    assert lab.attrs["dropped_outside_hours"] == 2
    assert set(lab["session_date"]) == {date(2026, 11, 30)}


def test_early_close_moves_after_hours():
    b = _bars(["2026-11-27 12:59", "2026-11-27 13:00", "2026-11-27 16:59", "2026-11-27 17:00"])
    lab = label_sessions(b, bar_minutes=1)
    assert lab["segment"].tolist() == ["rth", "post", "post"]


def test_non_trading_day_dropped_and_counted():
    b = _bars(["2026-11-28 10:00", "2026-11-26 10:00", "2026-11-30 10:00"])   # Sat, Thanksgiving, Mon
    lab = label_sessions(b, bar_minutes=1)
    assert len(lab) == 1 and lab.attrs["dropped_non_trading_day"] == 2


def test_straddling_bar_raises():
    with pytest.raises(ValueError, match="straddle"):
        label_sessions(_bars(["2026-11-30 09:00"]), bar_minutes=60)


def test_duplicates_raise_but_not_across_symbols():
    a = _bars(["2026-11-30 10:00"], symbol="A")
    with pytest.raises(ValueError, match="duplicate"):
        label_sessions(pd.concat([a, a]), bar_minutes=1, by="symbol")
    two = pd.concat([a, _bars(["2026-11-30 10:00"], symbol="B")])
    assert len(label_sessions(two, bar_minutes=1, by="symbol")) == 2


@pytest.mark.parametrize("clock,starts,ends", [
    ("4h", ["09:30", "14:00"], ["14:00", "16:00"]),
    ("2h", ["09:30", "12:00", "14:00"], ["12:00", "14:00", "16:00"]),
    ("1h", ["09:30", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00"],
     ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00"]),
    ("1d", ["09:30"], ["16:00"]),
])
def test_clock_bars_full_day(clock, starts, ends):
    lab = label_sessions(_day_30m("2026-11-30"), bar_minutes=30)
    out = regular_session_bars(lab, clock)
    fmt = lambda s: s.dt.tz_convert(ET).dt.strftime("%H:%M").tolist()  # noqa: E731
    assert fmt(out["timestamp"]) == starts and fmt(out["bar_end"]) == ends
    rth = lab[lab["segment"] == "rth"]
    assert out["volume"].sum() == rth["volume"].sum()          # every regular sub-bar, nothing else
    assert out["open"].iloc[0] == rth["open"].iloc[0] and out["close"].iloc[-1] == rth["close"].iloc[-1]
    assert out["high"].max() == rth["high"].max() and out["low"].min() == rth["low"].min()


def test_clock_bars_early_close():
    lab = label_sessions(_day_30m("2026-11-27", close="13:00"), bar_minutes=30)
    fmt = lambda s: s.dt.tz_convert(ET).dt.strftime("%H:%M").tolist()  # noqa: E731
    four = regular_session_bars(lab, "4h")
    assert fmt(four["timestamp"]) == ["09:30"] and fmt(four["bar_end"]) == ["13:00"]
    one = regular_session_bars(lab, "1h")
    assert fmt(one["bar_end"]) == ["10:00", "11:00", "12:00", "13:00"]


def test_mixed_open_minutes_and_hourly_cache():
    """The research recipe: 1-minute 09:30-09:59 bars + hourly 10:00..16:00 buckets."""
    m = _bars([f"2026-11-30 09:{mm:02d}" for mm in range(30, 60)], minutes=1, base=50.0)
    h = _bars([f"2026-11-30 {hh}:00" for hh in range(10, 17)], minutes=60, base=60.0)   # 16:00 = after-hours bucket
    lab = label_sessions(pd.concat([m, h], ignore_index=True))
    out = regular_session_bars(lab, "4h")
    assert len(out) == 2
    assert out["open"].iloc[0] == 50.0                          # the 09:30 open is in the first bar
    assert out["volume"].iloc[0] == 30 * 10 + 4 * 10           # 30 minutes + 10:00..13:00 hourly
    assert out["volume"].iloc[1] == 2 * 10                     # 14:00, 15:00; the 16:00 bucket is post
    assert out["n_sub"].tolist() == [34, 2]


def test_sub_bar_straddling_split_raises():
    h = _bars(["2026-11-30 13:30"], minutes=60)
    lab = label_sessions(h)
    with pytest.raises(ValueError, match="straddle a split"):
        regular_session_bars(lab, "4h")


def test_clocks_nest():
    lab = label_sessions(_day_30m("2026-11-30"), bar_minutes=30)
    ends = {c: set(regular_session_bars(lab, c)["bar_end"]) for c in CLOCKS}
    assert ends["1d"] <= ends["4h"] <= ends["2h"] <= ends["1h"]


def test_multi_symbol_clock_bars():
    a = _day_30m("2026-11-30").assign(symbol="A")
    b = _day_30m("2026-11-30", base=10.0).assign(symbol="B")
    lab = label_sessions(pd.concat([a, b], ignore_index=True), bar_minutes=30, by="symbol")
    out = regular_session_bars(lab, "4h", by="symbol")
    assert out.groupby("symbol").size().to_dict() == {"A": 2, "B": 2}
    assert out.loc[out["symbol"] == "B", "high"].max() < out.loc[out["symbol"] == "A", "low"].min()


def test_explicit_split_validation():
    lab = label_sessions(_day_30m("2026-11-30"), bar_minutes=30)
    with pytest.raises(ValueError):
        regular_session_bars(lab, (time(14), time(12)))
