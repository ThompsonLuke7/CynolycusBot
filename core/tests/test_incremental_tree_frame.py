"""The SPY tree feature frame kept between decisions (`IncrementalTreeFrame`).

2026-12-08: `build_tree_feature_frame_from_1m` rebuilt every timeframe over the whole
50,000-minute buffer on each 10-minute decision (40-50s, up to 285s under load) to add
one row. The cache recomputes the base timeframe over a tail and each higher timeframe
only when one of its bars closes. These tests drive it with decision-shaped buffers (each
ends one minute into the forming bar, as the live loop's does) and hold it to the full
build: exactly, for every feature whose value does not depend on where the window starts.

Most tests use a stub feature function: a 3-bar average (a finite window: must match),
an OBV-style running sum and a level scaled by the window's first close (the cache's
multiplicative continuation), so a mismatch points at the cache, not at an indicator. The running levels follow
the window's start, so they match only when the full build's window starts where the
cache's first build did (a buffer that grows instead of rolling).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import core.API.Alpaca_API.inference.live_inference as li
from strategies.spy_intraday.Features.multi_timeframe_features import resample_ohlcv

TZ = "America/New_York"
KW = dict(label_timeframe="10min", resample_label="left", resample_closed="left",
          tz=TZ, assume_tz="UTC", include_vix_features=False)


def _minutes(sessions: int, start: str = "2026-06-01", seed: int = 7) -> pd.DataFrame:
    parts = []
    for day in pd.bdate_range(start, periods=sessions):
        open_ = pd.Timestamp(day.date(), tz=TZ) + pd.Timedelta(hours=9, minutes=30)
        parts.append(pd.date_range(open_, periods=390, freq="1min"))
    index = parts[0].append(parts[1:])
    rng = np.random.default_rng(seed)
    close = 500.0 + np.cumsum(rng.normal(0.0, 0.05, len(index)))
    volume = rng.integers(500, 5_000, len(index)).astype(float)
    return pd.DataFrame(
        {"open": close, "high": close + 0.05, "low": close - 0.05, "close": close, "volume": volume},
        index=index.tz_convert("UTC"),
    )


def _decision_cuts(minutes: pd.DataFrame, day: str) -> list[pd.Timestamp]:
    """Each decision's newest minute: the first minute of the bar after the one that closed."""
    local = minutes.index.tz_convert(TZ)
    session = local[local.normalize() == pd.Timestamp(day, tz=TZ)]
    firsts = [ts for ts in session if ts.minute % 10 == 0 and ts > session[0]]
    return firsts + [session[-1]]  # the 15:59 flush closes the last bar


def _buffer(minutes: pd.DataFrame, cut: pd.Timestamp, rows: int) -> pd.DataFrame:
    return minutes.loc[minutes.index <= cut.tz_convert("UTC")].tail(rows)


def _stub_features(df, rule, *, vix_1m, include_custom, include_date_features, include_time_features,
                   resample_label, resample_closed, resample_origin, tz, include_vix_features):
    bars = resample_ohlcv(df, rule, label=resample_label, closed=resample_closed, origin=resample_origin)
    if bars.empty:
        return bars
    out = bars.copy()
    out["sma3"] = bars["close"].rolling(3, min_periods=3).mean()
    out["OBV"] = (np.sign(bars["close"].diff()).fillna(1.0) * bars["volume"]).cumsum()
    out["PVI"] = bars["close"].iloc[0] * (bars["close"] / bars["close"].shift(1)).fillna(1.0)
    return out


@pytest.fixture
def stub(monkeypatch):
    calls: dict[str, int] = {}

    def counting(df, rule, **kw):
        calls[rule] = calls.get(rule, 0) + 1
        return _stub_features(df, rule, **kw)

    monkeypatch.setattr(li, "_tree_timeframe_features", counting)
    # A short tail so a 6-session buffer exercises it; still longer than any stub window.
    monkeypatch.setattr(li, "TREE_BASE_TAIL_SESSIONS", 1)
    return calls


def _complete(frame: pd.DataFrame, buffer: pd.DataFrame) -> pd.DataFrame:
    return li.complete_rows_only(frame, last_minute=buffer.index.max().tz_convert(TZ), rule="10min")


def _start_independent(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if not c.startswith(("OBV", "PVI"))]


def test_every_decision_matches_the_full_build(stub):
    minutes = _minutes(8)
    buffer_rows = 6 * 390
    cache = li.IncrementalTreeFrame(**{k: v for k, v in KW.items() if k != "label_timeframe"},
                                    label_timeframe="10min")
    checked = 0
    for day in ("2026-06-09", "2026-06-10"):
        for cut in _decision_cuts(minutes, day):
            buf = _buffer(minutes, cut, buffer_rows)
            cached = cache.update(buf)
            full = _complete(li.build_tree_feature_frame_from_1m(buf, **KW), buf)
            assert cached.index[-1] == full.index[-1], cut
            assert list(cached.columns) == list(full.columns)
            cols = _start_independent(full)
            pd.testing.assert_series_equal(
                cached[cols].iloc[-1], full[cols].iloc[-1], check_names=False, obj=f"newest row at {cut}",
            )
            checked += 1
    assert cache.full_builds == 1
    assert checked == 2 * 39


def test_running_levels_carry_on_from_the_cached_rows(stub):
    """With a buffer that grows (every window starts at the same minute), the 10-minute tail's
    running sum and PVI level, re-anchored on the cached row, equal the full build's."""
    minutes = _minutes(8)
    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    for cut in _decision_cuts(minutes, "2026-06-09") + _decision_cuts(minutes, "2026-06-10"):
        buf = minutes.loc[minutes.index <= cut.tz_convert("UTC")]
        cached = cache.update(buf)
        full = _complete(li.build_tree_feature_frame_from_1m(buf, **KW), buf)
        for col in ("OBV", "PVI", "OBV__30m", "PVI__1d"):
            assert cached[col].iloc[-1] == pytest.approx(full[col].iloc[-1], rel=1e-12), (col, cut)
    assert cache.full_builds == 1


def test_higher_timeframes_are_recomputed_only_when_their_bar_closes(stub):
    minutes = _minutes(8)
    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    cuts = _decision_cuts(minutes, "2026-06-09")
    cache.update(_buffer(minutes, cuts[-1] - pd.Timedelta(days=1), 6 * 390))  # previous close
    stub.clear()
    for cut in cuts:
        cache.update(_buffer(minutes, cut, 6 * 390))

    # One session: 13 thirty-minute bars, 7 hourly (09:00-bin .. 15:00), the 08:00 and 12:00
    # four-hour bins, one day.
    assert cache.htf_recomputes == {"30m": 13, "1h": 7, "4h": 2, "1d": 1}
    assert stub["10min"] == len(cuts)


def test_4h_bins_do_not_depend_on_where_the_buffer_starts(stub):
    """Left to pandas, 4h bins are cut from midnight of the buffer's first day: a buffer that
    starts in summer time cut November's at 07:00/11:00/15:00 ET, one that starts in winter time
    at 08:00/12:00, and the models were trained on the latter. Cut from TREE_HTF_ORIGIN, both
    buffers give the training bins, and the cache sees their two closes."""
    minutes = _minutes(14, start="2026-10-26")
    rows = 10 * 390  # starts 2026-10-27 (summer time)
    cuts = _decision_cuts(minutes, "2026-11-10")
    summer = _buffer(minutes, cuts[-1], rows)
    winter = _buffer(minutes, cuts[-1], 5 * 390)
    assert summer.index[0].tz_convert(TZ).utcoffset() == pd.Timedelta(hours=-4)
    assert winter.index[0].tz_convert(TZ).utcoffset() == pd.Timedelta(hours=-5)
    from_summer = _complete(li.build_tree_feature_frame_from_1m(summer, **KW), summer)
    from_winter = _complete(li.build_tree_feature_frame_from_1m(winter, **KW), winter)
    day = from_winter.index[from_winter.index.normalize() == pd.Timestamp("2026-11-10", tz=TZ)]
    for col in ("open__4h", "close__4h", "sma3__4h"):
        pd.testing.assert_series_equal(from_summer.loc[day, col], from_winter.loc[day, col], obj=col)

    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    cache.update(_buffer(minutes, cuts[-1] - pd.Timedelta(days=1), rows))
    for cut in cuts:
        buf = _buffer(minutes, cut, rows)
        cached = cache.update(buf)
        full = _complete(li.build_tree_feature_frame_from_1m(buf, **KW), buf)
        cols = _start_independent(full)
        pd.testing.assert_series_equal(
            cached[cols].iloc[-1], full[cols].iloc[-1], check_names=False, obj=f"newest row at {cut}",
        )
    assert cache.htf_recomputes["4h"] == 2  # the 08:00 and 12:00 bins


def test_a_late_correction_to_a_closed_bar_is_picked_up(stub):
    minutes = _minutes(8)
    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    cuts = _decision_cuts(minutes, "2026-06-09")
    cache.update(_buffer(minutes, cuts[4], 6 * 390))  # 10:20: 30m bin 10:00 forming
    before = dict(cache.htf_recomputes)

    corrected = minutes.copy()
    fix = pd.Timestamp("2026-06-09 09:45", tz=TZ).tz_convert("UTC")  # inside the closed 09:30 bar
    corrected.loc[fix, ["high", "close"]] += 2.0
    buf = _buffer(corrected, cuts[5], 6 * 390)
    cached = cache.update(buf)

    assert cache.htf_recomputes.get("30m", 0) == before.get("30m", 0) + 1
    full = _complete(li.build_tree_feature_frame_from_1m(buf, **KW), buf)
    col = "sma3__30m"
    assert cached[col].iloc[-1] == full[col].iloc[-1]


def test_a_buffer_that_moves_backwards_is_rebuilt(stub):
    minutes = _minutes(8)
    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    cuts = _decision_cuts(minutes, "2026-06-10")
    cache.update(_buffer(minutes, cuts[20], 6 * 390))
    cached = cache.update(_buffer(minutes, cuts[3], 6 * 390))
    assert cache.full_builds == 2
    assert cached.index[-1] == pd.Timestamp("2026-06-10 10:00", tz=TZ)


def test_with_the_whole_buffer_as_tail_the_real_features_match_exactly(monkeypatch):
    """The real indicator set, end to end: the refactored helpers and the append path give
    the full build's rows, cumulative levels included, when the windows start in the same place.

    Except TOS_STDEVALL: pandas-ta fits it over the whole series, so a closed higher-timeframe
    bar's value moves with the forming bar's minutes in the full build, and the cache holds
    the value from the bar's first decision. The only feature found to do this (8-session
    check, 2026-12-08); it is already excluded from training (spy.py@3)."""
    monkeypatch.setattr(li, "TREE_BASE_TAIL_SESSIONS", 1_000)
    minutes = _minutes(8)
    cuts = _decision_cuts(minutes, "2026-06-10")
    cache = li.IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=False)
    first = _buffer(minutes, cuts[10], 50_000)
    pd.testing.assert_frame_equal(
        cache.update(first), _complete(li.build_tree_feature_frame_from_1m(first, **KW), first),
    )
    buf = _buffer(minutes, cuts[12], 50_000)
    cached = cache.update(buf)
    full = _complete(li.build_tree_feature_frame_from_1m(buf, **KW), buf)
    assert list(cached.columns) == list(full.columns)
    cols = [c for c in full.columns if not c.startswith("TOS_STDEVALL")]
    assert len(cols) > 1_000
    pd.testing.assert_frame_equal(cached[cols].iloc[-2:], full[cols].iloc[-2:], check_dtype=False)


class _RollingModel:
    """Like the competition ranker: a feature built over neighbouring rows inside predict_frame."""

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        smooth = frame["close"].rolling(78, min_periods=1).mean()
        p = (frame["close"] - smooth).rank(pct=False).fillna(0) * 0 + np.tanh(frame["close"] - smooth)
        return pd.DataFrame({"short": -p, "neutral": 0.0 * p, "long": p}, index=frame.index)


def _scoring_agent() -> li.LiveIndependentMetaXGBAgent:
    agent = object.__new__(li.LiveIndependentMetaXGBAgent)
    agent._tree_frame_used = True
    agent._setup_score_cache = None
    return agent


def test_scoring_only_new_rows_gives_the_scores_of_scoring_every_row():
    rng = np.random.default_rng(3)
    index = pd.date_range("2026-06-01 09:30", periods=3_000, freq="10min", tz=TZ)
    close = 500.0 + np.cumsum(rng.normal(0.0, 0.3, len(index)))
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
                         index=index)
    model = _RollingModel()
    agent = _scoring_agent()

    base = frame.iloc[:2_990]
    agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=base, x_tree=base, models={"m": model})
    for n in (2_991, 2_995, 3_000):
        base = frame.iloc[:n]
        got = agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=base, x_tree=base,
                                        models={"m": model})["m"]
        want = model.predict_frame(base)
        pd.testing.assert_frame_equal(got, want, check_freq=False)


def test_rows_already_scored_keep_their_scores():
    index = pd.date_range("2026-06-01 09:30", periods=600, freq="10min", tz=TZ)
    frame = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(600.0), "volume": 1.0},
                         index=index)
    model = _RollingModel()
    agent = _scoring_agent()
    first = agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=frame.iloc[:500],
                                      x_tree=frame.iloc[:500], models={"m": model})["m"]
    changed = frame.copy()
    changed["close"] += 50.0  # an old row's inputs move: its score was what was decided on
    later = agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=changed.iloc[:501],
                                      x_tree=changed.iloc[:501], models={"m": model})["m"]
    pd.testing.assert_frame_equal(later.iloc[:500], first)


def test_without_the_cached_tree_frame_every_row_is_scored():
    index = pd.date_range("2026-06-01 09:30", periods=600, freq="10min", tz=TZ)
    frame = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(600.0), "volume": 1.0},
                         index=index)
    model = _RollingModel()
    agent = _scoring_agent()
    agent._tree_frame_used = False
    agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=frame.iloc[:500],
                              x_tree=frame.iloc[:500], models={"m": model})
    changed = frame.copy()
    changed["close"] += 50.0
    later = agent._score_setup_models(df_1m=pd.DataFrame(), base_frame=changed.iloc[:501],
                                      x_tree=changed.iloc[:501], models={"m": model})["m"]
    pd.testing.assert_frame_equal(later, model.predict_frame(changed.iloc[:501]))
