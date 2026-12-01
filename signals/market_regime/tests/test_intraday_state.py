"""Intraday market state: causality, buckets, half days, model artifact, live publish guards."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from core.calendar import is_early_close, is_trading_day
from signals.market_regime import intraday_state as I

ET = ZoneInfo("America/New_York")


def _sessions(start: str, n: int, *, allow_half: bool = False) -> list[date]:
    out, d = [], pd.Timestamp(start).date()
    while len(out) < n:
        if is_trading_day(d) and (allow_half or not is_early_close(d)):
            out.append(d)
        d += timedelta(days=1)
    return out


def _bars(sessions: list[date], *, seed: int, base: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, px = [], base
    for s in sessions:
        last = (13 * 60 if is_early_close(s) else 16 * 60) - 5
        px *= math.exp(rng.normal(0, 0.004))  # overnight gap
        for m in range(9 * 60 + 30, last + 1, 5):
            o = px
            px *= math.exp(rng.normal(0, 0.0015))
            hi, lo = max(o, px) * (1 + abs(rng.normal(0, 4e-4))), min(o, px) * (1 - abs(rng.normal(0, 4e-4)))
            ts = datetime(s.year, s.month, s.day, m // 60, m % 60, tzinfo=ET).astimezone(timezone.utc)
            rows.append({"timestamp": ts, "open": o, "high": hi, "low": lo, "close": px,
                         "volume": float(rng.integers(1_000, 5_000)), "vwap": (hi + lo + px) / 3})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def market():
    sess = _sessions("2026-08-03", 40)
    return sess, I.normalize_bars(_bars(sess, seed=1)), I.normalize_bars(_bars(sess, seed=2, base=30.0))


def test_features_never_read_bars_after_the_clock(market):
    sess, bars, vixy = market
    day = pd.Timestamp(sess[-1])
    full = I.session_states("SPY", bars, vixy, fomc_days=(), sessions=[day]).set_index("clock_min")
    assert list(full.index) == list(I.CLOCKS)
    for clock in I.CLOCKS:
        cut = bars[(bars["session"] < day) | (bars["end_min"] <= clock)]
        part = I.session_states("SPY", cut, vixy, fomc_days=(), sessions=[day]).set_index("clock_min")
        cols = list(I.SESSION_FEATURES + I.DAILY_FEATURES)
        pd.testing.assert_series_equal(part.loc[clock, cols], full.loc[clock, cols], check_names=False)


def test_targets_are_history_only(market):
    sess, bars, vixy = market
    st = I.session_states("SPY", bars, vixy, fomc_days=(), sessions=[pd.Timestamp(sess[-1])])
    assert "y_range" not in st.columns
    tg = I.session_states("SPY", bars, vixy, fomc_days=(), sessions=[pd.Timestamp(sess[-1])], with_targets=True)
    assert tg["y_range"].notna().all()


def test_fomc_flags(market):
    sess, bars, vixy = market
    day = pd.Timestamp(sess[-1])
    st = I.session_states("SPY", bars, vixy, fomc_days={day}, sessions=[day]).set_index("clock_min")
    assert (st["fomc"] == 1.0).all()
    assert (st.loc[st.index >= I.FOMC_STATEMENT_MIN, "fomc_post14"] == 1.0).all()
    assert (st.loc[st.index < I.FOMC_STATEMENT_MIN, "fomc_post14"] == 0.0).all()


@pytest.mark.parametrize("ratio,label", [(0.5, "QUIET"), (0.75, "NORMAL"), (1.32, "NORMAL"), (1.33, "ACTIVE"),
                                         (1.99, "ACTIVE"), (2.0, "VOLATILE"), (9.0, "VOLATILE"),
                                         (float("nan"), "UNKNOWN"), (None, "UNKNOWN")])
def test_range_bucket(ratio, label):
    assert I.range_bucket(ratio) == label


def _toy_model(rows: pd.DataFrame) -> I.RangeModel:
    rows = rows.assign(y_range=np.log(0.004))
    return I.fit_range_model(rows, meta={"note": "test"})


def test_model_roundtrip_and_half_day_gets_no_forecast(market):
    sess, bars, vixy = market
    tr = I.session_states("SPY", bars, vixy, fomc_days=(), with_targets=True)
    model = _toy_model(tr)
    again = I.RangeModel.from_json(json.loads(json.dumps(model.to_json())))
    assert np.allclose(again.predict_log_range(tr), model.predict_log_range(tr))

    half = _sessions("2026-10-01", 45, allow_half=True)
    assert any(is_early_close(d) for d in half)
    hb, hv = I.normalize_bars(_bars(half, seed=3)), I.normalize_bars(_bars(half, seed=4, base=30.0))
    hday = pd.Timestamp(next(d for d in half if is_early_close(d)))
    st = I.apply_model(I.session_states("SPY", hb, hv, fomc_days=(), sessions=[hday]), model)
    assert not st.empty and st["half_day"].all()
    assert st["clock_min"].max() < 13 * 60
    assert st["range_state"].eq("UNKNOWN").all() and st["range_ratio"].isna().all()
    pub = I.to_published_rows(st, available_at=lambda a: a, feed="SIP")
    assert all("HALF_DAY_UNMODELED" in r["quality_issues"] for r in pub)
    assert all(r["direction"] is None for r in pub)


def test_from_json_rejects_other_features(market):
    sess, bars, vixy = market
    payload = _toy_model(I.session_states("SPY", bars, vixy, fomc_days=(), with_targets=True)).to_json()
    payload["features"] = payload["features"][:-1]
    with pytest.raises(ValueError):
        I.RangeModel.from_json(payload)


def test_committed_model_artifact_loads():
    model = I.load_model()
    assert model.features == I.MODEL_FEATURES
    assert set(model.typical_range_by_clock) == set(I.SYMBOLS)
    for sym in I.SYMBOLS:
        assert set(model.typical_range_by_clock[sym]) == set(I.CLOCKS)
    assert model.meta["train_end"] <= "2024-12-31"


def test_publish_skips_forming_bars_and_is_idempotent(market, tmp_path):
    sess, _, _ = market
    day = sess[-1]
    raw = {"SPY": _bars(sess, seed=1), "QQQ": _bars(sess, seed=5, base=400.0), "VIXY": _bars(sess, seed=2, base=30.0)}

    def fetch(sym, start, end, *, feed):
        d = raw[sym]
        return d[d["timestamp"] <= end]  # like Alpaca: bars whose START <= end, the last may be forming

    tr = I.session_states("SPY", I.normalize_bars(raw["SPY"]), I.normalize_bars(raw["VIXY"]),
                          fomc_days=(), with_targets=True)
    model = _toy_model(tr)
    # 10:48 ET: cutoff 10:32 -> the 10:30 bar closed; the forming 10:30-10:35 bar is not a clock.
    now = datetime(day.year, day.month, day.day, 10, 48, tzinfo=ET)
    assert I.publish(now, root=tmp_path, fetch=fetch, model=model) == 4  # 10:00 and 10:30 x 2 symbols
    assert I.publish(now, root=tmp_path, fetch=fetch, model=model) == 0
    # 10:59 ET: cutoff 10:43; the 11:00 clock must not appear even though bars up to 10:40 exist.
    later = datetime(day.year, day.month, day.day, 10, 59, tzinfo=ET)
    assert I.publish(later, root=tmp_path, fetch=fetch, model=model) == 0
    rows = [json.loads(x) for x in I.session_file(day, tmp_path).read_text().splitlines()]
    assert sorted({r["clock_et"] for r in rows}) == ["10:00", "10:30"]
    assert all(datetime.fromisoformat(r["available_at"]) >= datetime.fromisoformat(r["as_of"]) for r in rows)


def test_publish_on_closed_day_writes_nothing(tmp_path):
    def fetch(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("fetched on a closed day")

    thanksgiving = datetime(2026, 11, 26, 12, 0, tzinfo=ET)
    assert I.publish(thanksgiving, root=tmp_path, fetch=fetch) == 0
