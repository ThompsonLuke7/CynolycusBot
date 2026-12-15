"""Training regime panel: Yahoo only warms up the z-scores, the splice is checked, a distribution SIP lacks is
back-adjusted like a split, and the loader matches load_1d's shape."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signals.market_regime import training_panel as TP
from signals.market_regime.timeutil import session_date_index


def _frame(dates, close, volume=1e6):
    return pd.DataFrame({"close": np.asarray(close, float), "volume": volume}, index=pd.DatetimeIndex(dates))


def test_yahoo_fills_only_sessions_before_sip():
    yd = pd.bdate_range("2015-01-02", "2016-03-31")
    y = _frame(yd, np.linspace(100, 110, len(yd)))
    sip_dates = pd.bdate_range("2016-01-04", "2016-06-30")
    sip = _frame(sip_dates, 200.0)                           # SIP wins on every session it has
    out = TP.splice(sip, y)
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert (out.loc[out.index >= sip_dates[0], "close"] == 200.0).all()
    assert (out.index < sip_dates[0]).sum() == (y.index < sip_dates[0]).sum()


def test_splice_check_passes_agreeing_sources_and_fails_a_level_gap():
    d = pd.bdate_range("2016-01-04", periods=60)
    px = 100 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, 60))
    assert TP.splice_check(_frame(d, px), _frame(d, px * 1.0005, 0.97e6))["ok"]
    assert not TP.splice_check(_frame(d, px), _frame(d, px * 0.81))["ok"]         # a missed distribution
    assert not TP.splice_check(_frame(d, px), _frame(d, px, 0.03e6))["ok"]        # IEX-sized volume


def test_distribution_is_measured_then_back_adjusted_like_a_split():
    d = pd.bdate_range("2016-06-01", periods=80)
    ex = d[40]
    px = 20 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.008, 80))
    yahoo = _frame(d, px)                                    # adjusted for the event: no jump
    sip = _frame(d, np.where(d < ex, px / 0.8123, px))       # unadjusted: a fake -18.8% drop at ex
    f = TP.distribution_factor(sip, yahoo, str(ex.date()))
    assert f == pytest.approx(0.8123, rel=1e-6)
    adj = TP.adjust_distribution(sip, str(ex.date()), f)
    assert np.allclose(adj["close"], yahoo["close"])
    assert adj.loc[d < ex, "volume"].iloc[0] == pytest.approx(1e6 / f)
    assert (adj.loc[d >= ex] == sip.loc[d >= ex]).all().all()


def test_distribution_factor_refuses_a_ratio_that_is_not_one_step():
    d = pd.bdate_range("2016-06-01", periods=80)
    px = np.full(80, 20.0)
    drift = np.linspace(0.80, 0.83, 80)                      # a slow drift, not one event
    with pytest.raises(RuntimeError):
        TP.distribution_factor(_frame(d, px), _frame(d, px * drift), str(d[40].date()))


def test_loader_has_load_1d_shape():
    d = pd.bdate_range("2016-03-10", periods=5)              # spans the 2016-03-13 DST change
    load = TP.loader_from({"SPY": _frame(d, 100.0)})
    out = load("SPY")
    assert str(out.index.tz) == "UTC"
    assert list(session_date_index(out)) == list(d)
