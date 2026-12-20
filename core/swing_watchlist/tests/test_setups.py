import numpy as np
import pandas as pd
import pytest

from core.swing_watchlist.setups import RULES, compute_features, trade_plan
from core.swing_watchlist.tests.synth import append, bar_after, walk, with_pivot


def test_reversal_bar_after_a_deep_pullback_triggers_a_pivot():
    f = compute_features(with_pivot(walk(280)))
    last = f.iloc[-1]
    assert last["pivot_state"] == "trigger"
    assert last["pivot_depth_atr"] >= RULES.pivot_depth_atr and last["pivot_stretch_atr"] >= RULES.pivot_stretch_atr
    assert last["rvol"] >= RULES.reversal_rvol and last["clv"] >= RULES.reversal_clv
    # the bars of the decline itself were "setting up", not triggers
    assert (f["pivot_state"].iloc[-6:-1] == "setup").any()
    assert not f["pivot_trigger"].iloc[-6:-1].any()


def test_pivot_lifecycle_confirms_on_a_close_above_the_trigger_high_and_fails_below_the_stop():
    base = with_pivot(walk(280))
    f = compute_features(bar_after(base, 0.995))
    assert f["pivot_state"].iat[-1] == "pending" and f["pivot_age"].iat[-1] == 1
    f = compute_features(bar_after(base, 1.03))
    assert f["pivot_state"].iat[-1] == "confirmed"
    f = compute_features(bar_after(base, 0.90))
    assert f["pivot_state"].iat[-1] == "failed"
    # after the confirmation window the trigger no longer drives a state
    later = bar_after(bar_after(bar_after(bar_after(base, 1.01), 1.0), 1.0), 1.0)
    assert compute_features(later)["pivot_tpos"].iat[-1] == -1


def test_extended_when_price_runs_too_far_past_the_trigger_close():
    base = with_pivot(walk(280))
    f = compute_features(bar_after(base, 1.25, 1.0))
    assert f["pivot_state"].iat[-1] == "extended"


def test_no_volume_no_trigger():
    df = with_pivot(walk(280))
    df.iloc[-1, df.columns.get_loc("volume")] = float(df["volume"].iloc[-21:-1].mean()) * 0.8
    assert compute_features(df)["pivot_state"].iat[-1] != "trigger"


def test_forming_bar_volume_is_paced_by_time_of_day():
    df = with_pivot(walk(280))
    full = compute_features(df)["rvol"].iat[-1]
    half = df.copy()
    half["vol_pace"] = 1.0
    half.iloc[-1, half.columns.get_loc("volume")] *= 0.5
    half.iloc[-1, half.columns.get_loc("vol_pace")] = 0.5
    assert compute_features(half)["rvol"].iat[-1] == pytest.approx(full)
    early = half.copy()
    early.iloc[-1, early.columns.get_loc("vol_pace")] = 0.02   # before ~8% of the day: no reading
    out = compute_features(early)
    assert np.isnan(out["rvol"].iat[-1]) and out["pivot_state"].iat[-1] != "trigger"


def test_rows_never_change_when_later_bars_arrive():
    """No look-ahead: features, triggers and lifecycle states at row t use bars <= t only."""
    df = bar_after(bar_after(with_pivot(walk(280, seed=7, vol=0.02)), 1.03), 1.01)
    df = pd.concat([df, walk(60, start=df.index[-1].date() + pd.Timedelta(days=3), seed=8, price=float(df["close"].iat[-1]))])
    df = df[~df.index.duplicated()]
    full = compute_features(df)
    k = int(np.flatnonzero(full["pivot_trigger"].to_numpy())[-1])
    for cut in (k, k + 1, k + 2, k + 3, len(df) - 7):
        short = compute_features(df.iloc[:cut + 1])
        pd.testing.assert_frame_equal(short, full.iloc[:cut + 1], check_exact=False, rtol=1e-12)
    assert full["pivot_state"].iat[k] == "trigger" and full["pivot_state"].iat[k + 1] == "confirmed"


def _uptrend(n=280, seed=3):
    return walk(n, seed=seed, drift=0.006, vol=0.004)


def test_pullback_to_ema20_then_bounce_triggers_continuation():
    df = _uptrend()
    for _ in range(3):
        f = compute_features(df)
        c, ema20 = float(df["close"].iat[-1]), float(f["ema20"].iat[-1])
        nc = max(c * 0.975, ema20 * 1.001)
        df = append(df, [{"open": c, "high": c * 1.001, "low": min(nc * 0.997, ema20 * 1.0005), "close": nc,
                          "volume": float(df["volume"].iloc[-20:].mean())}])
    c = float(df["close"].iat[-1])
    df = append(df, [{"open": c * 1.002, "high": c * 1.03, "low": c * 0.999, "close": c * 1.028,
                      "volume": float(df["volume"].iloc[-20:].mean())}])
    f = compute_features(df)
    assert bool(f["trend"].iat[-1])
    assert f["cont_state"].iat[-1] == "trigger" and f["cont_kind"].iat[-1] == "pullback"


def test_breakout_after_a_base_on_volume_triggers_continuation():
    df = _uptrend()
    c = float(df["close"].iat[-1])
    v = float(df["volume"].iloc[-20:].mean())
    base = [{"open": c, "high": c * 1.01, "low": c * 0.99, "close": c * (1 + 0.002 * ((-1) ** i)), "volume": v}
            for i in range(20)]  # long enough for EMA20 to catch up (the not-chasing cap is 2.5 ATR)
    df = append(df, base)
    df = append(df, [{"open": c * 1.005, "high": c * 1.032, "low": c * 1.0, "close": c * 1.03, "volume": 2 * v}])
    f = compute_features(df)
    assert f["cont_state"].iat[-1] == "trigger" and f["cont_kind"].iat[-1] == "breakout"
    plan = trade_plan(f, len(f) - 1, "cont")
    # stop sits under the broken 20-session high; no overhead levels above a new high -> R-multiple targets
    assert plan["stop"] == pytest.approx(f["high20_prev"].iat[-1] - RULES.breakout_stop_atr * f["atr_prev"].iat[-1])
    assert [t["levels"][0]["name"] for t in plan["targets"]] == ["2R", "3R"]


def test_pivot_plan_targets_are_overhead_levels_with_anchored_grouping():
    f = compute_features(with_pivot(walk(280)))
    t = len(f) - 1
    plan = trade_plan(f, t, "pivot")
    atr = f["atr_prev"].iat[t]
    assert plan["entry"] == f["close"].iat[t]
    assert plan["stop"] == pytest.approx(f["low"].iat[t] - RULES.stop_buffer_atr * atr)
    prices = [t_["price"] for t_ in plan["targets"]]
    assert prices == sorted(prices) and prices[0] >= plan["entry"] + RULES.target_min_atr * atr
    for tg in plan["targets"]:
        anchor = tg["levels"][0]["price"]
        assert tg["price"] == anchor
        assert all(lvl["price"] - anchor <= RULES.target_merge_atr * atr + 1e-9 for lvl in tg["levels"])
        assert tg["r"] == pytest.approx((tg["price"] - plan["entry"]) / (plan["entry"] - plan["stop"]))
    names = {lvl["name"] for tg in plan["targets"] for lvl in tg["levels"]}
    assert "EMA20" in names


def test_duplicate_sessions_fail_fast():
    df = walk(250)
    with pytest.raises(ValueError, match="duplicate"):
        compute_features(pd.concat([df, df.iloc[[-1]]]))
