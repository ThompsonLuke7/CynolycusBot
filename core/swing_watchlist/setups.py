"""Swing setup rules on daily bars: swing-low pivots and trend continuation.

A triage screen for a person, not a tested trading edge. Every threshold below was fixed on
2026-12-18, before any historical check, from the user's description of the trade they look for
(MU 2026-11-25: a deep pullback makes a new low, closes near the day's high on heavy volume, then
runs back to the EMA200) and common swing-trading practice for the continuation side.

Time correctness: row t uses bars <= t only. Tolerance bands use the PRIOR session's ATR, so a
wide trigger bar cannot widen its own band. Bands are volatility-scaled, never exact price
equality. A forming (intraday) bar may be appended as the last row; its volume is compared with a
time-of-day paced baseline (``vol_pace`` column), and anything computed from it is provisional.

Lifecycle of a trigger: ``trigger`` (today) -> ``pending`` (1-3 sessions, no follow-through yet)
-> ``confirmed`` (a later close above the trigger bar's high) -> ``extended`` (ran more than
``extended_atr`` past the trigger close: no longer an early entry). ``failed`` = a close below the
stop. A newer trigger replaces an older one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

RULES_VERSION = "swing-watch@1"


@dataclass(frozen=True)
class Rules:
    band_atr: float = 0.25            # "at a level" tolerance, prior-session ATR units
    # Pivot: a swing-low reversal after a real pullback.
    pivot_depth_atr: float = 4.0      # the low sits at least this far below the prior 60-session high
    pivot_stretch_atr: float = 1.5    # and at least this far below the prior session's EMA20
    pivot_low_window: int = 10        # the low is a new (or band-retested) low of the prior 10 sessions
    reversal_clv: float = 0.6         # close in the top 40% of the day's range
    reversal_lift_atr: float = 0.5    # close at least this far off the low
    reversal_rvol: float = 1.2        # volume vs the prior 20-session average (paced intraday)
    # Continuation: an uptrend that dips and bounces, or breaks out.
    pullback_band_atr: float = 0.5    # a low inside EMA20 (or EMA50) + band within the last 3 sessions
    pullback_depth_atr: float = 1.5   # that low is at least this far below the prior 20-session high
    bounce_clv: float = 0.5
    breakout_rvol: float = 1.3
    breakout_clv: float = 0.6
    max_stretch_atr: float = 2.5      # close at most this far above EMA20 at a continuation trigger
    trend_slope_sessions: int = 10    # EMA50 higher than it was this many sessions ago
    # Lifecycle and plan.
    confirm_sessions: int = 3
    extended_atr: float = 2.5
    stop_buffer_atr: float = 0.25
    breakout_stop_atr: float = 0.75   # breakout stop sits this far under the broken 20-session high
    target_min_atr: float = 0.5       # an overhead level counts as a target only this far above entry
    target_merge_atr: float = 0.5     # levels this close to a target's anchor share it (anchored, never chained)
    min_history: int = 220            # EMA200 warm-up
    min_rvol_pace: float = 0.08       # intraday: no volume reading before ~8% of a normal day has traded
    # Ranking (hand-set triage weights, not fitted; see core/swing_watchlist/scan.py::rank_session).
    cont_min_rs_pct: float = 0.6      # continuation names must lead: 63-session return vs SPY in the pool's top 40%
    w_quality: float = 0.40           # trigger bar: volume, close location, and stretch (pivot) or leadership (trend)
    w_spotlight: float = 0.35         # liquidity rank in the pool: the names everyone is watching
    w_reward: float = 0.15            # first target in R, capped at 3R
    w_fresh: float = 0.10             # trigger today 1.0, confirmed follow-through 0.7


RULES = Rules()
STATES_ACTIVE = ("trigger", "confirmed")  # actionable states for the top list


def rules_dict(rules: Rules = RULES) -> dict:
    return {"version": RULES_VERSION, **asdict(rules)}


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    """Trailing ``n``-row max/min/mean; NaN until a full window exists (a window holding a NaN is NaN)."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = getattr(np, how)(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return out


def _shift(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def compute_features(df: pd.DataFrame, rules: Rules = RULES) -> pd.DataFrame:
    """``compute_feature_arrays`` as a DataFrame on ``df``'s index (charts, tests, research)."""
    arrays = compute_feature_arrays(df, rules)
    index = arrays.pop("_index")
    return pd.DataFrame(arrays, index=index)


def compute_feature_arrays(df: pd.DataFrame, rules: Rules = RULES) -> dict[str, np.ndarray]:
    """Indicators, triggers and lifecycle states for one ticker, as numpy arrays (key ``_index``: df.index).

    ``df``: one row per session, oldest first, columns open/high/low/close/volume and optionally
    ``vol_pace`` (expected share of a full day's volume traded so far; 1.0 or absent for completed
    bars). The input is not modified.
    """
    if df.index.has_duplicates:
        raise ValueError("duplicate session rows")
    o, h, l, c, v = (df[k].to_numpy(dtype=float, copy=True) for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    pace = df["vol_pace"].to_numpy(dtype=float, copy=True) if "vol_pace" in df.columns else np.ones(n)
    F: dict[str, np.ndarray] = {"open": o, "high": h, "low": l, "close": c, "volume": v}
    prev_c = _shift(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        tr = np.fmax(h - l, np.fmax(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        ap = _shift(atr)
        F["atr"], F["atr_prev"] = atr, ap
        for span in (20, 50, 200):
            F[f"ema{span}"] = _ema(c, span)
            F[f"ema{span}_prev"] = _shift(F[f"ema{span}"])
        ema20, ema50, ema200 = F["ema20"], F["ema50"], F["ema200"]
        vol_base = _roll(_shift(v), 20, "mean")
        F["vol_base"] = vol_base
        F["rvol"] = np.where(pace >= rules.min_rvol_pace, v / (vol_base * pace), np.nan)
        rng = h - l
        clv = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1.0), 0.5)
        F["clv"] = clv
        h1, l1 = _shift(h), _shift(l)
        F["high60_prev"] = _roll(h1, 60, "max")
        F["high20_prev"] = high20 = _roll(h1, 20, "max")
        F["low20_prev"] = low20 = _roll(l1, 20, "min")
        F["low_n_prev"] = low_n = _roll(l1, rules.pivot_low_window, "min")
        F["high252"] = _roll(h, 252, "max")
        F["ret63"] = c / _shift(c, 63) - 1
        F["ret1"] = c / prev_c - 1
        # Liquidity through the PRIOR session: a forming bar's partial volume must not rank a name.
        F["dollar_vol20"] = _roll(_shift(c * v), 20, "mean")
        F["n_bars"] = np.arange(1, n + 1)
        valid = (F["n_bars"] >= rules.min_history) & (ap > 0) & np.isfinite(ema200)

        # ---- pivot (swing-low reversal) ----
        depth = (F["high60_prev"] - l) / ap
        stretch = (F["ema20_prev"] - l) / ap
        rvol = F["rvol"]
        ctx = (depth >= rules.pivot_depth_atr) & (stretch >= rules.pivot_stretch_atr)
        new_low = l <= low_n + rules.band_atr * ap
        reversal = (clv >= rules.reversal_clv) & ((c - l) >= rules.reversal_lift_atr * ap) & (rvol >= rules.reversal_rvol)
        F["pivot_depth_atr"], F["pivot_stretch_atr"] = depth, stretch
        pivot_trigger = valid & ctx & new_low & reversal
        F["pivot_trigger"] = pivot_trigger
        pivot_stop = l - rules.stop_buffer_atr * ap
        close_depth = (F["high60_prev"] - c) / ap
        close_stretch = (F["ema20_prev"] - c) / ap
        F["pivot_setup"] = (valid & (close_depth >= rules.pivot_depth_atr) & (close_stretch >= rules.pivot_stretch_atr)
                            & (c <= low_n + 1.0 * ap) & ~pivot_trigger)

        # ---- continuation (uptrend pullback or breakout) ----
        trend = ((c > ema50) & (ema20 > ema50) & (ema50 > ema200)
                 & (ema50 > _shift(ema50, rules.trend_slope_sessions)))
        low3 = _roll(l, 3, "min")
        touch20 = low3 <= F["ema20_prev"] + rules.pullback_band_atr * ap
        touch50 = low3 <= F["ema50_prev"] + rules.pullback_band_atr * ap
        pulled = (high20 - low3) >= rules.pullback_depth_atr * ap
        bounce = (c > prev_c) & (clv >= rules.bounce_clv)
        not_chasing = (c - ema20) <= rules.max_stretch_atr * ap
        pullback = valid & trend & pulled & bounce & not_chasing & ((touch20 & (c > ema20)) | (touch50 & (c > ema50)))
        breakout = (valid & trend & (c > high20) & (rvol >= rules.breakout_rvol)
                    & (clv >= rules.breakout_clv) & not_chasing)
        F["trend"] = trend
        F["cont_trigger"] = cont_trigger = pullback | breakout
        kind_trig = np.where(breakout, "breakout", np.where(pullback, "pullback", "")).astype(object)
        cont_stop = np.where(breakout, high20 - rules.breakout_stop_atr * ap, low3 - rules.stop_buffer_atr * ap)
        in_zone = (l <= F["ema20_prev"] + rules.pullback_band_atr * ap) & (c >= ema50 - rules.pullback_band_atr * ap)
        coiling = (c >= high20 - 0.5 * ap) & (((high20 - low20) / ap) <= 5.0)
        F["cont_setup"] = valid & trend & (in_zone | coiling) & ~cont_trigger

    _lifecycle(F, "pivot", pivot_trigger, pivot_stop, rules)
    _lifecycle(F, "cont", cont_trigger, cont_stop, rules)
    tpos = F["cont_tpos"]
    F["cont_kind"] = np.where(tpos >= 0, kind_trig[np.maximum(tpos, 0)], "").astype(object)
    F["_index"] = df.index
    return F


def _lifecycle(F: dict, fam: str, trig: np.ndarray, stop: np.ndarray, rules: Rules) -> None:
    """Fill ``{fam}_state``, ``{fam}_tpos`` (row of the live trigger), ``{fam}_age`` and ``{fam}_stop``."""
    c, h, ap = F["close"], F["high"], F["atr_prev"]
    n = len(c)
    state = np.full(n, "", dtype=object)
    tpos = np.full(n, -1, dtype=np.int64)
    for k in np.flatnonzero(trig):
        state[k], tpos[k] = "trigger", k
        confirmed = False
        for t in range(k + 1, min(n, k + 1 + rules.confirm_sessions)):
            if trig[t]:
                break
            tpos[t] = k
            if c[t] < stop[k]:
                state[t] = "failed"
                break
            confirmed = confirmed or c[t] > h[k]
            if c[t] - c[k] > rules.extended_atr * ap[k]:
                state[t] = "extended"
            else:
                state[t] = "confirmed" if confirmed else "pending"
    setup = F[f"{fam}_setup"] & (state == "")
    F[f"{fam}_state"] = np.where(setup, "setup", state).astype(object)
    F[f"{fam}_tpos"] = tpos
    F[f"{fam}_age"] = np.where(tpos >= 0, np.arange(n) - tpos, -1)
    F[f"{fam}_stop"] = np.where(tpos >= 0, stop[np.maximum(tpos, 0)], np.nan)


class _Cols:
    """Column access as numpy arrays for either a feature DataFrame or a ``compute_feature_arrays`` dict."""

    def __init__(self, f) -> None:
        self._f, self._cache = f, {}
        self.index = f.index if isinstance(f, pd.DataFrame) else f["_index"]

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = self._f[key].to_numpy() if isinstance(self._f, pd.DataFrame) else self._f[key]
        return self._cache[key]

    def __len__(self) -> int:
        return len(self.index)


def columns(f) -> _Cols:
    return f if isinstance(f, _Cols) else _Cols(f)


def trade_plan(f, t: int, fam: str, rules: Rules = RULES) -> dict | None:
    """Entry (the close at row t), stop, and up to two overhead targets for the trigger live at row t."""
    A = columns(f)
    k = int(A[f"{fam}_tpos"][t])
    if k < 0:
        return None
    entry = float(A["close"][t])
    stop = float(A[f"{fam}_stop"][t])
    atr = float(A["atr_prev"][t])
    risk = entry - stop
    if not np.isfinite(risk) or risk <= 0 or not np.isfinite(atr) or atr <= 0:
        return None
    levels = {
        "EMA20": A["ema20"][t], "EMA50": A["ema50"][t], "EMA200": A["ema200"][t],
        "60-day high": A["high60_prev"][t], "52-week high": A["high252"][t],
    }
    # The swing high the move started from: for a pivot, the high of the 20 sessions before the trigger.
    levels["prior swing high"] = A["high20_prev"][k] if fam == "pivot" else A["high20_prev"][t]
    above = sorted((float(p), name) for name, p in levels.items()
                   if np.isfinite(p) and p >= entry + rules.target_min_atr * atr)
    groups: list[dict] = []
    for price, name in above:
        if groups and price - groups[-1]["price"] <= rules.target_merge_atr * atr:
            groups[-1]["levels"].append({"name": name, "price": price})  # anchored on the group's first level
            continue
        groups.append({"price": price, "levels": [{"name": name, "price": price}]})
    targets = groups[:2]
    for mult in (2.0, 3.0):
        if len(targets) >= 2:
            break
        price = entry + mult * risk
        if not targets or price > targets[-1]["price"] + rules.target_merge_atr * atr:
            targets.append({"price": price, "levels": [{"name": f"{mult:.0f}R", "price": price}]})
    for tg in targets:
        tg["pct"] = tg["price"] / entry - 1
        tg["r"] = (tg["price"] - entry) / risk
    return {"entry": entry, "stop": stop, "risk_pct": risk / entry, "risk_atr": risk / atr,
            "targets": targets, "trigger_row": k}
