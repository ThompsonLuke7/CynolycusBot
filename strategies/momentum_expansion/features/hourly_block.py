"""Hourly block for the 1h decision clock (momentum / HTF, user decision 2026-12-01: "9:30 to 4 in 1hr").

At each hourly decision (the end of a 1h session bar: 10:00, 11:00, ..., 16:00; `core.session_bars`
session-bars@2) these features say what has happened TODAY up to that moment. The 4H recipe
(`feature_matrix_4h`) is joined as of the last complete 4H bar, so this block is what is new since then.
Everything is causal: it reads the session's bars that ended at or before the decision, and daily
values from the PREVIOUS session (lagged ATR, prior close). Returns and ranges are in units of the
lagged daily ATR, so they compare across tickers.

  h_minutes          minutes since the 09:30 open at the decision
  h_gap_atr          today's open vs the prior close
  h_ret_open_atr     decision close vs today's open
  h_ret_prev_atr     decision close vs the prior close
  h_bar_ret_atr      the last 1h bar's close vs its open
  h_bar_range_atr    the last 1h bar's high - low
  h_range_atr        today's high - low so far
  h_range_pos        where the close sits in today's range so far (0 = low, 1 = high)
  h_vol_tod          today's volume so far / the mean volume by the same clock time over the prior
                     20 sessions that had a bar at that time (time-of-day normalized)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "America/New_York"
FEATURES = ["h_minutes", "h_gap_atr", "h_ret_open_atr", "h_ret_prev_atr", "h_bar_ret_atr", "h_bar_range_atr",
            "h_range_atr", "h_range_pos", "h_vol_tod"]
VOL_SESSIONS = 20
ATR_LEN = 14


def lagged_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Per session: the PREVIOUS session's close and 14-day ATR (known before the open)."""
    d = daily[["high", "low", "close"]].astype(float).sort_index()
    prev = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ATR_LEN, min_periods=ATR_LEN).mean()
    out = pd.DataFrame({"prior_close": d["close"].shift(1), "atr_prior": atr.shift(1)})
    idx = pd.DatetimeIndex(d.index)
    out.index = (idx.tz_convert(TZ) if idx.tz is not None else idx).strftime("%Y-%m-%d")
    return out[~out.index.duplicated(keep="last")]


def hourly_block(bars_1h: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """bars_1h: one symbol's regular-session 1h bars with timestamp (start, UTC), bar_end (UTC), OHLCV.
    daily: the same symbol's daily OHLC, indexed by session date. Returns FEATURES indexed by bar_end."""
    b = bars_1h.sort_values("bar_end").reset_index(drop=True)
    end = pd.to_datetime(b["bar_end"], utc=True)
    local = end.dt.tz_convert(TZ)
    session = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    lag = lagged_daily(daily).reindex(session.to_numpy())
    atr = lag["atr_prior"].to_numpy()
    prior = lag["prior_close"].to_numpy()
    g = b.groupby(session.to_numpy(), sort=False)
    day_open = g["open"].transform("first").to_numpy(float)
    hi = g["high"].cummax().to_numpy(float)
    lo = g["low"].cummin().to_numpy(float)
    c = b["close"].to_numpy(float)
    cum_vol = g["volume"].cumsum().to_numpy(float)
    minutes = (local.dt.hour * 60 + local.dt.minute - 9 * 60 - 30).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({
            "h_minutes": minutes.astype(float),
            "h_gap_atr": (day_open - prior) / atr,
            "h_ret_open_atr": (c - day_open) / atr,
            "h_ret_prev_atr": (c - prior) / atr,
            "h_bar_ret_atr": (c - b["open"].to_numpy(float)) / atr,
            "h_bar_range_atr": (b["high"].to_numpy(float) - b["low"].to_numpy(float)) / atr,
            "h_range_atr": (hi - lo) / atr,
            "h_range_pos": np.where(hi > lo, (c - lo) / (hi - lo), 0.5),
        })
    # time-of-day volume norm: mean of the same clock's cumulative volume over the prior 20 sessions
    tod = pd.DataFrame({"m": minutes, "v": cum_vol, "s": session.to_numpy()})
    norm = (tod.groupby("m")["v"].transform(lambda v: v.shift(1).rolling(VOL_SESSIONS, min_periods=5).mean()))
    out["h_vol_tod"] = cum_vol / norm.to_numpy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out.index = pd.DatetimeIndex(end, name="bar_end")
    return out[FEATURES]
