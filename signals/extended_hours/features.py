"""Extended-hours context block: what happened before the open (pre-market) and after the previous
close (after-hours), per symbol and session, as a separate feature block next to the
regular-session bars. Regular-session series and their indicators are never mixed with these bars.

Two vectorized stages (multi-symbol frames, column `symbol`):
  1. `aggregate_session_minutes(minute_bars)`: per (symbol, session_date) totals of the pre-market
     [04:00, pm_end) and the after-hours [close + 1 min, close + 4h) 1-minute bars (the close minute
     holds the closing auction, which is regular-session trading). Run it one session file at a time;
     its output is small.
  2. `extended_hours_features(pre, post, daily)`: joins those totals to the official daily bars
     (prior close / high / low, ATR, ADV) and computes the block.

Decision timing. Every row has `available_at` = session_date at `pm_end` (ET) + `delay`. With the
free SIP plan (bars ~15 minutes late) the default is 09:30 + 16 min = 09:46 ET. A decision before
`available_at` must not read the row. After-hours fields describe the PREVIOUS session's evening.

Missing data is not zero. `pm_has_data` / `ah_has_data` say whether any extended-hours trade printed.
Volumes are a true 0 when nothing traded; every price-based field is NaN then. Booleans that depend
on prices (`pm_broke_pdh`, ...) are floats 1/0/NaN.

Prices (`prior_close`, `pm_high`, `pm_low`, ...) are levels in the source store's adjustment basis
(research: split+dividend adjusted as of the fetch). Use the ratio fields as model inputs; absolute
price/volume thresholds need raw data.
"""
from __future__ import annotations

from datetime import time, timedelta

import numpy as np
import pandas as pd

from core.calendar import session_close_time
from core.session_bars import ET, SIP_FREE_DELAY, label_sessions

FEATURE_VERSION = "extended-hours-block@1"
PM_END = time(9, 30)
DRIFT_ANCHOR = time(8, 0)
REL_LOOKBACK, REL_MIN_SESSIONS = 20, 5
ATR_LEN, ADV_LEN = 14, 20

PRE_COLS = ["pm_bars", "pm_volume", "pm_pv", "pm_open", "pm_high", "pm_low", "pm_last", "pm_last_0800"]
POST_COLS = ["ah_bars", "ah_volume", "ah_pv", "ah_high", "ah_low", "ah_last"]
FEATURES = [
    "pm_has_data", "pm_bars", "pm_volume", "pm_dollar_volume", "pm_volume_rel", "pm_volume_vs_adv",
    "pm_gap_pct", "pm_high_gap_pct", "pm_low_gap_pct", "pm_range_pct", "pm_range_atr", "pm_close_pos",
    "pm_vwap_dev", "pm_drift_0800", "pm_high_vs_pdh", "pm_low_vs_pdl", "pm_broke_pdh", "pm_broke_pdl",
    "ah_has_data", "ah_bars", "ah_volume", "ah_volume_rel", "ah_return", "ah_range_pct",
]
LEVELS = ["prior_close", "prior_high", "prior_low", "pm_high", "pm_low", "atr_prior", "adv_prior"]


def _minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def aggregate_session_minutes(minute_bars: pd.DataFrame, *, pm_end: time = PM_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (symbol, session_date) pre-market and after-hours totals from 1-minute bars.

    Pre-market keeps bars with start >= 04:00 and end <= pm_end. Returns (pre, post) frames keyed by
    symbol and session_date (the evening's own session for `post`).
    """
    lab = label_sessions(minute_bars, bar_minutes=1, by="symbol")
    lab = lab[lab["volume"] > 0]
    if "vwap" not in lab.columns:
        raise ValueError("minute bars need a vwap column (Alpaca serves it)")
    lab["pv"] = lab["vwap"] * lab["volume"]
    local = lab["bar_end"].dt.tz_convert(ET)
    end_min = local.dt.hour * 60 + local.dt.minute
    keys = ["symbol", "session_date"]

    pre = lab[(lab["segment"] == "pre") & (end_min <= _minutes(pm_end))]
    g = pre.groupby(keys, sort=True)
    pre_agg = g.agg(pm_bars=("close", "size"), pm_volume=("volume", "sum"), pm_pv=("pv", "sum"),
                    pm_open=("open", "first"), pm_high=("high", "max"), pm_low=("low", "min"),
                    pm_last=("close", "last"))
    early = pre[end_min.loc[pre.index] <= _minutes(DRIFT_ANCHOR)]
    pre_agg["pm_last_0800"] = early.groupby(keys)["close"].last()
    pre_agg = pre_agg.reset_index()

    # The closing auction prints at the close (16:00:00) and lands in the first after-hours minute;
    # it is regular-session volume (10.7M AAPL shares on 2026-11-06), so after-hours starts one minute later.
    start_local = lab["timestamp"].dt.tz_convert(ET)
    start_min = start_local.dt.hour * 60 + start_local.dt.minute
    close_min = lab["session_date"].map({d: _minutes(session_close_time(d)) for d in lab["session_date"].unique()})
    post = lab[(lab["segment"] == "post") & (start_min > close_min)]
    post_agg = post.groupby(keys, sort=True).agg(
        ah_bars=("close", "size"), ah_volume=("volume", "sum"), ah_pv=("pv", "sum"),
        ah_high=("high", "max"), ah_low=("low", "min"), ah_last=("close", "last")).reset_index()
    return pre_agg[keys + PRE_COLS], post_agg[keys + POST_COLS]


def _daily_context(daily: pd.DataFrame) -> pd.DataFrame:
    """Prior-session levels, ATR and ADV known before each session opens."""
    need = {"symbol", "session_date", "open", "high", "low", "close", "volume"}
    missing = need - set(daily.columns)
    if missing:
        raise ValueError(f"daily bars missing {sorted(missing)}")
    d = daily[list(need)].sort_values(["symbol", "session_date"]).reset_index(drop=True)
    if d.duplicated(["symbol", "session_date"]).any():
        raise ValueError("duplicate daily bars")
    g = d.groupby("symbol", sort=False)
    d["prior_date"] = g["session_date"].shift(1)
    d["prior_close"] = g["close"].shift(1)
    d["prior_high"] = g["high"].shift(1)
    d["prior_low"] = g["low"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["prior_close"]).abs(),
                    (d["low"] - d["prior_close"]).abs()], axis=1).max(axis=1, skipna=False)
    d["_tr"] = tr
    # through the previous session only: shift(1) after the rolling window
    d["atr_prior"] = g["_tr"].transform(lambda s: s.rolling(ATR_LEN, min_periods=ATR_LEN).mean().shift(1))
    d["adv_prior"] = g["volume"].transform(lambda s: s.rolling(ADV_LEN, min_periods=ADV_LEN).mean().shift(1))
    return d.drop(columns=["_tr"])


def _prior_mean(frame: pd.DataFrame, col: str) -> pd.Series:
    """Mean of `col` over the previous REL_LOOKBACK sessions of the same symbol (today excluded)."""
    return frame.groupby("symbol", sort=False)[col].transform(
        lambda s: s.shift(1).rolling(REL_LOOKBACK, min_periods=REL_MIN_SESSIONS).mean())


def extended_hours_features(pre: pd.DataFrame, post: pd.DataFrame, daily: pd.DataFrame, *,
                            pm_end: time = PM_END, delay: timedelta = SIP_FREE_DELAY) -> pd.DataFrame:
    """One row per (symbol, session_date) of `daily` with the extended-hours block.

    daily: official daily bars, columns symbol, session_date (date), open, high, low, close, volume.
    Rows are the sessions in `daily` (the symbol traded in the regular session).
    """
    d = _daily_context(daily)
    out = d.merge(pre, on=["symbol", "session_date"], how="left", validate="one_to_one")
    post_prev = post.rename(columns={"session_date": "prior_date"})
    out = out.merge(post_prev, on=["symbol", "prior_date"], how="left", validate="one_to_one")

    out["pm_has_data"] = out["pm_bars"].fillna(0) > 0
    out["ah_has_data"] = out["ah_bars"].fillna(0) > 0
    for c in ("pm_bars", "pm_volume", "pm_pv", "ah_bars", "ah_volume", "ah_pv"):
        out[c] = out[c].fillna(0.0)
    # after-hours of a session the symbol did not trade before (first row): unknown, not zero
    no_prior = out["prior_date"].isna()
    out.loc[no_prior, ["ah_bars", "ah_volume", "ah_pv"]] = np.nan
    out.loc[no_prior, "ah_has_data"] = False

    pc = out["prior_close"]
    out["pm_dollar_volume"] = out["pm_pv"]
    out["pm_volume_rel"] = out["pm_volume"] / _prior_mean(out, "pm_volume").replace(0, np.nan)
    out["pm_volume_vs_adv"] = out["pm_volume"] / out["adv_prior"].replace(0, np.nan)
    out["pm_gap_pct"] = out["pm_last"] / pc - 1
    out["pm_high_gap_pct"] = out["pm_high"] / pc - 1
    out["pm_low_gap_pct"] = out["pm_low"] / pc - 1
    rng = out["pm_high"] - out["pm_low"]
    out["pm_range_pct"] = rng / pc
    out["pm_range_atr"] = rng / out["atr_prior"].replace(0, np.nan)
    out["pm_close_pos"] = (out["pm_last"] - out["pm_low"]) / rng.replace(0, np.nan)
    vwap = out["pm_pv"] / out["pm_volume"].replace(0, np.nan)
    out["pm_vwap_dev"] = out["pm_last"] / vwap - 1
    out["pm_drift_0800"] = out["pm_last"] / out["pm_last_0800"] - 1
    out["pm_high_vs_pdh"] = out["pm_high"] / out["prior_high"] - 1
    out["pm_low_vs_pdl"] = out["pm_low"] / out["prior_low"] - 1
    has_pm_px = out["pm_has_data"] & out["prior_high"].notna()
    out["pm_broke_pdh"] = np.where(has_pm_px, (out["pm_high"] > out["prior_high"]).astype(float), np.nan)
    out["pm_broke_pdl"] = np.where(has_pm_px, (out["pm_low"] < out["prior_low"]).astype(float), np.nan)

    out["ah_volume_rel"] = out["ah_volume"] / _prior_mean(out, "ah_volume").replace(0, np.nan)
    out["ah_return"] = out["ah_last"] / pc - 1
    out["ah_range_pct"] = (out["ah_high"] - out["ah_low"]) / pc

    open_local = pd.to_datetime(out["session_date"].astype(str)).dt.tz_localize(ET) + pd.Timedelta(
        minutes=_minutes(pm_end))
    out["available_at"] = (open_local + delay).dt.tz_convert("UTC")
    out["prior_session_date"] = out["prior_date"]
    out["feature_version"] = FEATURE_VERSION
    cols = ["symbol", "session_date", "available_at", "prior_session_date"] + FEATURES + [
        c for c in LEVELS if c not in FEATURES] + ["feature_version"]
    return out[cols].sort_values(["symbol", "session_date"]).reset_index(drop=True)
