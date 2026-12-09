"""Session-aware intraday bars: pre-market / regular / after-hours segments, and regular-session
bars that start at the 09:30 open.

Input: intraday bars stamped at their START (UTC), as Alpaca serves them, from a feed that keeps
extended hours (SIP 04:00-20:00 ET; `fetch_intraday(regular_hours_only=False)`). Sub-bars may mix
lengths (the 1-minute 09:30-10:00 bars next to hourly 10:00-16:00 bars) when each row carries its
own `bar_end`; otherwise pass `bar_minutes`.

Segments, by bar start in New York time on a trading day (`core.calendar`):
  pre   04:00 <= start < 09:30
  rth   09:30 <= start < close          (close = 16:00, or 13:00 on early-close days)
  post  close <= start < close + 4h     (extended trading ends 20:00, or 17:00 after an early close)
Bars on non-trading days or outside 04:00..close+4h are dropped and counted in `attrs`.

Regular-session bars use explicit split times (`CLOCKS`): bars run [09:30, b1), [b1, b2), ...,
[bn, close), and split times at or after the close are ignored (early closes). The presets nest,
so every coarser decision time is also a finer one:
  1h: 09:30-10:00, 10-11, 11-12, 12-13, 13-14, 14-15, 15-16
      (user 2026-12-01: "9:30 to 4 split using 1hr". The opening half hour is its own bar, so the first
       decision is at 10:00; hourly history is stored on the clock hour, so exact 09:30-10:30 hours would
       need a 30-minute history of the whole universe. Rows carry `bar_end`, so its length is explicit.)
  2h: 09:30-12:00, 12-14, 14-16
  4h: 09:30-14:00, 14-16                                 (the live 4H split, now with 09:30-10:00
                                                          and without the 16:00-17:00 after-hours)
  1d: 09:30-16:00
`bar_end` is the scheduled end: when the bar is complete, before any feed delay. A bar with no
trades in any sub-bar has no row (trade-print feed); `n_sub` counts the sub-bars that traded.

The closing auction prints at 16:00:00, so it falls in the first after-hours bar and is NOT in these
bars: the last bar closes on the last continuous-trading print, and its volume excludes the cross.
The official close is in the daily bars. (Checked 2026-11-06: the 16:00 one-minute bar's open equals
the official close within 1 bp for only 88% of symbols, so it cannot stand in for it.)
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import time, timedelta

import numpy as np
import pandas as pd

from core.calendar import is_trading_day, session_close_time

ET = "America/New_York"
PRE_START = time(4, 0)
RTH_OPEN = time(9, 30)
POST_LENGTH = timedelta(hours=4)
# SIP bars are served ~15 minutes late on this account (free data plan); one more minute of margin.
# Same value as signals.market_regime.intraday_state.SIP_DELAY.
SIP_FREE_DELAY = timedelta(minutes=16)

SEGMENTS = ("pre", "rth", "post")
CLOCKS: dict[str, tuple[time, ...]] = {
    "1h": (time(10), time(11), time(12), time(13), time(14), time(15)),
    "2h": (time(12), time(14)),
    "4h": (time(14),),
    "1d": (),
}
CLOCK_VERSION = "session-bars@2"   # @2 (2026-12-01): the 1h clock splits at 10:00


def _minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def label_sessions(bars: pd.DataFrame, *, bar_minutes: int | None = None, by: str | None = None) -> pd.DataFrame:
    """Return `bars` with `session_date` (ET date), `segment` and `bar_end` (UTC) columns.

    Each row needs a `bar_end` column, or pass `bar_minutes` for uniform bars. `by` names a symbol
    column for multi-symbol frames. Raises on missing columns, duplicate timestamps within a symbol
    (a bad upstream merge; deduplicating here would hide it) and on a bar that straddles 09:30 or
    the close.
    """
    need = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = need - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing columns {sorted(missing)}")
    df = bars.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    if bar_minutes is not None:
        df["bar_end"] = df["timestamp"] + pd.Timedelta(minutes=bar_minutes)
    elif "bar_end" not in df.columns:
        raise ValueError("pass bar_minutes or a bar_end column")
    df["bar_end"] = pd.to_datetime(df["bar_end"], utc=True, errors="raise")
    keys = [by, "timestamp"] if by else ["timestamp"]
    if df.duplicated(keys).any():
        raise ValueError("duplicate bar timestamps")
    df = df.sort_values(keys).reset_index(drop=True)
    local = df["timestamp"].dt.tz_convert(ET)
    day = local.dt.date
    start_min = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    length = ((df["bar_end"] - df["timestamp"]).dt.total_seconds() // 60).to_numpy()
    end_min = start_min + length

    trading = {d: is_trading_day(d) for d in pd.unique(day)}
    close_min = {d: _minutes(session_close_time(d)) for d, ok in trading.items() if ok}
    is_trading = day.map(trading).to_numpy(bool)
    close = day.map(lambda d: close_min.get(d, -1)).to_numpy(int)
    open_m = _minutes(RTH_OPEN)

    pre = is_trading & (start_min >= _minutes(PRE_START)) & (start_min < open_m)
    rth = is_trading & (start_min >= open_m) & (start_min < close)
    post = is_trading & (start_min >= close) & (start_min < close + POST_LENGTH.seconds // 60)
    straddle = (pre & (end_min > open_m)) | (rth & (end_min > close))
    if straddle.any():
        first = df.loc[straddle, "timestamp"].iloc[0]
        raise ValueError(f"{int(straddle.sum())} bars straddle 09:30 or the close (first {first})")
    segment = np.select([pre, rth, post], list(SEGMENTS), default="")
    keep = segment != ""
    out = df.loc[keep].copy()
    out["session_date"] = day[keep].to_numpy()
    out["segment"] = segment[keep]
    out = out.reset_index(drop=True)
    out.attrs["dropped_non_trading_day"] = int((~is_trading).sum())
    out.attrs["dropped_outside_hours"] = int((is_trading & ~keep).sum())
    return out


def regular_session_bars(labeled: pd.DataFrame, clock: str | Sequence[time], *, by: str | None = None) -> pd.DataFrame:
    """Aggregate the `rth` rows of `label_sessions` output into bars split at `clock`.

    clock: a `CLOCKS` key ("1h", "2h", "4h", "1d") or explicit split times. A sub-bar that
    straddles a split time raises. `by` names a symbol column for multi-symbol frames. Output
    columns: [by,] timestamp (bar start, UTC), bar_end (UTC), session_date, open, high, low, close,
    volume, n_sub, plus trade_count / vwap when present.
    """
    splits = CLOCKS[clock] if isinstance(clock, str) else tuple(clock)
    if list(splits) != sorted(splits) or any(_minutes(s) <= _minutes(RTH_OPEN) for s in splits):
        raise ValueError(f"split times must be increasing and after 09:30, got {splits}")
    if not {"session_date", "segment", "bar_end"} <= set(labeled.columns):
        raise ValueError("pass label_sessions() output")
    df = labeled.loc[labeled["segment"] == "rth"].copy()
    cols = ([by] if by else []) + ["timestamp", "bar_end", "session_date", "open", "high", "low", "close",
                                   "volume", "n_sub"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    local = df["timestamp"].dt.tz_convert(ET)
    start_min = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    end_min = start_min + ((df["bar_end"] - df["timestamp"]).dt.total_seconds() // 60).to_numpy()
    close_min = df["session_date"].map(lambda d: _minutes(session_close_time(d))).to_numpy()
    split_min = np.array([_minutes(s) for s in splits], dtype=int)

    # bar index = number of (in-session) split times at or before the sub-bar start
    slot = (start_min[:, None] >= split_min[None, :]).sum(axis=1) if len(split_min) else np.zeros(len(df), int)
    if len(split_min):
        straddle = ((start_min[:, None] < split_min[None, :]) & (end_min[:, None] > split_min[None, :])
                    & (split_min[None, :] < close_min[:, None])).any(axis=1)
        if straddle.any():
            raise ValueError(f"{int(straddle.sum())} sub-bars straddle a split time {splits}")
    bounds = np.concatenate([[_minutes(RTH_OPEN)], split_min])
    bar_start_min = bounds[slot]
    nxt = np.append(split_min, 10_000)[slot]
    bar_end_min = np.minimum(nxt, close_min)

    midnight = pd.to_datetime(df["session_date"].astype(str)).dt.tz_localize(ET)
    df["_start"] = (midnight + pd.to_timedelta(bar_start_min, unit="m")).dt.tz_convert("UTC").to_numpy()
    df["_end"] = (midnight + pd.to_timedelta(bar_end_min, unit="m")).dt.tz_convert("UTC").to_numpy()
    if "vwap" in df.columns:
        df["_pv"] = df["vwap"] * df["volume"]
    agg = {"open": ("open", "first"), "high": ("high", "max"), "low": ("low", "min"),
           "close": ("close", "last"), "volume": ("volume", "sum"), "n_sub": ("open", "size"),
           "bar_end": ("_end", "first")}
    if "trade_count" in df.columns:
        agg["trade_count"] = ("trade_count", "sum")
    if "_pv" in df.columns:
        agg["_pv"] = ("_pv", "sum")
    keys = ([by] if by else []) + ["session_date", "_start"]
    out = df.sort_values(([by] if by else []) + ["timestamp"]).groupby(keys, sort=True).agg(**agg).reset_index()
    out = out.rename(columns={"_start": "timestamp"})
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["bar_end"] = pd.to_datetime(out["bar_end"], utc=True)
    if "_pv" in out.columns:
        pv = out.pop("_pv")
        out["vwap"] = (pv / out["volume"].where(out["volume"] > 0)).astype(float)
    cols += [c for c in ("trade_count", "vwap") if c in out.columns]
    return out[cols].sort_values(([by] if by else []) + ["timestamp"]).reset_index(drop=True)
