"""Synthetic daily bars for the swing watchlist tests (no files, no network)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from core.calendar import is_trading_day, next_trading_day


def sessions(start: date, n: int) -> pd.DatetimeIndex:
    d = start if is_trading_day(start) else next_trading_day(start)
    out = []
    while len(out) < n:
        out.append(d)
        d = next_trading_day(d)
    return pd.DatetimeIndex(pd.to_datetime(out), name="session")


def walk(n: int = 300, *, start: date = date(2025, 6, 2), seed: int = 0, drift: float = 0.0003, vol: float = 0.012,
         price: float = 100.0, volume: float = 1e6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.cumprod(1 + drift + vol * rng.standard_normal(n))
    opn = np.r_[price, close[:-1]] * (1 + 0.002 * rng.standard_normal(n))
    high = np.maximum(opn, close) * (1 + np.abs(0.004 * rng.standard_normal(n)))
    low = np.minimum(opn, close) * (1 - np.abs(0.004 * rng.standard_normal(n)))
    vols = volume * (1 + 0.2 * rng.random(n))
    return pd.DataFrame({"open": opn, "high": high, "low": low, "close": close, "volume": vols}, index=sessions(start, n))


def append(df: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    idx = sessions(next_trading_day(df.index[-1].date()), len(rows))
    return pd.concat([df, pd.DataFrame(rows, index=idx)])


def with_pivot(df: pd.DataFrame, decline: int = 15, step: float = 0.015) -> pd.DataFrame:
    """A steady decline into a high-volume reversal bar (new low, close near the high) as the last row."""
    c = float(df["close"].iat[-1])
    v = float(df["volume"].iloc[-20:].mean())
    rows = []
    for _ in range(decline):
        o, c = c, c * (1 - step)
        rows.append({"open": o, "high": o * 1.002, "low": c * 0.998, "close": c, "volume": v})
    rows.append({"open": c * 0.98, "high": c * 1.005, "low": c * 0.95, "close": c * 1.0, "volume": 3 * v})
    return append(df, rows)


def bar_after(df: pd.DataFrame, close_mult: float, volume_mult: float = 1.0) -> pd.DataFrame:
    c = float(df["close"].iat[-1])
    v = float(df["volume"].iloc[-20:].mean())
    nc = c * close_mult
    return append(df, [{"open": c, "high": max(c, nc) * 1.002, "low": min(c, nc) * 0.998, "close": nc,
                        "volume": v * volume_mult}])
