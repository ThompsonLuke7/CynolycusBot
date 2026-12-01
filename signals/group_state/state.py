"""Group-state components and label, rule ``group-state@1`` (research/group_state_2026-11-30/PREREG.md).

Everything here is causal: a value at session t uses bars up to and including t. The live shadow
takes the last row; the historical test uses the whole series. The thresholds below are the
pre-registered ones. Changing them is a new rule version, never an edit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.corporate_actions import suspect_sessions

STATE_RULE_VERSION = "group-state@1"
TREND_SMA = 50
SLOPE_LAG = 20
BREADTH_SMA = 20
CAPTURE_WINDOW = 20
CAPTURE_MIN_DAYS = 5
HIGH_RECENT, HIGH_PRIOR = 20, 60
DD_WINDOW = 63
BREADTH_MAX = 0.35
CAPTURE_ASYM_MIN = 0.25
LOWER_HIGH_MIN = 0.60
STRONG_BREADTH_MIN = 0.65
# A 2:1 / 3:1 split in an unadjusted cache is a -50% / -67% "return" that the 4x gap guard misses.
SPLIT_RATIOS = (2.0, 3.0, 4.0, 5.0, 10.0, 1.5, 20.0)
SPLIT_TOL = 0.03
STOCK_MIN_COVERAGE = 0.9  # stock scale only: share of a window's sessions with a return
COMPONENTS = ["rel_vs_sma50", "rel_slope20", "breadth20", "capture_asym20", "lower_high_share"]


def session_index(ts: pd.Series) -> pd.DatetimeIndex:
    t = pd.to_datetime(ts, utc=True)
    return pd.DatetimeIndex(t.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None))


def load_bars(path: Path, *, start: str | None = None) -> pd.DataFrame:
    """Daily OHLCV of one ticker, indexed by naive NY session date, oldest first."""
    d = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close", "volume"])
    d.index = session_index(d["timestamp"])
    d = d[~d.index.duplicated(keep="last")].sort_index().drop(columns="timestamp")
    return d.loc[start:] if start else d


def guarded_returns(bars: pd.DataFrame) -> pd.Series:
    """Close-to-close returns with corporate-action sessions set to NaN: the shared 4x gap guard
    (non-organic) plus opening gaps within 3% of a common split ratio."""
    close = pd.to_numeric(bars["close"], errors="coerce")
    ret = close.pct_change()
    flags = suspect_sessions(bars.reset_index(drop=True))
    if not flags.empty:
        bad = flags.loc[~flags["organic"].astype(bool), "idx"].astype(int).to_numpy()
        ret.iloc[bad] = np.nan
    gap = pd.to_numeric(bars["open"], errors="coerce") / close.shift(1)
    split = pd.Series(False, index=bars.index)
    for k in SPLIT_RATIOS:
        split |= ((gap - 1.0 / k).abs() <= SPLIT_TOL / k) | ((gap - k).abs() <= SPLIT_TOL * k)
    ret[split] = np.nan
    return ret


def build_panel(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """ret / lvl / hi panels (sessions x tickers). ``lvl`` is a corporate-action-safe level rebuilt
    from guarded returns; ``hi`` is the day's high on the same scale."""
    ret = pd.DataFrame({t: guarded_returns(b) for t, b in bars.items()}).sort_index()
    close = pd.DataFrame({t: b["close"] for t, b in bars.items()}).reindex(ret.index)
    high = pd.DataFrame({t: b["high"] for t, b in bars.items()}).reindex(ret.index)
    present = close.notna()
    lvl = (1.0 + ret.fillna(0.0)).cumprod().where(present)
    hi = (high * lvl / close).where(present)
    return {"ret": ret, "lvl": lvl, "hi": hi}


def _member_mask(members, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    if isinstance(members, pd.DataFrame):
        return members.reindex(index=index, columns=columns, fill_value=False).astype(bool)
    cols = [c for c in members if c in columns]
    m = pd.DataFrame(False, index=index, columns=columns)
    m[cols] = True
    return m


def group_components(panel: dict[str, pd.DataFrame], members, bench_ret: pd.Series,
                     *, min_members: int = 20) -> pd.DataFrame:
    """Per-session components, flags and label for one group (rule group-state@1).

    ``members``: a ticker list (fixed) or a boolean DataFrame (sessions x tickers) when membership
    changes month to month. ``bench_ret``: the benchmark's daily return (SPY for the label)."""
    ret, lvl, hi = panel["ret"], panel["lvl"], panel["hi"]
    m = _member_mask(members, ret.index, ret.columns)
    r = ret.where(m)
    n_present = r.notna().sum(axis=1)
    g = r.mean(axis=1).where(n_present >= min_members)
    b = bench_ret.reindex(ret.index)
    g_idx = (1.0 + g.fillna(0.0)).cumprod()
    rel = g_idx / (1.0 + b.fillna(0.0)).cumprod()
    out = pd.DataFrame(index=ret.index)
    out["n_members"] = m.sum(axis=1)
    out["n_present"] = n_present
    out["group_ret"] = g
    out["rel_vs_sma50"] = rel / rel.rolling(TREND_SMA, min_periods=TREND_SMA).mean() - 1.0
    out["rel_slope20"] = rel / rel.shift(SLOPE_LAG) - 1.0
    out["rel_ret_60"] = rel / rel.shift(60) - 1.0
    sma = lvl.rolling(BREADTH_SMA, min_periods=BREADTH_SMA).mean()
    above = (lvl > sma).astype(float).where(lvl.notna() & sma.notna())
    valid = above.notna() & m
    out["breadth20"] = (above.where(valid).sum(axis=1) / valid.sum(axis=1)).where(valid.sum(axis=1) >= min_members)
    up, dn = (b > 0).astype(float), (b < 0).astype(float)
    gz = g.fillna(0.0)
    w = CAPTURE_WINDOW

    def _cap(mask):
        num = (gz * mask).rolling(w, min_periods=w).sum()
        den = (b.fillna(0.0) * mask).rolling(w, min_periods=w).sum()
        cnt = mask.rolling(w, min_periods=w).sum()
        return (num / den).where((cnt >= CAPTURE_MIN_DAYS) & (den.abs() > 1e-12))

    out["up_capture20"], out["down_capture20"] = _cap(up), _cap(dn)
    out["capture_asym20"] = out["down_capture20"] - out["up_capture20"]
    recent = hi.rolling(HIGH_RECENT, min_periods=HIGH_RECENT).max()
    prior = hi.shift(HIGH_RECENT).rolling(HIGH_PRIOR - HIGH_RECENT, min_periods=HIGH_PRIOR - HIGH_RECENT).max()
    lower = (recent < prior).astype(float).where(recent.notna() & prior.notna())
    lv = lower.notna() & m
    out["lower_high_share"] = (lower.where(lv).sum(axis=1) / lv.sum(axis=1)).where(lv.sum(axis=1) >= min_members)
    out["dd63"] = g_idx / g_idx.rolling(DD_WINDOW, min_periods=DD_WINDOW).max() - 1.0
    out = out.join(label(out))
    return out


def label(c: pd.DataFrame) -> pd.DataFrame:
    """Flags, n_flags and state from the components (pre-registered thresholds)."""
    f = pd.DataFrame(index=c.index)
    f["F_trend"] = (c["rel_vs_sma50"] < 0) & (c["rel_slope20"] < 0)
    f["F_breadth"] = c["breadth20"] < BREADTH_MAX
    f["F_capture"] = c["capture_asym20"] > CAPTURE_ASYM_MIN
    f["F_lowerhigh"] = c["lower_high_share"] > LOWER_HIGH_MIN
    known = c[COMPONENTS].notna().all(axis=1)
    n = f.sum(axis=1).astype(float).where(known)
    strong = (n == 0) & (c["rel_vs_sma50"] > 0) & (c["rel_slope20"] > 0) & (c["breadth20"] > STRONG_BREADTH_MIN)
    state = np.select([~known, n >= 3, n == 2, strong], ["UNKNOWN", "BREAKDOWN", "WEAKENING", "STRONG"], "NORMAL")
    f["n_flags"] = n
    f["state"] = state
    f["state_rule"] = STATE_RULE_VERSION
    return f


def exposure_loadings(ret: pd.DataFrame, core_ret: pd.Series, bench_ret: pd.Series, *,
                      end: pd.Timestamp, window: int = 120, min_obs: int = 100) -> pd.DataFrame:
    """Each ticker's loading on the core basket's return BEYOND the benchmark, over the ``window``
    sessions strictly before ``end``: r_i = a + b1*bench + b2*core_resid, core_resid = core - beta*bench."""
    idx = ret.index[ret.index < end][-window:]
    q, c = bench_ret.reindex(idx), core_ret.reindex(idx)
    ok = q.notna() & c.notna()
    beta = np.polyfit(q[ok], c[ok], 1)[0]
    resid = (c - beta * q).where(ok)
    rows = []
    for t in ret.columns:
        y = ret.loc[idx, t]
        k = y.notna() & ok
        if k.sum() < min_obs:
            continue
        X = np.column_stack([np.ones(k.sum()), q[k], resid[k]])
        coef, res, *_ = np.linalg.lstsq(X, y[k].to_numpy(), rcond=None)
        dof = k.sum() - 3
        sigma2 = float(((y[k].to_numpy() - X @ coef) ** 2).sum() / dof)
        se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
        rows.append((t, float(coef[2]), float(coef[2] / se[2]) if se[2] > 0 else np.nan, int(k.sum())))
    return pd.DataFrame(rows, columns=["ticker", "ai_loading", "ai_tstat", "n_obs"]).set_index("ticker")


STATE_CODES = {"UNKNOWN": -1, "NORMAL": 0, "WEAKENING": 1, "BREAKDOWN": 2, "STRONG": 3}


def stock_components(panel: dict[str, pd.DataFrame], bench_ret: pd.Series) -> dict[str, pd.DataFrame]:
    """group-state@1 for every column as its own one-member group (min_members=1), vectorised.
    Returns component frames (sessions x tickers) plus ``n_flags`` and ``state_code`` (STATE_CODES).
    Equal to ``group_components(panel, [t], bench, min_members=1)`` per column for a name that traded
    throughout (tested). Coverage rule (fix 2026-12-01): a window-based component is NaN unless the name
    has a guarded return on >= STOCK_MIN_COVERAGE of the window's sessions and, for the slopes, a bar at
    the window's start. Without it, sessions before a listing (or with no bar) counted as flat
    zero-return history: a stock listed yesterday had a 50-session trend and capture ratios like -195."""
    ret, lvl, hi = panel["ret"], panel["lvl"], panel["hi"]
    b = bench_ret.reindex(ret.index)
    g_idx = (1.0 + ret.fillna(0.0)).cumprod()
    rel = g_idx.div((1.0 + b.fillna(0.0)).cumprod(), axis=0)
    has_ret = ret.notna().astype(float)

    def _covered(w: int) -> pd.DataFrame:
        return lvl.notna() & (has_ret.rolling(w, min_periods=1).sum() >= np.ceil(STOCK_MIN_COVERAGE * w))

    out = {"rel_vs_sma50": (rel / rel.rolling(TREND_SMA, min_periods=TREND_SMA).mean() - 1.0).where(_covered(TREND_SMA)),
           "rel_slope20": (rel / rel.shift(SLOPE_LAG) - 1.0).where(_covered(SLOPE_LAG) & lvl.shift(SLOPE_LAG).notna()),
           "rel_ret_60": (rel / rel.shift(60) - 1.0).where(_covered(60) & lvl.shift(60).notna())}
    sma = lvl.rolling(BREADTH_SMA, min_periods=BREADTH_SMA).mean()
    out["breadth20"] = (lvl > sma).astype(float).where(lvl.notna() & sma.notna() & ret.notna())
    up, dn = (b > 0).astype(float), (b < 0).astype(float)
    gz = ret.fillna(0.0)
    w = CAPTURE_WINDOW

    def _cap(mask):
        num = gz.mul(mask, axis=0).rolling(w, min_periods=w).sum()
        den = (b.fillna(0.0) * mask).rolling(w, min_periods=w).sum()
        cnt = mask.rolling(w, min_periods=w).sum()
        ok = (cnt >= CAPTURE_MIN_DAYS) & (den.abs() > 1e-12)
        return num.div(den, axis=0).where(ok, axis=0).where(_covered(w))

    out["up_capture20"], out["down_capture20"] = _cap(up), _cap(dn)
    out["capture_asym20"] = out["down_capture20"] - out["up_capture20"]
    recent = hi.rolling(HIGH_RECENT, min_periods=HIGH_RECENT).max()
    prior = hi.shift(HIGH_RECENT).rolling(HIGH_PRIOR - HIGH_RECENT, min_periods=HIGH_PRIOR - HIGH_RECENT).max()
    out["lower_high_share"] = (recent < prior).astype(float).where(recent.notna() & prior.notna() & ret.notna())
    known = out["rel_vs_sma50"].notna() & out["rel_slope20"].notna() & out["breadth20"].notna() \
        & out["capture_asym20"].notna() & out["lower_high_share"].notna()
    f_trend = (out["rel_vs_sma50"] < 0) & (out["rel_slope20"] < 0)
    f_breadth = out["breadth20"] < BREADTH_MAX
    f_cap = out["capture_asym20"] > CAPTURE_ASYM_MIN
    f_lh = out["lower_high_share"] > LOWER_HIGH_MIN
    n = (f_trend.astype(int) + f_breadth.astype(int) + f_cap.astype(int) + f_lh.astype(int)).astype(float).where(known)
    strong = (n == 0) & (out["rel_vs_sma50"] > 0) & (out["rel_slope20"] > 0) & (out["breadth20"] > STRONG_BREADTH_MIN)
    code = np.select([~known.to_numpy(), (n >= 3).to_numpy(), (n == 2).to_numpy(), strong.to_numpy()],
                     [STATE_CODES["UNKNOWN"], STATE_CODES["BREAKDOWN"], STATE_CODES["WEAKENING"], STATE_CODES["STRONG"]],
                     STATE_CODES["NORMAL"])
    out["n_flags"] = n
    out["state_code"] = pd.DataFrame(code, index=ret.index, columns=ret.columns)
    return out
