"""Shared statistics for the fundamentals experiments (02+): per-date rank IC, block bootstrap, MDE.

Conventions (same as experiment 01):
  * per-date Spearman rank IC between a feature and forward excess return, then the mean across dates;
  * CI from a block bootstrap over dates: calendar-year blocks for 12m horizons (overlapping forward
    windows), half-year blocks otherwise; 2,000 draws, seed 7;
  * MDE = 2.8 x bootstrap SE (80% power at a two-sided 5% test);
  * t = mean / SE. The screen's hurdle is |t| >= 3 (Harvey-Liu-Zhu style multiple-testing bar).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 7
N_BOOT = 2000
MIN_CELL = 30


def block_key(dates: pd.Series, horizon: str) -> pd.Series:
    return dates.dt.year if horizon == "12m" else dates.dt.year * 2 + (dates.dt.month > 6)


def block_stats(per_date: pd.Series, horizon: str) -> dict:
    """mean, CI, SE, t, MDE of a per-date statistic, block-bootstrapped over dates."""
    s = per_date.dropna()
    if len(s) < 6:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan, "t": np.nan, "mde": np.nan, "n": len(s)}
    keys = block_key(pd.Series(pd.to_datetime(s.index), index=s.index), horizon)
    grp = s.groupby(keys.values)
    sums, cnts = grp.sum().values, grp.count().values
    rng = np.random.default_rng(SEED)
    k = rng.integers(0, len(sums), (N_BOOT, len(sums)))
    boots = sums[k].sum(axis=1) / cnts[k].sum(axis=1)
    se = float(boots.std())
    m = float(s.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": m, "lo": float(lo), "hi": float(hi), "se": se, "t": m / se if se > 0 else np.nan,
            "mde": 2.8 * se, "n": len(s)}


def ic_per_date(df: pd.DataFrame, feat: str, target: str, min_cell: int = MIN_CELL) -> pd.Series:
    """Spearman rank IC per date (NaN where fewer than min_cell names have both values)."""
    d = df[["date", feat, target]].dropna()
    d = d[d.groupby("date")[feat].transform("size") >= min_cell]
    if d.empty:
        return pd.Series(dtype=float)
    r = d.groupby("date")[[feat, target]].rank()
    r["date"] = d["date"]
    return r.groupby("date").apply(lambda g: g[feat].corr(g[target]), include_groups=False)


def neutralize(df: pd.DataFrame, feat: str, controls: list[str]) -> pd.Series:
    """Residual of the feature's per-date rank on the controls' per-date ranks (OLS within each date)."""
    cols = [feat, *controls]
    d = df[["date", *cols]].dropna()
    ranks = d.groupby("date")[cols].rank(pct=True)
    out = pd.Series(np.nan, index=df.index)
    for _, idx in ranks.groupby(d["date"]).groups.items():
        g = ranks.loc[idx]
        if len(g) < MIN_CELL:
            continue
        X = np.column_stack([np.ones(len(g)), g[controls].values])
        beta, *_ = np.linalg.lstsq(X, g[feat].values, rcond=None)
        out.loc[idx] = g[feat].values - X @ beta
    return out


def spread_per_date(df: pd.DataFrame, feat: str, target: str, q: int = 5) -> pd.Series:
    """Top-quantile minus bottom-quantile mean target per date (feature high = top)."""
    d = df[["date", feat, target]].dropna()
    d = d[d.groupby("date")[feat].transform("size") >= q * 10]
    d["b"] = d.groupby("date")[feat].transform(lambda s: pd.qcut(s.rank(method="first"), q, labels=False))
    m = d.groupby(["date", "b"])[target].mean().unstack()
    return m[q - 1] - m[0]


def fmt(name: str, st: dict, width: int = 62) -> str:
    return (f"{name:<{width}} {st['mean']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}]  t {st['t']:+.1f}"
            f"  MDE {st['mde']:.3f}  n {st['n']}")


def share_scale_flag(p: pd.DataFrame, k: float = 3.0, window: int = 12, min_obs: int = 3,
                     pit: bool = True) -> pd.Series:
    """True where the market cap rests on an implausible share count (added 2026-12-03, experiment 09).

    Some filings tag share counts at the wrong scale (GRMN's 2016 10-K: 189,343 diluted shares instead of
    189.3M, so market cap $9.8M instead of $9.8B), and ADRs carry ordinary-share counts (BABA after its 2019
    8:1 subdivision). Implied shares = mcap / split-adjusted close stays constant across splits, so it is
    comparable over time (mcap / raw close would jump at every split). Point-in-time rule: flag a row whose implied shares are more than k times off the median of the
    same security's previous `window` month-ends (>= min_obs of them). The first rows of a security cannot
    be checked, and a security that is wrong from its first row onward is not caught. pit=False compares with
    the security's whole-panel median instead (look-ahead: for describing data, never for features).
    """
    s = p[["sec_id", "date"]].assign(impl=(p["mcap"] / p["adj_d"]).where(p["mcap"] > 0)).sort_values(["sec_id", "date"])
    if pit:
        med = s.groupby("sec_id")["impl"].transform(lambda x: x.shift(1).rolling(window, min_periods=min_obs).median())
    else:
        med = s.groupby("sec_id")["impl"].transform("median")
    r = s["impl"] / med
    return ((r > k) | (r < 1 / k)).reindex(p.index).fillna(False)
