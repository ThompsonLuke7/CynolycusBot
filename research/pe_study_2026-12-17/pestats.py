"""Statistics for the P/E study: fast per-date rank IC, block bootstrap, residualisation, spreads, verdicts.

Conventions (inherited from research/fundamentals_2026-12-01/fstats.py, extended to daily decisions):
  * rank IC = Spearman correlation, per decision date (and per group when grouped), between a signal and the
    forward excess return; the reported value is the mean over dates.
  * Confidence intervals: block bootstrap over dates, calendar blocks of BLOCK_MONTHS (6 in the discovery window,
    3 in the shorter late window), 2,000 draws, seed 7. Blocks are longer than the longest forward window (63
    sessions), so overlapping windows stay inside a block.
  * t = mean / bootstrap SE.  MDE (smallest effect the test could reliably see) = 2.8 x SE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED, N_BOOT = 7, 2000
HURDLE_T = 3.0
COST_ONE_WAY = 0.0010        # 10 bp per side, assumed for the liquid top-1,000 (half-spread + light impact)


def ref_ic(h: int) -> float:
    """A realistic edge to compare against: monthly IC 0.03 (the size of the quality signal that passed the
    fundamentals screen, IC 0.032-0.038), scaled by sqrt(horizon) as for a slow-moving signal."""
    return 0.03 * np.sqrt(h / 21)


def ic_by(df: pd.DataFrame, x: str, y: str, keys: tuple[str, ...] = ("date",), min_n: int = 30):
    """Spearman IC per group (ranks computed within each group). Returns (ic, n) Series indexed by keys."""
    keys = list(keys)
    d = df[[*keys, x, y]].dropna()
    if d.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    d = d[d.groupby(keys, sort=False, observed=True)[x].transform("size") >= min_n]
    if d.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    g = d.groupby(keys, sort=False, observed=True)
    t = d[keys].copy()
    t["a"], t["b"] = g[x].rank().values, g[y].rank().values
    t["ab"], t["aa"], t["bb"] = t["a"] * t["b"], t["a"] ** 2, t["b"] ** 2
    s = t.groupby(keys, sort=True, observed=True).agg(n=("a", "size"), a=("a", "sum"), b=("b", "sum"), ab=("ab", "sum"),
                                         aa=("aa", "sum"), bb=("bb", "sum"))
    cov = s["ab"] - s["a"] * s["b"] / s["n"]
    va, vb = s["aa"] - s["a"] ** 2 / s["n"], s["bb"] - s["b"] ** 2 / s["n"]
    return cov / np.sqrt(va * vb), s["n"]


def pooled_within(df: pd.DataFrame, x: str, y: str, group: str, min_n: int) -> pd.Series:
    """Per date: the name-weighted mean of the within-group ICs (pure peer comparison on both sides)."""
    ic, n = ic_by(df, x, y, ("date", group), min_n)
    if ic.empty:
        return pd.Series(dtype=float)
    w = pd.DataFrame({"ic": ic, "n": n}).dropna()
    w["icn"] = w["ic"] * w["n"]
    s = w.groupby(level="date")[["icn", "n"]].sum()
    return s["icn"] / s["n"]


def bstats(per_date: pd.Series, block_months: int = 6) -> dict:
    s = per_date.dropna()
    if len(s) < 6:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, se=np.nan, t=np.nan, mde=np.nan, n=len(s), pos=np.nan)
    idx = pd.DatetimeIndex(s.index)
    key = (idx.year * 12 + idx.month - 1) // block_months
    grp = s.groupby(key)
    sums, cnts = grp.sum().values, grp.count().values
    rng = np.random.default_rng(SEED)
    k = rng.integers(0, len(sums), (N_BOOT, len(sums)))
    boots = sums[k].sum(axis=1) / cnts[k].sum(axis=1)
    se = float(boots.std())
    m = float(s.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean=m, lo=float(lo), hi=float(hi), se=se, t=m / se if se > 0 else np.nan, mde=2.8 * se,
                n=len(s), pos=float((s > 0).mean()))


def resid_rank(df: pd.DataFrame, x: str, controls: list[str]) -> pd.Series:
    """Per date: residual of the signal's percentile rank on the controls' percentile ranks (OLS).
    df must be sorted by date."""
    cols = [x, *controls]
    d = df[["date", *cols]].dropna()
    out = pd.Series(np.nan, index=df.index)
    if d.empty:
        return out
    R = d.groupby("date", sort=False)[cols].rank(pct=True).to_numpy(float)
    codes = pd.factorize(d["date"])[0]
    cuts = np.flatnonzero(np.diff(codes)) + 1
    res = np.full(len(d), np.nan)
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(d)]):
        if hi - lo < 30:
            continue
        X = np.column_stack([np.ones(hi - lo), R[lo:hi, 1:]])
        b, *_ = np.linalg.lstsq(X, R[lo:hi, 0], rcond=None)
        res[lo:hi] = R[lo:hi, 0] - X @ b
    out.loc[d.index] = res
    return out


def quintile(df: pd.DataFrame, x: str, q: int = 5) -> pd.Series:
    pct = df.groupby("date")[x].rank(pct=True, method="first")
    return np.clip(np.ceil(pct * q) - 1, 0, q - 1)


def spread(df: pd.DataFrame, x: str, y: str, h: int, q: int = 5) -> dict:
    """Top-minus-bottom quintile mean of y per date (top = highest signal), plus turnover and cost at a
    rebalance every h sessions (non-overlapping dates)."""
    d = df[["date", "sec_id", x, y]].dropna().copy()
    d = d[d.groupby("date")[x].transform("size") >= 50]
    if d.empty:
        return {"per_date": pd.Series(dtype=float), "turnover": np.nan, "cost": np.nan}
    d["qq"] = quintile(d, x, q)
    m = d.groupby(["date", "qq"])[y].mean().unstack()
    per_date = m[q - 1] - m[0]
    dates = np.sort(d["date"].unique())[::h]
    top = d[d["qq"] == q - 1].groupby("date")["sec_id"].apply(set)
    bot = d[d["qq"] == 0].groupby("date")["sec_id"].apply(set)
    tos = []
    for a, b in zip(dates[:-1], dates[1:]):
        if a in top.index and b in top.index:
            tt = 1 - len(top[a] & top[b]) / max(len(top[a]), 1)
            tb = 1 - len(bot[a] & bot[b]) / max(len(bot[a]), 1)
            tos.append(tt + tb)
    to = float(np.mean(tos)) if tos else np.nan     # sum of the two books' replaced fractions per rebalance
    cost = 2 * COST_ONE_WAY * to                     # sell + buy on each replaced name, both books
    return {"per_date": per_date, "turnover": to, "cost": cost}


def verdict(st: dict, h: int, late: dict | None = None) -> str:
    """Plain verdict, rules fixed before the run (see 02_pe_tests.py header)."""
    ref = ref_ic(h)
    t, mde = st["t"], st["mde"]
    if not np.isfinite(t):
        return "n/a"
    if abs(t) >= HURDLE_T:
        word = "WORKS (cheap better)" if st["mean"] > 0 else "WORKS, REVERSED (cheap worse)"
        if late is not None and np.isfinite(late.get("mean", np.nan)):
            same = np.sign(late["mean"]) == np.sign(st["mean"])
            word += "; late window same sign" if same else "; late window OPPOSITE sign"
        return word
    if abs(t) >= 2:
        return "HINT, not proven (2 <= |t| < 3)"
    if mde <= ref:
        return "DOESN'T WORK (test could see an edge this size)"
    more = (mde / ref) ** 2
    return f"CAN'T TELL YET (needs ~{more:.1f}x the data)"


def fmt(name: str, st: dict, width: int = 58) -> str:
    return (f"{name:<{width}} {st['mean']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}]  t {st['t']:+5.1f}  "
            f"MDE {st['mde']:.4f}  pos {st['pos']:.0%}  n {st['n']}")
