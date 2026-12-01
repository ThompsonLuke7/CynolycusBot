"""E14: should size be cut when the market is OVEREXTENDED (and added when washed out)?

Pre-registered 2026-11-26 ~16:30 ET, before any result was computed. User's hypothesis: "add when
it's completely risk-off, because that's when the most gains come from; cut when it's way too
overextended, or else we're cutting when the biggest rebound happens." E1/E2/E7-M tested the
RISK_OFF half; the overextension half was never tested.

Measure (known at the close of t): extension = index close / SMA50 - 1, ranked against its own
history up to t (expanding percentile, at least 500 prior sessions; no future data).
  OVEREXTENDED  percentile >= 0.90 (top decile)      WASHED_OUT  percentile <= 0.10
  MIDDLE        everything else
Secondary measure: RSI14 (Wilder) >= 70 / <= 30.

Part A, indexes (regime_40y panel; Nasdaq-100 1986+, S&P 500 1962+):
  forward 20-session return and path max drawdown from the close of t, by bucket and decade.
  CI: 20-session block bootstrap of (bucket mean - MIDDLE mean), 1,000 draws.
  Books (E2 conventions: weight decided at the close of t, traded at the close of t+1, cash earns
  the 3-month bill, 2 bp per unit turnover):
    B&H; CUT_EXT  = 0.5 when OVEREXTENDED else 1;  ADD_WASH = 1.5 when WASHED_OUT else 1 (leverage
    costs the bill rate); BOTH = both rules.  Control: circular shift of each book's flag series
    (>= 250 sessions, 1,000 draws); Sharpe - B&H with a 20-session block-bootstrap CI.
Part B, momentum entries (E7-M's Stage 3 validation bars, top-10 book, 20-session net return):
  mean trade return by the Nasdaq-100 extension bucket of the last session strictly before the bar.
  CI: E7-M's 4-week block bootstrap of (bucket mean - MIDDLE mean).
Decision (fixed now):
  "cut when overextended" is SUPPORTED for a book only if OVEREXTENDED forward return < MIDDLE with
  the CI below 0 AND (index) CUT_EXT's Sharpe gain has a CI above 0 and beats the shifted control's
  95th percentile. "Add when washed out" uses the mirror rule. Anything else is reported with its
  MDE as "not supported here", not as a rejection.

    PYTHONPATH=. .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e14_overextension.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_common as rc  # noqa: E402

SEED = 20261126
DRAWS = 1000
H = 20
MIN_HISTORY = 500
BUCKETS = ("WASHED_OUT", "MIDDLE", "OVEREXTENDED")


def expanding_pct(x: pd.Series) -> pd.Series:
    """Percentile of x[t] among x[..t] (inclusive), NaN before MIN_HISTORY observations."""
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    hist: list[float] = []
    import bisect
    for i, val in enumerate(v):
        if not np.isfinite(val):
            continue
        bisect.insort(hist, val)
        if len(hist) >= MIN_HISTORY:
            out[i] = bisect.bisect_right(hist, val) / len(hist)
    return pd.Series(out, index=x.index)


def rsi14(close: pd.Series) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    au = up.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ad = dn.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return 100 - 100 / (1 + au / ad)


def buckets_from(pct: pd.Series) -> pd.Series:
    b = pd.Series(np.where(pct >= 0.9, "OVEREXTENDED", np.where(pct <= 0.1, "WASHED_OUT", "MIDDLE")), index=pct.index)
    return b.where(pct.notna())


def block_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, rng, block: int) -> tuple[float, float, float]:
    """Mean(y[a]) - mean(y[b]) with a moving-block bootstrap CI over the time index."""
    n = len(y)
    est = float(np.nanmean(y[a]) - np.nanmean(y[b]))
    starts = np.arange(0, n - block)
    out = np.empty(DRAWS)
    for k in range(DRAWS):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block)])
        ya, yb = y[idx][a[idx]], y[idx][b[idx]]
        out[k] = np.nanmean(ya) - np.nanmean(yb) if len(ya) and len(yb) else np.nan
    return est, float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def book_returns(close: pd.Series, bill: pd.Series, w: pd.Series) -> pd.Series:
    """Weight decided at close t, held from close t+1 to t+2 (E2: trade at the next close)."""
    r = close.pct_change()
    held = w.shift(2)  # decided at t, traded at the close of t+1, earns t+1 -> t+2
    rf = (bill / 100 / 252).reindex(close.index).ffill(limit=rc.CARRY_LIMIT)
    turn = held.diff().abs().fillna(0)
    return (held * r + (1 - held) * rf - turn * 0.0002).dropna()


def sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(252))


def part_a(target: str, rng) -> dict:
    fr, _ = rc.build_frame(target)
    fr = fr.loc[:, ~fr.columns.duplicated()]  # build_frame("spx") carries the spx column twice
    close = fr[target].dropna()
    ext = close / close.rolling(50, min_periods=50).mean() - 1
    pct = expanding_pct(ext)
    b = buckets_from(pct)
    rsi = rsi14(close)
    df = pd.DataFrame({"bucket": b, "rsi": rsi, "ret": fr["fwd_ret20"].reindex(close.index),
                       "mdd": fr["fwd_mdd20"].reindex(close.index), "state": fr["state"].reindex(close.index)}).dropna(subset=["bucket"])
    out: dict = {"span": [str(df.index[0].date()), str(df.index[-1].date())], "days": int(len(df))}
    ok = df["ret"].notna()
    y_r, y_m = df["ret"].to_numpy(), df["mdd"].to_numpy()
    tab = df[ok].groupby("bucket").agg(days=("ret", "size"), ret20=("ret", "mean"), mdd20=("mdd", "mean"),
                                       p_mdd_le_5=("mdd", lambda s: (s <= -0.05).mean()))
    out["by_bucket"] = tab.reindex(BUCKETS).round(4).to_dict("index")
    mid = (df["bucket"] == "MIDDLE").to_numpy() & ok.to_numpy()
    for name in ("OVEREXTENDED", "WASHED_OUT"):
        m = (df["bucket"] == name).to_numpy() & ok.to_numpy()
        out[f"{name}_minus_MIDDLE_ret20"] = block_diff(y_r, m, mid, rng, H)
        out[f"{name}_minus_MIDDLE_mdd20"] = block_diff(y_m, m, mid, rng, H)
    hi, lo = (df["rsi"] >= 70).to_numpy() & ok.to_numpy(), (df["rsi"] <= 30).to_numpy() & ok.to_numpy()
    rest = ok.to_numpy() & ~hi & ~lo
    out["RSI_ge70_minus_rest_ret20"] = block_diff(y_r, hi, rest, rng, H)
    out["RSI_le30_minus_rest_ret20"] = block_diff(y_r, lo, rest, rng, H)
    dec = df[ok].assign(decade=(df[ok].index.year // 10) * 10)
    out["by_decade_ret20"] = dec.pivot_table(index="decade", columns="bucket", values="ret", aggfunc="mean").reindex(columns=list(BUCKETS)).round(4).to_dict("index")
    out["overlap_with_vote"] = df.groupby("bucket")["state"].value_counts(normalize=True).round(3).unstack().reindex(BUCKETS).to_dict("index")

    bill = fr["tbill3m"]
    flags = {"CUT_EXT": (b == "OVEREXTENDED"), "ADD_WASH": (b == "WASHED_OUT")}
    weights = {
        "B&H": pd.Series(1.0, index=close.index),
        "CUT_EXT": pd.Series(np.where(flags["CUT_EXT"], 0.5, 1.0), index=close.index).where(b.reindex(close.index).notna(), 1.0),
        "ADD_WASH": pd.Series(np.where(flags["ADD_WASH"], 1.5, 1.0), index=close.index).where(b.reindex(close.index).notna(), 1.0),
    }
    weights["BOTH"] = weights["CUT_EXT"] * weights["ADD_WASH"]
    start = df.index[0]
    rets = {k: book_returns(close, bill, w).loc[start:] for k, w in weights.items()}
    base = rets["B&H"]
    books = {}
    for k, r in rets.items():
        eq = (1 + r).cumprod()
        books[k] = {"cagr": float(eq.iloc[-1] ** (252 / len(r)) - 1), "sharpe": sharpe(r),
                    "mdd": float((eq / eq.cummax() - 1).min()), "mean_weight": float(weights[k].loc[start:].mean())}
    for k in ("CUT_EXT", "ADD_WASH", "BOTH"):
        d = books[k]["sharpe"] - books["B&H"]["sharpe"]
        r, n = rets[k].to_numpy(), len(base)
        bb = base.to_numpy()
        boot = np.empty(DRAWS)
        starts = np.arange(0, n - H)
        for j in range(DRAWS):
            idx = np.concatenate([np.arange(s, s + H) for s in rng.choice(starts, n // H)])
            boot[j] = (r[idx].mean() / r[idx].std() - bb[idx].mean() / bb[idx].std()) * np.sqrt(252)
        null = []
        wk = weights[k].loc[start:]
        bh_sharpe = sharpe(book_returns(close.loc[start:], bill, pd.Series(1.0, index=wk.index)))
        for s in rng.integers(250, len(wk) - 250, DRAWS):
            ws = pd.Series(np.roll(wk.to_numpy(), s), index=wk.index)
            null.append(sharpe(book_returns(close.loc[start:], bill, ws)) - bh_sharpe)
        books[k]["sharpe_minus_bh"] = d
        books[k]["ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        books[k]["shift_null_p95"] = float(np.percentile(null, 95))
        books[k]["placebo_pct"] = float((np.array(null) < d).mean() * 100)
    out["books"] = books
    return out


def part_b(rng) -> dict:
    import e7_momentum_policy as e7

    bar_ts, r_top, r_all, blocks = e7.load_validation()
    fr, _ = rc.build_frame("ndx")
    close = fr["ndx"].dropna()
    ext = close / close.rolling(50, min_periods=50).mean() - 1
    daily = pd.DataFrame({"bucket": buckets_from(expanding_pct(ext)), "rsi": rsi14(close)}).dropna(subset=["bucket"])
    ix = e7.map_to_bars(bar_ts, daily, by_available_at=False)
    keep = (ix >= 0) & np.isfinite(r_top)
    b = daily["bucket"].to_numpy()[ix[keep]]
    r, ra, bl = r_top[keep], r_all[keep], blocks[keep]
    df = pd.DataFrame({"bucket": b, "r_top": r, "sel": r - ra})
    out = {"bars": int(keep.sum()), "first": str(bar_ts[keep][0].date()), "last": str(bar_ts[keep][-1].date()),
           "by_bucket": df.groupby("bucket").agg(bars=("r_top", "size"), r_top=("r_top", "mean"),
                                                p10=("r_top", lambda s: s.quantile(0.1)), selection=("sel", "mean")).reindex(BUCKETS).round(4).to_dict("index")}
    ub = np.unique(bl, return_inverse=True)[1]
    nb = ub.max() + 1
    groups = [np.flatnonzero(ub == g) for g in range(nb)]
    mid = b == "MIDDLE"
    for name in ("OVEREXTENDED", "WASHED_OUT"):
        m = b == name
        est = float(r[m].mean() - r[mid].mean()) if m.any() else np.nan
        boot = np.empty(DRAWS)
        for k in range(DRAWS):
            idx = np.concatenate([groups[g] for g in rng.integers(0, nb, nb)])
            mm, md = m[idx], mid[idx]
            boot[k] = r[idx][mm].mean() - r[idx][md].mean() if mm.any() and md.any() else np.nan
        out[f"{name}_minus_MIDDLE"] = [est, float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]
    return out


def main() -> int:
    rng = np.random.default_rng(SEED)
    res = {"ndx": part_a("ndx", rng), "spx": part_a("spx", rng), "momentum_validation": part_b(rng)}
    (rc.OUT / "e14_overextension_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
