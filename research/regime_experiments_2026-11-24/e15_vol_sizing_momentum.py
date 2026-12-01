"""E15: should the momentum module size its entries by VOLATILITY (market or per name)?

Pre-registered 2026-11-27, before any result was computed. Question from the user: "what should the
sizing be as it relates to regime volatility?" E2 answered it for index exposure (a 15% volatility
target was the strongest risk reducer over 40 years). E7-M showed that cutting momentum entries by
regime STATE is backwards. Volatility-scaled sizing of momentum entries was never tested.

Data: the same Stage 3 validation set as E7-M (momentum slot L2_20__pit out-of-fold scores, 4H bars
2019-03..2026-04, sealed test never loaded; each trade earns its 20-session return net of the matrix
cost, long only, as the live module trades). Books: top 10 by score (E7-M's book, primary) and top 3
(the deployed momentum top_n, secondary).

Sizing rules (all inputs known before the bar):
  V0  constant size.
  V1  market volatility target, capped: w = min(1, 15% / Nasdaq-100 20-day realised vol, annualised,
      at the last close strictly before the bar's session). 15% is E2's target, not tuned here.
  V2  pure inverse market volatility: w = 1 / that realised vol (no cap). Scale-free metrics, so
      the level does not matter, only the timing.
  V3  equal risk per name inside the book: each name weighted by 1 / its daily ATR% (known at the
      bar), normalised so the book's weights average 1. Book size unchanged.
  V4  V1 and V3 together.
Metrics:
  R  = return per unit of exposure, sum(w*r) / sum(w)  (E7-M's metric).
  S  = mean(x) / sd(x) over bars, x = the bar's sized book return. Trades overlap, so S is only
       comparable between rules, not an annual Sharpe; the block bootstrap handles the overlap.
  T  = mean of the worst 10% of x, divided by mean exposure (left tail per unit exposure).
CIs: E7-M's 4-week block bootstrap of the difference vs V0, 1,000 draws.
Controls (1,000 draws): V1/V2 circular shift of the daily volatility series (>= 60 sessions);
  V3 the same weights shuffled among the names of each bar; V4 both.
Decision (fixed now): a rule is SUPPORTED for momentum entries only if S(rule) - S(V0) > 0 with the
CI above 0 AND it is at or above its control's 95th percentile. Otherwise "not supported here", with
the CI width reported as the minimum detectable effect.

    PYTHONPATH=.:research/regime_experiments_2026-11-24 .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e15_vol_sizing_momentum.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_momentum_policy as e7  # noqa: E402
import regime_common as rc  # noqa: E402

from strategies.momentum_expansion.ablation import eval_stage2 as E  # noqa: E402
from strategies.momentum_expansion.ablation.export_stage2 import FINAL_TEST_START  # noqa: E402

SEED = 20261127
DRAWS = 1000
TARGET_VOL = 0.15


def load_books(ks=(10, 3)):
    panel = E.load_panel(e7.RESULTS, e7.MATRIX, [e7.ARM])
    test_start = pd.Timestamp(FINAL_TEST_START, tz="UTC")
    p = E.before(panel, test_start - pd.Timedelta(days=E.embargo_days(e7.H)))
    del panel
    if p.bar_ts.max() >= test_start:
        raise RuntimeError("sealed test bars reached the analysis")
    score = p.score[e7.ARM]
    ret = (p.col[f"fret_{e7.H}"] - p.col["cost"]).astype(np.float64)
    atr = p.col["daily_atr_pct"].astype(np.float64)
    valid = np.isfinite(score) & np.isfinite(p.col[f"fret_{e7.H}"]) & np.isfinite(atr) & (atr > 0)
    order, pos = E._positions(p.bar, score, valid)
    thin = np.bincount(p.bar[np.flatnonzero(valid)], minlength=p.n_bars) < E.MIN_PAIRS
    books = {}
    for k in ks:
        rows = order[pos < k]
        b = p.bar[rows]
        books[k] = pd.DataFrame({"bar": b, "ret": ret[rows], "inv_atr": 1.0 / atr[rows]})
        books[k] = books[k][~thin[books[k]["bar"].to_numpy()]].reset_index(drop=True)
        if not (np.diff(books[k]["bar"].to_numpy()) >= 0).all():
            raise RuntimeError("book rows must be sorted by bar (the within-bar shuffle relies on it)")
    return p.bar_ts, books, E._blocks(p.bar_ts, e7.H)


def market_vol() -> pd.Series:
    fr, _ = rc.build_frame("ndx")
    return (rc.rv20(fr["ndx"]) * np.sqrt(252)).dropna()


def bar_returns(book: pd.DataFrame, name_w: np.ndarray, n_bars: int) -> np.ndarray:
    """Per-bar book return with within-bar name weights normalised to mean 1."""
    b = book["bar"].to_numpy()
    s = np.bincount(b, weights=name_w, minlength=n_bars)
    c = np.bincount(b, minlength=n_bars)
    norm = name_w * (c[b] / s[b])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(b, weights=norm * book["ret"].to_numpy(), minlength=n_bars) / c


def stats(w: np.ndarray, r: np.ndarray) -> dict:
    ok = np.isfinite(w) & np.isfinite(r)
    w, r = w[ok], r[ok]
    x = w * r
    worst = np.sort(x)[: max(1, len(x) // 10)]
    return {"R": float(x.sum() / w.sum()), "S": float(x.mean() / x.std()), "T": float(worst.mean() / w.mean()),
            "exposure": float(w.mean())}


def analyse(bar_ts, book: pd.DataFrame, blocks, vol: pd.Series, rng) -> dict:
    n_bars = len(bar_ts)
    sess = bar_ts.tz_convert("America/New_York").normalize().tz_localize(None)
    ix = np.searchsorted(vol.index.asi8, sess.asi8, side="left") - 1  # strictly before the session
    vol_at = np.where(ix >= 0, vol.to_numpy()[np.maximum(ix, 0)], np.nan)
    r_eq = bar_returns(book, np.ones(len(book)), n_bars)
    r_ar = bar_returns(book, book["inv_atr"].to_numpy(), n_bars)
    keep = np.isfinite(r_eq) & np.isfinite(vol_at)
    r_eq, r_ar, vol_at, bl = r_eq[keep], r_ar[keep], vol_at[keep], blocks[keep]

    def w_for(rule: str, v: np.ndarray) -> np.ndarray:
        if rule in ("V1", "V4"):
            return np.minimum(1.0, TARGET_VOL / v)
        if rule == "V2":
            return 1.0 / v
        return np.ones(len(v))

    rules = {"V0": (w_for("V0", vol_at), r_eq), "V1": (w_for("V1", vol_at), r_eq), "V2": (w_for("V2", vol_at), r_eq),
             "V3": (w_for("V3", vol_at), r_ar), "V4": (w_for("V4", vol_at), r_ar)}
    out = {"bars": int(keep.sum()), "first": str(bar_ts[keep][0].date()), "last": str(bar_ts[keep][-1].date()),
           "mean_vol": float(vol_at.mean()), "share_v1_below_1": float((w_for("V1", vol_at) < 1).mean())}
    base = stats(*rules["V0"])
    out["V0"] = base
    ub = np.unique(bl, return_inverse=True)[1]
    groups = [np.flatnonzero(ub == g) for g in range(ub.max() + 1)]
    # daily vol series for the shift control
    vol_arr = vol.to_numpy()
    ix_k = ix[keep]
    # within-bar shuffled ATR weights for the V3 control
    b_all = book["bar"].to_numpy()
    inv = book["inv_atr"].to_numpy()
    for rule in ("V1", "V2", "V3", "V4"):
        w, r = rules[rule]
        st = stats(w, r)
        d = st["S"] - base["S"]
        boot = np.empty(DRAWS)
        for k in range(DRAWS):
            m = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            boot[k] = stats(w[m], r[m])["S"] - stats(rules["V0"][0][m], r_eq[m])["S"]
        null = np.empty(DRAWS)
        for k in range(DRAWS):
            ww, rr = w, r
            if rule in ("V1", "V2", "V4"):
                s = int(rng.integers(60, len(vol_arr) - 60))
                ww = w_for(rule, np.roll(vol_arr, s)[ix_k])
            if rule in ("V3", "V4"):
                perm = inv.copy()
                order = np.lexsort((rng.random(len(b_all)), b_all))
                perm[np.sort(order)] = inv[order]  # shuffle weights within each bar
                rr = bar_returns(book.assign(inv_atr=perm), perm, n_bars)[keep]
            null[k] = stats(ww, rr)["S"] - base["S"]
        out[rule] = {**st, "S_minus_V0": d, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "R_minus_V0": st["R"] - base["R"], "T_minus_V0": st["T"] - base["T"],
                     "control_p95": float(np.percentile(null, 95)), "control_pct": float((null < d).mean() * 100)}
        out[rule]["SUPPORTED"] = bool(d > 0 and out[rule]["ci"][0] > 0 and d >= out[rule]["control_p95"])
    # descriptive: book return and risk by market-vol tercile
    terc = pd.qcut(vol_at, 3, labels=["low_vol", "mid_vol", "high_vol"])
    df = pd.DataFrame({"t": terc, "r": r_eq})
    out["by_vol_tercile"] = df.groupby("t", observed=True)["r"].agg(["count", "mean", "std"]).assign(
        mean_over_sd=lambda g: g["mean"] / g["std"]).round(4).to_dict("index")
    return out


def main() -> int:
    rng = np.random.default_rng(SEED)
    bar_ts, books, blocks = load_books()
    vol = market_vol()
    res = {f"top{k}": analyse(bar_ts, b, blocks, vol, rng) for k, b in books.items()}
    (rc.OUT / "e15_vol_sizing_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
