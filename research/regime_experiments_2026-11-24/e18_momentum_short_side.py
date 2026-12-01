"""E18: should momentum SHORT the bottom of its ranking, and only in sell-off states?

Pre-registered 2026-11-29, before any result was computed (checklist 1.1b, user request). E7-M/E15/E17
tested only the long side (top of the ranking). The user's case: the bottom names (e.g. the AI trade
in Oct-Nov 2026) kept falling as bearish momentum built. Oct-Nov 2026 is inside the sealed window, so
this uses validation bars only.

Data: Stage 3 validation (momentum slot L2_20__pit out-of-fold scores, 4H bars 2019-03..2026-04; the
sealed test is never loaded). Each name's 20-session forward return net of the matrix cost.
Books, per bar:
  SHORT10  short the 10 lowest-scored names: return = -(mean fret_20) - cost - borrow.
           Borrow: 3%/yr primary (0.24% per 20 sessions); 0% and 10%/yr as sensitivity.
  LS10     long the top 10, short the bottom 10 (half capital each).
Decomposition of SHORT10: market part = -(mean of all names); stock-picking part (SELECTION) =
  mean of all names - mean of the bottom 10 (positive = the worst-ranked names really did worse).
Tilt control: the same bottom 10 after residualising the score on daily ATR%, 60-day beta, liquidity
  rank and price inside each bar (eval_stage2._residualise). A short book can look good just by
  holding high-beta names in a falling market; the residualised book removes that.
States: the long-history Nasdaq vote state and the Nasdaq-100 20-day vol tercile at the last close
  strictly before the bar's session.
Timing policies: SHORT10 always; only when vote >= 4 (DETERIORATING or worse); only when vote >= 5.
  R = return per unit of exposure. Control: circular shift of the daily vote series (>= 60 sessions,
  1,000 draws). CIs: E7-M's 4-week block bootstrap.
Decision (fixed now): the short side is SUPPORTED in a state only if, in that state, SHORT10 net of 3%
  borrow > 0 with CI above 0 AND SELECTION > 0 with CI above 0 in BOTH the raw and residualised
  books. A timing policy is supported only if its R beats always-short AND the shifted control's
  95th percentile. Anything else is reported with its CI width (minimum detectable effect).

    PYTHONPATH=.:research/regime_experiments_2026-11-24 .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e18_momentum_short_side.py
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

SEED = 20261129
DRAWS = 1000
K = 10
BORROW_20D = {"0pct": 0.0, "3pct": 0.03 * 20 / 252, "10pct": 0.10 * 20 / 252}


def per_bar() -> pd.DataFrame:
    panel = E.load_panel(e7.RESULTS, e7.MATRIX, [e7.ARM])
    test_start = pd.Timestamp(FINAL_TEST_START, tz="UTC")
    p = E.before(panel, test_start - pd.Timedelta(days=E.embargo_days(e7.H)))
    del panel
    if p.bar_ts.max() >= test_start:
        raise RuntimeError("sealed test bars reached the analysis")
    score = p.score[e7.ARM]
    fret, cost = p.col[f"fret_{e7.H}"].astype(np.float64), p.col["cost"].astype(np.float64)
    valid = np.isfinite(score) & np.isfinite(fret) & np.isfinite(p.col[f"L2_{e7.H}"])
    rows = np.flatnonzero(valid)
    ranks = {c: E._group_rank(p.bar, np.where(valid, p.col[c], np.nan), pct=True) for c in E.RESID_CONTROLS}
    resid = E._residualise(p.bar, p.n_bars, score, valid, ranks)
    order, pos = E._positions(p.bar, score, valid)
    neg_order, neg_pos = E._positions(p.bar, -score, valid)
    r_order, r_pos = E._positions(p.bar, -resid, valid & np.isfinite(resid))
    all_mean = E._bar_mean(p.bar, p.n_bars, fret, rows)
    top = order[pos < K]
    bot, bot_r = neg_order[neg_pos < K], r_order[r_pos < K]
    df = pd.DataFrame({
        "all": all_mean,
        "top": E._bar_mean(p.bar, p.n_bars, fret, top), "top_cost": E._bar_mean(p.bar, p.n_bars, cost, top),
        "bot": E._bar_mean(p.bar, p.n_bars, fret, bot), "bot_cost": E._bar_mean(p.bar, p.n_bars, cost, bot),
        "botr": E._bar_mean(p.bar, p.n_bars, fret, bot_r), "botr_cost": E._bar_mean(p.bar, p.n_bars, cost, bot_r),
        "bot_beta": E._bar_mean(p.bar, p.n_bars, ranks["beta_spy_60"], bot),
        "bot_atr": E._bar_mean(p.bar, p.n_bars, ranks["daily_atr_pct"], bot),
        "botr_beta": E._bar_mean(p.bar, p.n_bars, ranks["beta_spy_60"], bot_r),
        "botr_atr": E._bar_mean(p.bar, p.n_bars, ranks["daily_atr_pct"], bot_r),
    }, index=p.bar_ts)
    thin = np.bincount(p.bar[rows], minlength=p.n_bars) < E.MIN_PAIRS
    df = df[~thin].dropna(subset=["all", "top", "bot", "botr"])
    df["short"] = -df["bot"] - df["bot_cost"] - BORROW_20D["3pct"]
    df["short_r"] = -df["botr"] - df["botr_cost"] - BORROW_20D["3pct"]
    df["sel"] = df["all"] - df["bot"]
    df["sel_r"] = df["all"] - df["botr"]
    df["market"] = -df["all"]
    df["ls"] = 0.5 * (df["top"] - df["top_cost"]) + 0.5 * (-df["bot"] - df["bot_cost"] - BORROW_20D["3pct"])
    df["block"] = E._blocks(df.index, e7.H)
    return df


def attach_states(df: pd.DataFrame) -> pd.DataFrame:
    fr, _ = rc.build_frame("ndx")
    fr = fr.loc[:, ~fr.columns.duplicated()]
    vol = (rc.rv20(fr["ndx"]) * np.sqrt(252)).dropna()
    st = fr[["vote7", "state"]].dropna()
    sess = df.index.tz_convert("America/New_York").normalize().tz_localize(None)
    ist = np.searchsorted(st.index.asi8, sess.asi8, side="left") - 1
    iv = np.searchsorted(vol.index.asi8, sess.asi8, side="left") - 1
    df = df.assign(vote=np.where(ist >= 0, st["vote7"].to_numpy()[np.maximum(ist, 0)], np.nan),
                   state=np.where(ist >= 0, st["state"].to_numpy()[np.maximum(ist, 0)], None),
                   vol=np.where(iv >= 0, vol.to_numpy()[np.maximum(iv, 0)], np.nan), st_ix=ist)
    df["vol_t"] = pd.qcut(df["vol"], 3, labels=["low_vol", "mid_vol", "high_vol"])
    return df.dropna(subset=["vote"])


def boot_mean(df: pd.DataFrame, mask: np.ndarray, col: str, rng) -> list[float]:
    blocks = np.unique(df["block"].to_numpy(), return_inverse=True)[1]
    groups = [np.flatnonzero(blocks == g) for g in range(blocks.max() + 1)]
    y = df[col].to_numpy()
    est = float(y[mask].mean())
    out = np.empty(DRAWS)
    for k in range(DRAWS):
        m = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        mm = mask[m]
        out[k] = y[m][mm].mean() if mm.any() else np.nan
    return [est, float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def main() -> int:
    rng = np.random.default_rng(SEED)
    df = attach_states(per_bar())
    res = {"bars": int(len(df)), "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
           "borrow_assumption_20d": BORROW_20D}
    cols = ["short", "short_r", "sel", "sel_r", "market", "ls"]
    cells = {"ALL": np.ones(len(df), bool)}
    for s in ("RISK_ON", "NEUTRAL", "DETERIORATING", "RISK_OFF", "CRISIS"):
        cells[s] = (df["state"] == s).to_numpy()
    cells["vote>=4"] = (df["vote"] >= 4).to_numpy()
    cells["vote>=5"] = (df["vote"] >= 5).to_numpy()
    for t in ("low_vol", "mid_vol", "high_vol"):
        cells[t] = (df["vol_t"] == t).to_numpy()
    table = {}
    for name, m in cells.items():
        if m.sum() < 30:
            table[name] = {"bars": int(m.sum()), "note": "fewer than 30 bars"}
            continue
        row = {"bars": int(m.sum())}
        for c in cols:
            row[c] = boot_mean(df, m, c, rng)
        row["short_by_borrow"] = {k: float((-df["bot"] - df["bot_cost"] - v)[m].mean()) for k, v in BORROW_20D.items()}
        row["tilt_raw_vs_resid"] = {"beta_rank": [float(df["bot_beta"][m].mean()), float(df["botr_beta"][m].mean())],
                                    "atr_rank": [float(df["bot_atr"][m].mean()), float(df["botr_atr"][m].mean())]}
        row["SUPPORTED"] = bool(row["short"][1] > 0 and row["sel"][1] > 0 and row["sel_r"][1] > 0)
        table[name] = row
    res["cells"] = table
    # timing policies: return per unit exposure vs always-short, shifted-state control
    st_vote = rc.build_frame("ndx")[0]
    st_vote = st_vote.loc[:, ~st_vote.columns.duplicated()]["vote7"].dropna().to_numpy()
    ix = df["st_ix"].to_numpy()
    y = df["short"].to_numpy()
    base = float(y.mean())
    pol = {}
    for name, thr in (("short_when_vote>=4", 4), ("short_when_vote>=5", 5)):
        w = (df["vote"].to_numpy() >= thr).astype(float)
        R = float((w * y).sum() / w.sum())
        null = []
        for s in rng.integers(60, len(st_vote) - 60, DRAWS):
            ws = (np.roll(st_vote, s)[ix] >= thr).astype(float)
            null.append((ws * y).sum() / ws.sum() if ws.sum() else np.nan)
        null = np.array(null)
        pol[name] = {"R": R, "R_always": base, "exposure": float(w.mean()), "control_p95": float(np.nanpercentile(null, 95)),
                     "control_pct": float((null < R).mean() * 100), "SUPPORTED": bool(R > base and R >= np.nanpercentile(null, 95))}
    res["timing"] = pol
    (rc.OUT / "e18_momentum_short_side_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
