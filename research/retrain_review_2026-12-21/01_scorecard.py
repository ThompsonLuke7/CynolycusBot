"""Scorecard: every multi-ticker variant of the 2026-12-21 Colab run against the proposed ship rule.

Proposed ship rule (research/retrain_audit_2026-12-14/ADVICE.md section 5, written before the run; never
formally adopted, applied here as written). A variant may replace a live model only if, on its HOLDOUT:
  1. IC >= 2 x its cost hurdle (ADVICE section 1) and above its shuffled-label twin's;
  2. replay net daily Sharpe beats the twin's AND a named baseline (momentum/HTF/Meta: plain 12-1 momentum,
     same universe, slots, hold, costs);
  3. it gains (IC > 0) in at least 2/3 of the selection folds.
Rule 4 (deflated Sharpe for the variants tried) only matters for a variant that passes 1-3.

IC = Spearman rank correlation of score vs the unit's report label within each decision time, all rows.
Replay = the unit's own top-k slot policy (strategies/model_training/retrain/xsec.py, reused unchanged),
at the 16:00 decision clock (daily_close) for momentum/HTF/Meta, where 12-1 momentum is defined.
The 30m unit's replay numbers are the run's own (policy_replay.json, every_bar and hourly).

12-1 momentum baseline: close 21 sessions before the decision session / close 252 sessions before - 1,
from the bundle's own closes (same price basis as the replay). Known at every decision (no look-ahead).

    .venv/bin/python -I research/retrain_review_2026-12-21/01_scorecard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import IC_HURDLE, OUT, REPO, RUNS, et_clock, load_oof, per_time_ic, unit_config, week_block_ci
from strategies.model_training.retrain import xsec

XSEC = {
    "momentum_htf_1h": ["momentum_L2_20", "momentum_L2_20__X", "htf_PIV", "htf_PIV__X"],
    "meta_ranker": ["meta_L2_20", "meta_L2_20__X", "meta_L1_20", "meta_L1_20__X"],
    "swing_30m": ["long", "long__X", "short", "short__X"],
}
BASELINE_UNITS = {"momentum_htf_1h", "meta_ranker"}


def fold_windows(cfg: dict) -> list[tuple[int, str, str]]:
    s = cfg["folds"]["starts"] + [cfg["folds"]["end"]]
    return [(i, s[i], s[i + 1]) for i in range(len(s) - 1)]


def momentum_12_1(closes: pd.DataFrame) -> pd.DataFrame:
    """entity, session -> 12-1 return known before that session's open (closes up to the prior session)."""
    c = closes.sort_values(["entity", "session"]).copy()
    g = c.groupby("entity", sort=False)["close"]
    c["mom_12_1"] = g.shift(22) / g.shift(253) - 1        # shift 1 = previous session, then 21 / 252 more
    return c[["entity", "session", "mom_12_1"]]


def replay_daily(frame: pd.DataFrame, col: str, outcome: str, closes: pd.DataFrame, cfg: dict,
                 exit_col: str, side: int) -> pd.Series:
    pol = cfg["policy"]
    tr = xsec.replay_slots(frame, col, outcome, k=pol["k"], cost_bp=pol["cost_bp"], exit_col=exit_col, side=side)
    first, last = frame["session"].min(), max([frame["session"].max()] + tr["exit_session"].tolist())
    sessions = [d for d in sorted(closes["session"].unique()) if first <= d <= last]
    daily = xsec.mark_daily(tr, closes, sessions, pol["k"], pol["cost_bp"])
    daily.attrs["trades"] = tr
    return daily


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else float("nan")


def score_variant(unit: str, variant: str, cfg: dict, closes: pd.DataFrame | None,
                  mom: pd.DataFrame | None) -> dict:
    lab = cfg["labels"][variant.split("__")[0]]
    label, outcome, exit_col = lab["report_label"], lab["outcome"], lab["exit_col"]
    side = -1 if lab.get("side") == "short" else 1
    sel_end = cfg["selection_end"]
    folds = fold_windows(cfg)
    ic_fold, tw_fold, ic_all, tw_all, rows16 = {}, {}, [], [], []
    need = ["timestamp", "entity", "session", "can_enter", "entry_px", "entry_session", exit_col, outcome,
            label, "score", "control"]
    need = list(dict.fromkeys(need))
    for i, a, b in folds:
        d = load_oof(unit, variant, need, start=a, end=b)
        ic, tw = per_time_ic(d, "score", label), per_time_ic(d, "control", label)
        ic_fold[i], tw_fold[i] = ic.mean(), tw.mean()
        if a >= sel_end:
            ic_all.append(ic)
            tw_all.append(tw)
        if unit in BASELINE_UNITS:
            rows16.append(d[et_clock(d["timestamp"]) == "16:00"])
        del d
    ic_h, tw_h = pd.concat(ic_all), pd.concat(tw_all)
    lo, hi = week_block_ci(ic_h)
    sel_folds = [i for i, a, _ in folds if a < sel_end]
    share_pos = float(np.mean([ic_fold[i] > 0 for i in sel_folds]))
    hurdle = IC_HURDLE[variant.split("__")[0]] if variant.split("__")[0] in IC_HURDLE else IC_HURDLE[unit]
    out = {"unit": unit, "variant": variant, "label": label, "holdout_ic": ic_h.mean(), "holdout_ic_lo": lo,
           "holdout_ic_hi": hi, "holdout_twin_ic": tw_h.mean(), "ic_hurdle_x2": 2 * hurdle,
           "selection_folds_ic_positive": share_pos,
           "ic_by_fold": json.dumps({str(i): round(float(v), 4) for i, v in ic_fold.items()}),
           "rule1_ic": bool(ic_h.mean() >= 2 * hurdle and ic_h.mean() > tw_h.mean()),
           "rule3_years": bool(share_pos >= 2 / 3)}
    if unit in BASELINE_UNITS:
        f = pd.concat(rows16, ignore_index=True)
        f = f.merge(mom, on=["entity", "session"], how="left")
        res = {}
        for name, col in (("model", "score"), ("twin", "control"), ("mom12_1", "mom_12_1")):
            daily = replay_daily(f, col, outcome, closes, cfg, exit_col, side)
            res[name] = daily
            tr = daily.attrs["trades"]
            for period, dm, tm in (("selection", daily.index < sel_end, tr["entry_session"] < sel_end),
                                   ("holdout", daily.index >= sel_end, tr["entry_session"] >= sel_end)):
                out[f"{period}_{name}_sharpe"] = sharpe(daily[dm])
                out[f"{period}_{name}_total_pct"] = float(((1 + daily[dm]).prod() - 1) * 100)
                out[f"{period}_{name}_mean_net_pct"] = float(tr.loc[tm.to_numpy(), "net"].mean() * 100)
                out[f"{period}_{name}_trades"] = int(tm.sum())
        for ref in ("twin", "mom12_1"):
            d = (res["model"] - res[ref])
            d = d[d.index >= sel_end]
            d.index = pd.to_datetime(d.index).tz_localize("America/New_York")
            lo2, hi2 = week_block_ci(d)
            out[f"holdout_model_minus_{ref}_daily_bp"] = float(d.mean() * 1e4)
            out[f"holdout_model_minus_{ref}_lo_bp"], out[f"holdout_model_minus_{ref}_hi_bp"] = lo2 * 1e4, hi2 * 1e4
        out["rule2_replay"] = bool(out["holdout_model_sharpe"] > out["holdout_twin_sharpe"]
                                   and out["holdout_model_sharpe"] > out["holdout_mom12_1_sharpe"])
        out["replay_clock"] = "daily_close (16:00)"
        # save the daily series for the equity-curve chart
        pd.DataFrame(res).to_parquet(OUT / f"daily_{unit}_{variant}.parquet")
    else:
        pol = json.loads((RUNS[unit] / variant / "policy_replay.json").read_text())
        cad = "every_bar"
        for period in ("selection", "holdout"):
            for who in ("model", "twin"):
                r = pol[cad][who][period]
                out[f"{period}_{who}_sharpe"] = r["daily_sharpe"]
                out[f"{period}_{who}_total_pct"] = r["total_return_pct"]
                out[f"{period}_{who}_mean_net_pct"] = r["mean_net_pct"]
                out[f"{period}_{who}_trades"] = r["trades"]
        out["rule2_replay"] = bool(out["holdout_model_sharpe"] > out["holdout_twin_sharpe"])
        out["replay_clock"] = "every_bar (run's own replay; no 12-1 baseline for a 2-session hold)"
    out["passes_rules_1_3"] = bool(out["rule1_ic"] and out["rule2_replay"] and out["rule3_years"])
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []
    for unit, variants in XSEC.items():
        cfg = unit_config(unit)
        closes = mom = None
        if unit in BASELINE_UNITS:
            closes = pd.read_parquet(REPO / cfg["source"] / cfg["closes_file"])
            mom = momentum_12_1(closes)
        for v in variants:
            r = score_variant(unit, v, cfg, closes, mom)
            rows.append(r)
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if k != "ic_by_fold"}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scorecard.csv", index=False)
    print("wrote", OUT / "scorecard.csv")


if __name__ == "__main__":
    main()
