"""SPY day trader unit of the unified retrain, on the 1-minute decision grid.

User decisions:
  * 2026-12-01 "make the spy label b and keep a too": both labels, same features, recipe, folds and
    controls, judged the same way, so the comparison is about the label only.
  * 2026-12-01 "move the spy data to 1min execution ... if we find a good entry but its only been 5 out of
    the 10 minutes currently it cant enter": the model scores a complete 10-minute bar ending at EVERY
    minute (`strategies/spy_intraday/Features/minute_grid.py`, 10 phases), and the policy can enter at any
    minute. One model trains on all phases.

  (a) pivot      long_swing_label / short_swing_label (the live label) on each phase's own bar series:
                 "this bar is a swing low/high", confirmed by later bars. Ranker relevance: positives
                 graded 1-4 by mfe_up/down_atr, as live. AUC on this label is partly mechanical (a random
                 walk scores 0.91 vs SPY's 0.78, `research/spy_regime_replay_2026-11-29/05_...`), so (a) is
                 judged on its trading replay.
  (b) post_entry the net move of the trade itself: fill at the open of the decision minute, exit at the
                 open `horizon_min` minutes later (40 = the live median hold) or the session's last close
                 if that comes first, minus the round-trip cost; SIP prices. Trained POOLED as "is this
                 trade profitable after costs" (binary:logistic): within-day ranking compares a bar with
                 that day's whole path, which includes the future (checked 2026-12-01).

Features: the minute grid's fixed list (the 10-minute matrix's 1,541 + liquidity zones), minus anything
all-empty, from SIP 1-minute bars since @7 (spy-minute-grid@2; the old live models and @1-@6 used IEX, 1-6%
of the volume). Live must feed the SIP-trained model SIP-equivalent bars (the Schwab-stream minute bars,
research/live_feed_sip_vs_schwab_2026-12-14), switched in the same release, never before (checklist #50).
Options are dropped (our own chain snapshots cover 84 sessions). The market context block is arm X.

Judging (fixed in CONFIG before any run):
  * walk-forward out-of-fold scores, half-year folds 2022H1..2026H2(Q3), 2-session embargo; a twin trained
    on labels shuffled within each session. The twin keeps each day's label mix, so it can still learn
    the day's overall direction; the model's lead over the twin is its timing WITHIN the day;
  * the standard training report with example charts (one session of 1-minute candles each);
  * a replay of the live policy at two cadences with the SAME model: every minute (the new grid) and
    every 10 minutes (phase 0 only, today's cadence). Independent long/short; enter when the score's
    trailing 60-session percentile clears the threshold; a trade is then managed every 10 minutes from
    its entry (soft exit after >= 2 bars once below for 2 bars, as live); fills at the decision minute's
    open; 2 bp round trip; positions closed at each fold's end;
  * thresholds: the live one, and a walk-forward PROFIT choice from a grid (best daily Sharpe over earlier
    folds; the first two folds use the live one);
  * folds before `selection_end` are the selection window; 2026-01..09 is the holdout. Rows from
    `data_end` (2026-10-01, the sealed Oct-Nov window) are never exported, nor rows before `data_start`
    (2017-01-03: every grid feature is warm from 2016-05-27 on SIP, and the arm-X context block starts here).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategies.model_training.retrain.common import (EARLY_STOPPING, HYGIENE_RULE, FoldStore, config_hash,
                                                       feature_hygiene, hygiene_rows, inner_split, leak_screen,
                                                       nested_hp_search, shuffle_within, walk_forward_folds,
                                                       write_json)

UNIT = "spy_daytrader"
CONFIG: dict[str, Any] = {
    "unit": UNIT,
    # @6 (retrain audit 2026-12-14, research/retrain_audit_2026-12-14): feature hygiene at export (constant,
    # near-constant and rank-duplicate columns dropped, label-free, measured before selection_end) and
    # per-fold early stopping in place of the inherited tree counts (181/272 came from the old live models,
    # which had another label and other inputs).
    # @7 (user 2026-12-14 "update spy day trader ... to the full sip feed", research/live_feed_sip_vs_schwab_2026-12-14):
    # features from SIP 1-minute bars (grid @2, 2016-01..2026-11) instead of IEX; same recipe, labels, folds,
    # hygiene and early stopping. SIP vs IEX on the same rows: feature correlation median 0.993, raw volume
    # (PVOL) 54x, pivot labels agree on 98.7%.
    # @8 (user 2026-12-15, checklist #51): arm X from context-block@3 (identity sectors). Under @2 the two
    # sector-count columns were blank on 136 sessions (108 in one 2020 run, an era marker for arm X); @3: 35,
    # no long run. Same grid, rows and base features as @7.
    "version": "spy-daytrader-retrain@8",
    "grid": {"version": "spy-minute-grid@2", "source": "Data/processed/spy/minute_grid_sip", "bar_minutes": 10},
    "bundle_glob": "spy_grid_phase*.parquet",
    "minutes_file": "spy_minutes.parquet",
    # @5 (user 2026-12-14, research/history_backfill_2026-12-14): rows start when every kept feature is
    # warm. The IEX minute history starts 2020-07-27 and cannot be backfilled, so the slow daily
    # indicators are blank in the first months (CRSI_3_2_100__1d is the last, from 2020-12-17); left in,
    # a tree can read "blank" as "this is 2020". The first test fold (2022-01) is unchanged.
    # @7: the SIP grid starts 2016-01-04; every normally filled grid feature is warm from 2016-05-27 (the same
    # last one, CRSI_3_2_100__1d; 04_spy_sip_grid_check.py). The arm-X context block (context-block@2/@3) starts
    # 2017-01-03, and a 2016 left blank there would mark the era for arm X only, so rows start with it: 4 more
    # years than @6.
    "data_start": "2017-01-03",
    "data_end": "2026-10-01",
    # spyopt/dealer/bid-ask: options dropped and the one-off source files are gone. tos_stdevall: pandas-ta
    # fits its regression line over the WHOLE series (its docstring: "Possible Data Leak"). Cumulative
    # levels (any timeframe): their value depends on where the history starts, so live (a rolling buffer)
    # and training (from 2020-07) would disagree; their oscillators (ADOSC etc.) stay. VIXY price level and
    # its products: VIXY decays steadily, so its level is a clock (the leak screen flagged vix_close as a
    # counter on 2026-12-01); the normalized VIX features (z-score, returns, range, ATR %) stay.
    # @4 (feature audit 2026-12-08, research/spy_feature_audit_2026-12-08): ics_ is Ichimoku's lagging
    # line, pandas-ta's close.shift(-25) by default (a close 25 bars AHEAD; the leak screen missed it);
    # vhm_ divides by statistics.pstdev(volume, 610), one number for the whole series (610 lands in
    # the mean argument), so live scales it by its buffer and training by 2020-2026. "names": the
    # features that still differ by >= 0.01 sd when built from the live buffer's ~128 sessions instead
    # of 2020 (slow recursions on daily bars; the VMD block needs more daily bars than 128). Every
    # other grid feature differs by <= 0.0055 sd there.
    "feature_exclude": {"prefixes": ["spyopt", "tos_stdevall", "ics_", "vhm_"],
                        "contains": ["dealer", "bid_ask", "bidask"],
                        "names": ["HWW_1__1d", "HWPCT_1__1d", "KVO_34_55_13__1d", "KVOs_34_55_13__1d",
                                  "REFLEX_20_20_0.04__1d", "TRENDFLEX_20_20_0.04__1d", "TRIX_30_9__1d",
                                  "TRIXs_30_9__1d", "VIDYA_14__1d", "VIDYA_14__4h", "ema_20_50_ratio__1d"]
                                 + [f"vmd_r_mode{m}_{k}__1d" for m in (1, 2, 3, 4) for k in ("last", "energy_20")],
                        "cumulative": ["AD", "OBV", "OBVe_12", "PVT", "NVI_1", "PVI", "PVIe_255",
                                       "swing_leg_count", "vix_close", "ret_1_x_vix", "atr_pct_x_vix"]},
    "labels": {
        "a_long": {"kind": "pivot", "side": "long", "column": "long_swing_label", "grade_by": "mfe_up_atr"},
        "a_short": {"kind": "pivot", "side": "short", "column": "short_swing_label", "grade_by": "mfe_down_atr"},
        "b_long": {"kind": "post_entry", "side": "long", "horizon_min": 40, "objective": "binary:logistic"},
        "b_short": {"kind": "post_entry", "side": "short", "horizon_min": 40, "objective": "binary:logistic"},
    },
    "model": {"objective": "rank:ndcg", "tree_method": "hist", "learning_rate": 0.035, "max_depth": 5,
              "subsample": 0.85, "colsample_bytree": 0.85, "relevance_grades": 4, "group": "session"},
    "early_stopping": dict(EARLY_STOPPING),     # inner split embargo = folds.embargo_sessions
    "hygiene": {**HYGIENE_RULE, "always_drop": []},
    "seeds": {"long": 43, "short": 45},
    "folds": {"starts": ["2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01",
                         "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01"], "end": "2026-10-01",
              "embargo_sessions": 2},
    "selection_end": "2026-01-01",
    "cost_bp": 2.0,
    "policy": {"percentile_window_sessions": 60, "min_hold_bars": 2, "soft_confirm_bars": 2,
               "live_threshold": {"long": 0.85, "short": 0.906},
               "threshold_grid": [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], "select_by": "daily_sharpe",
               "min_prior_folds": 2,
               "cadences": {"every_minute": None, "every_10_min": [0]}},   # phases scored; None = all
    "leak_screen": {"clocks": ["10:00", "12:00"], "threshold": 0.25},
    "report": {"top_frac": {"long": 0.149, "short": 0.094}, "n_examples": 2, "example_bars": 390},
    "hp_search": {"trials": 20, "inner_metric": "auc_of_binary_target", "trial_trees": 300},
    # Context block arm X (retraining plan, "Context block arm X"): SPY gets the market scale only,
    # joined as of the previous session's 20:00 ET row. Kept only if the fixed rule below passes.
    "arms": {"base": [], "X": ["ctx_mkt_breadth20", "ctx_mkt_sectors_weak", "ctx_mkt_sectors_breakdown",
                               "ctx_mkt_regime_votes"]},
    "context_block": {"version": "context-block@3",           # @2: votes complete from 2020-07; @3 identity sectors
                      "file": "Data/research/context_block/context_block_v3_market.parquet"},
    "arm_rule": {"block": "week", "draws": 500, "min_year_share": 2 / 3,
                 "keep_if": "skill(X) - skill(base) week-block bootstrap 95% CI > 0, X beats its twin, "
                            "and X > base in >= 2/3 of validation years"},
}
FINAL_TEST_NOTE = "Rows from 2026-10-01 (the sealed Oct-Nov 2026 window) are not exported."


def in_window(ts: pd.Series | pd.DatetimeIndex, cfg: dict = CONFIG) -> np.ndarray:
    """Rows the bundle keeps: from `data_start` (ET session date) up to, not including, `data_end`."""
    ts = pd.to_datetime(ts, utc=True)
    start = pd.Timestamp(cfg["data_start"], tz="America/New_York")
    end = pd.Timestamp(cfg["data_end"], tz="UTC")
    return np.asarray((ts >= start) & (ts < end))
META_COLS = ["timestamp", "session", "decision_time", "phase", "can_enter", "px_fill", "px_session_close",
             "raw_open", "raw_high", "raw_low", "raw_close"]


# ---------------------------------------------------------------------------
# Bundle (local): the grid's columns the unit needs, one file per phase, sealed rows removed
# ---------------------------------------------------------------------------

def excluded(feature: str, cfg: dict = CONFIG) -> bool:
    f = feature.lower()
    rules = cfg["feature_exclude"]
    return (any(f.startswith(p) for p in rules["prefixes"]) or any(s in f for s in rules["contains"])
            or feature.split("__")[0] in rules.get("cumulative", ()) or feature in rules.get("names", ()))


def _horizon_cols(cfg: dict) -> list[str]:
    return sorted({f"px_exit_h{v['horizon_min']}" for v in cfg["labels"].values() if v["kind"] == "post_entry"})


def _label_cols(cfg: dict) -> list[str]:
    return sorted({v["column"] for v in cfg["labels"].values() if "column" in v}
                  | {v["grade_by"] for v in cfg["labels"].values() if "grade_by" in v})


def export_bundle(repo: Path, out_dir: Path, cfg: dict = CONFIG) -> dict:
    from strategies.spy_intraday.Features.minute_grid import load_minutes, regular_session

    src = repo / cfg["grid"]["source"]
    gm = json.loads((src / "grid_manifest.json").read_text())
    if gm["version"] != cfg["grid"]["version"]:
        raise RuntimeError(f"grid is {gm['version']}, the unit expects {cfg['grid']['version']}: rebuild the grid")
    empty = set(gm["coverage"]["all_nan_features"])
    feats = [f for f in gm["features"] if not excluded(f, cfg) and f not in empty]
    labels = _label_cols(cfg)
    missing = [c for c in labels if c not in gm["label_columns"]]
    if missing:
        raise RuntimeError(f"grid has no label columns {missing}")
    cols = META_COLS + _horizon_cols(cfg) + labels + feats
    arm_cols = sorted({c for v in cfg["arms"].values() for c in v})
    block = pd.read_parquet(repo / cfg["context_block"]["file"]) if arm_cols else None
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(cfg["bundle_glob"]):
        old.unlink()
    rows, coverage, lo, hi, samples = 0, {c: [] for c in arm_cols}, [], [], []
    per_phase = cfg["hygiene"]["sample_rows"] // max(len(gm["phases"]), 1)
    for k in gm["phases"]:
        df = pd.read_parquet(src / f"phase_{k}.parquet", columns=cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df[in_window(df["timestamp"], cfg)].reset_index(drop=True)
        samples.append(hygiene_rows(df[["timestamp", *feats]], before=cfg["selection_end"], n=per_phase, seed=int(k)))
        if block is not None:
            from signals.group_state.feature_block import join_market_block

            joined = join_market_block(df[["timestamp"]], block)
            for c in arm_cols:
                df[c] = joined[c].to_numpy(np.float32)
                coverage[c].append(float(df[c].notna().mean()))
        df.to_parquet(out_dir / f"spy_grid_phase{k}.parquet", index=False, row_group_size=20_000)
        rows += len(df)
        lo.append(df["timestamp"].min())
        hi.append(df["timestamp"].max())
    hygiene = feature_hygiene(pd.concat(samples, ignore_index=True), feats, cfg["hygiene"])
    del samples
    sip = regular_session(load_minutes(repo / "Data/research/minute_bars_sip_split", "SPY"))
    sip = sip[in_window(sip.index, cfg)][["open", "high", "low", "close"]].reset_index()
    sip.to_parquet(out_dir / cfg["minutes_file"], index=False)
    meta = {"unit": UNIT, "rows": rows, "features": hygiene["kept"], "hygiene": hygiene, "label_columns": labels,
            "arm_features": {k: v for k, v in cfg["arms"].items()},
            "arm_coverage": {c: float(np.mean(v)) for c, v in coverage.items()},
            "data_start": cfg["data_start"], "span": [str(min(lo)), str(max(hi))], "grid_manifest_created": gm["created_at_utc"],
            "grid_version": gm["version"], "config_hash": config_hash(cfg),
            "excluded_features": sorted(set(gm["features"]) - set(feats))}
    write_json(out_dir / "bundle_manifest.json", meta)
    return meta


def load_bundle(bundle_dir: Path, feats: list[str], arm_cols: list[str], cfg: dict = CONFIG,
                batch_rows: int = 20_000) -> tuple[pd.DataFrame, np.ndarray]:
    """Meta/label columns as a DataFrame and features (+ arm columns last) as one float32 array, both in
    time order. Features are read in row batches straight into the array: no second full copy."""
    import pyarrow.parquet as pq

    files = sorted(Path(bundle_dir).glob(cfg["bundle_glob"]))
    if not files:
        raise FileNotFoundError(f"no {cfg['bundle_glob']} in {bundle_dir}")
    small = META_COLS + _horizon_cols(cfg) + _label_cols(cfg)
    df = pd.concat([pd.read_parquet(f, columns=small) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    order = np.argsort(df["timestamp"].to_numpy(), kind="stable")
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))
    df = df.iloc[order].reset_index(drop=True)
    if df["timestamp"].duplicated().any():
        raise RuntimeError("duplicate bar timestamps across phases")
    cols = feats + arm_cols
    X = np.empty((len(df), len(cols)), np.float32)
    offset = 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_rows, columns=cols):
            arr = np.column_stack([batch.column(i).to_numpy(zero_copy_only=False) for i in range(len(cols))])
            arr = arr.astype(np.float32, copy=False)
            arr[~np.isfinite(arr)] = np.nan
            X[pos[offset:offset + len(arr)]] = arr
            offset += len(arr)
    if offset != len(df):
        raise RuntimeError(f"feature rows {offset} != meta rows {len(df)}")
    return df, X


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def post_entry_net_bp(px_fill: np.ndarray, px_exit: np.ndarray, can_enter: np.ndarray, *, sign: int,
                      cost_bp: float) -> np.ndarray:
    """Net bp of a trade filled at the decision minute's open and closed at `px_exit`; NaN when no
    same-session entry is possible (the bar ends at the close)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = sign * (px_exit / px_fill - 1) * 1e4 - cost_bp
    return np.where(can_enter.astype(bool) & np.isfinite(out), out, np.nan)


def graded(positive: np.ndarray, magnitude: np.ndarray, grades: int) -> np.ndarray:
    """0 for negatives; positives split into 1..grades by the percentile of `magnitude` among positives."""
    g = np.zeros(len(positive), np.float32)
    pos = positive.astype(bool)
    if pos.any():
        pct = pd.Series(magnitude[pos]).rank(pct=True).to_numpy()
        g[pos] = np.clip(np.ceil(np.nan_to_num(pct, nan=1.0 / grades) * grades), 1, grades)
    return g


# ---------------------------------------------------------------------------
# Live policy replay on the minute grid
# ---------------------------------------------------------------------------

def trailing_percentile(scores: np.ndarray, sessions: np.ndarray, window: int) -> np.ndarray:
    """Percentile of each row's score among all scores of the previous `window` sessions (causal)."""
    out = np.full(len(scores), np.nan)
    uniq = pd.unique(sessions)
    idx = pd.Series(np.arange(len(scores))).groupby(sessions, sort=False).indices
    for k in range(window, len(uniq)):
        hist = np.concatenate([idx[uniq[j]] for j in range(k - window, k)])
        ref = np.sort(scores[hist][np.isfinite(scores[hist])])
        if not len(ref):
            continue
        cur = idx[uniq[k]]
        out[cur] = np.searchsorted(ref, scores[cur], side="right") / len(ref)
    return out


def replay_side_grid(phase: np.ndarray, px_fill: np.ndarray, can_enter: np.ndarray, pct: np.ndarray,
                     sessions: np.ndarray, *, side: str, threshold: float, min_hold: int, soft_confirm: int,
                     cost_bp: float) -> pd.DataFrame:
    """The live state machine at a 1-minute cadence, on one contiguous block of rows in time order.

    Flat: the first row of ANY phase whose percentile clears the threshold enters, filled at that row's
    decision-minute open. In a trade: the position is managed on its own phase's later rows (every 10
    minutes from the entry) with the live rule (the first of those rows is the entry bar; once >=
    `min_hold` bars are held, `soft_confirm` bars in a row below the threshold exit, filled at that row's
    decision-minute open). After an exit, the next entry can come from any later row. The block's last
    row closes an open trade. With a single phase this is exactly the 10-minute live replay."""
    sign = 1 if side == "long" else -1
    n = len(pct)
    fin = np.isfinite(pct)
    sig = np.flatnonzero(fin & (pct >= threshold) & can_enter.astype(bool) & np.isfinite(px_fill))
    sig = sig[sig < n - 1]          # the block's last row only closes trades
    rank = np.empty(n, np.int64)
    by_phase = {}
    for p in np.unique(phase):
        rows = np.flatnonzero(phase == p)
        by_phase[p] = rows
        rank[rows] = np.arange(len(rows))
    trades, t = [], 0
    while n:
        k = np.searchsorted(sig, t)
        if k >= len(sig):
            break
        i = sig[k]
        rows, q = by_phase[phase[i]], rank[i]
        held = soft = 0
        exit_row = None
        for r in range(q + 1, len(rows)):
            j = rows[r]
            if not fin[j]:
                continue
            if r > q + 1:
                held += 1
            soft = soft + 1 if (held >= min_hold and pct[j] < threshold) else 0
            if soft >= soft_confirm:
                exit_row = j
                break
        if exit_row is None:
            exit_row = n - 1
        trades.append((i, exit_row, px_fill[i], px_fill[exit_row]))
        t = exit_row + 1
    tr = pd.DataFrame(trades, columns=["i_in", "i_out", "px_in", "px_out"])
    if tr.empty:
        return tr.assign(bp=[], exit_session=[])
    tr["bp"] = sign * (tr["px_out"] / tr["px_in"] - 1) * 1e4 - cost_bp
    tr["exit_session"] = sessions[tr["i_out"].to_numpy()]
    return tr


def daily_pnl(trades: pd.DataFrame, sessions: np.ndarray) -> pd.Series:
    days = pd.unique(sessions)
    if trades.empty:
        return pd.Series(0.0, index=days)
    return trades.groupby("exit_session")["bp"].sum().reindex(days, fill_value=0.0)


def summarize(trades: pd.DataFrame, daily: pd.Series) -> dict[str, float]:
    sd = daily.std()
    cum = daily.cumsum()
    return {"trades": int(len(trades)), "trades_per_day": float(len(trades) / max(len(daily), 1)),
            "mean_bp": float(trades["bp"].mean()) if len(trades) else float("nan"),
            "win_rate": float((trades["bp"] > 0).mean()) if len(trades) else float("nan"),
            "total_bp": float(daily.sum()),
            "daily_sharpe": float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
            "max_dd_bp": float((cum - cum.cummax()).min()) if len(cum) else float("nan")}


def policy_results(frame: pd.DataFrame, score_col: str, side: str, cfg: dict = CONFIG) -> dict[str, Any]:
    """Replay at the live threshold and at the walk-forward profit threshold; selection vs holdout.
    `frame`: rows of the cadence being replayed (timestamp, session, phase, px_fill, can_enter, fold, score)."""
    pol = cfg["policy"]
    f = frame.sort_values("timestamp").reset_index(drop=True)
    sessions = f["session"].to_numpy()
    pct = trailing_percentile(f[score_col].to_numpy(float), sessions, pol["percentile_window_sessions"])
    ph, px, ce = f["phase"].to_numpy(), f["px_fill"].to_numpy(float), f["can_enter"].to_numpy(bool)
    kw = dict(side=side, min_hold=pol["min_hold_bars"], soft_confirm=pol["soft_confirm_bars"], cost_bp=cfg["cost_bp"])
    folds = sorted(f["fold"].unique())
    per = {}   # (fold, threshold) -> (trades, daily)
    for k in folds:
        m = (f["fold"] == k).to_numpy()
        for thr in sorted(set(pol["threshold_grid"]) | {pol["live_threshold"][side]}):
            tr = replay_side_grid(ph[m], px[m], ce[m], pct[m], sessions[m], threshold=thr, **kw)
            per[(k, thr)] = (tr, daily_pnl(tr, sessions[m]))
    sel_end = pd.Timestamp(cfg["selection_end"], tz="UTC")
    fold_start = f.groupby("fold")["timestamp"].min()
    sel_folds = [k for k in folds if fold_start[k] < sel_end]
    hold_folds = [k for k in folds if fold_start[k] >= sel_end]

    def combine(keys):
        trs = [per[x][0] for x in keys if not per[x][0].empty]
        tr = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame(columns=["bp"])
        daily = pd.concat([per[x][1] for x in keys]) if keys else pd.Series(dtype=float)
        return summarize(tr, daily)

    def sharpe_of(keys):
        d = pd.concat([per[x][1] for x in keys])
        return d.mean() / d.std() if d.std() > 0 else -np.inf

    live = pol["live_threshold"][side]
    chosen = {}
    for k in folds:
        prior = [x for x in sel_folds if x < k]
        if len(prior) < pol["min_prior_folds"]:
            chosen[k] = live
        else:
            chosen[k] = max(pol["threshold_grid"], key=lambda g: sharpe_of([(x, g) for x in prior]))
    out = {"live_threshold": live, "chosen_threshold_by_fold": {int(k): float(v) for k, v in chosen.items()}}
    for name, ks in (("selection", sel_folds), ("holdout", hold_folds)):
        out[name] = {"live": combine([(k, live) for k in ks]),
                     "profit_chosen": combine([(k, chosen[k]) for k in ks]),
                     "by_threshold": {str(g): combine([(k, g) for k in ks]) for g in pol["threshold_grid"]}}
    return out


def cadence_rows(frame: pd.DataFrame, phases: list[int] | None) -> pd.DataFrame:
    return frame if phases is None else frame[frame["phase"].isin(phases)]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _xgb_params(cfg: dict, overrides: dict | None, device: str, objective: str | None = None) -> dict:
    m = cfg["model"]
    p = {"objective": objective or m["objective"], "tree_method": m["tree_method"], "learning_rate": m["learning_rate"],
         "max_depth": m["max_depth"], "subsample": m["subsample"], "colsample_bytree": m["colsample_bytree"],
         "verbosity": 0, "device": device}
    p.update(overrides or {})
    return p


class _Pooled:
    """A binary classifier with the ranker's predict() signature (probability of the positive class)."""

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]

    def get_booster(self):
        return self.model.get_booster()


def fit_ranker(X: np.ndarray, rel: np.ndarray, groups: np.ndarray, *, params: dict, n_trees: int, seed: int,
               eval_set: tuple | None = None, early_stopping_rounds: int | None = None):
    """rank:* objectives group rows by `groups` (sessions); binary objectives are pooled (`rel` > 0 = 1).
    `eval_set` = (X, rel, groups) of an inner validation block for early stopping (logloss / ndcg)."""
    import xgboost as xgb

    es = {} if eval_set is None else {"early_stopping_rounds": early_stopping_rounds}
    if params["objective"].startswith("binary"):
        model = xgb.XGBClassifier(**params, n_estimators=n_trees, random_state=seed,
                                  **({**es, "eval_metric": "logloss"} if es else {}))
        kw = {} if eval_set is None else {"eval_set": [(eval_set[0], (eval_set[1] > 0).astype(int))], "verbose": False}
        model.fit(X, (rel > 0).astype(int), **kw)
        return _Pooled(model)
    order = np.argsort(groups, kind="stable")
    _, sizes = np.unique(groups[order], return_counts=True)
    model = xgb.XGBRanker(**params, n_estimators=n_trees, random_state=seed,
                          **({**es, "eval_metric": "ndcg"} if es else {}))
    kw = {}
    if eval_set is not None:
        Xv, rv, gv = eval_set
        ov = np.argsort(gv, kind="stable")
        _, sv = np.unique(gv[ov], return_counts=True)
        kw = {"eval_set": [(Xv[ov], rv[ov])], "eval_group": [sv], "verbose": False}
    model.fit(X[order], rel[order], group=sizes, **kw)
    return model


def early_stopped_trees(X: np.ndarray, rel: np.ndarray, rows: np.ndarray, sessions: np.ndarray, n_cols: int, *,
                        params: dict, es: dict, embargo_sessions: int, seed: int) -> dict[str, Any]:
    """Tree count for a fold's training `rows`: fit on the inner split's training part and stop when the
    objective's metric on its last `inner_share` of sessions has not improved for `rounds` trees."""
    a, b = inner_split(rows, sessions, inner_share=es["inner_share"], embargo_sessions=embargo_sessions)
    m = fit_ranker(_take(X, a, n_cols), rel[a], sessions[a], params=params, n_trees=es["max_trees"], seed=seed,
                   eval_set=(_take(X, b, n_cols), rel[b], sessions[b]), early_stopping_rounds=es["rounds"])
    booster = m.model if isinstance(m, _Pooled) else m
    n = int(booster.best_iteration) + 1
    return {"n_trees": n, "inner_score": float(booster.best_score), "capped": n >= es["max_trees"],
            "metric": "logloss" if params["objective"].startswith("binary") else "ndcg",
            "inner_rows": [int(len(a)), int(len(b))]}


def _trees(X: np.ndarray, rel_rows: np.ndarray, rows: np.ndarray, sessions: np.ndarray, n_cols: int, *,
           params: dict, es: dict | None, fixed: int | None, embargo_sessions: int, seed: int) -> dict[str, Any]:
    """{"n_trees": ...}: `fixed` when given (smoke runs, configs without early stopping), else early
    stopping inside `rows` (boolean mask). `rel_rows` is the relevance of `rows` in row order."""
    if fixed:
        return {"n_trees": int(fixed)}
    rel = np.zeros(len(rows), np.float32)
    rel[rows] = rel_rows
    return early_stopped_trees(X, rel, np.flatnonzero(rows), sessions, n_cols, params=params, es=es,
                               embargo_sessions=embargo_sessions, seed=seed)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from strategies.model_training.training_report import auc
    return auc(y, s)


def _take(X: np.ndarray, rows: np.ndarray, n_cols: int) -> np.ndarray:
    """X[rows, :n_cols] as ONE copy (row fancy index + column slice; no full-width intermediate)."""
    idx = np.flatnonzero(rows) if rows.dtype == bool else rows
    return X[idx, :n_cols]


def run(bundle_dir: Path, out_dir: Path, *, device: str = "cpu", hp_search: bool = False,
        n_examples: int | None = None, max_folds: int | None = None, n_trees_override: int | None = None,
        variants: list[str] | None = None, log=print, cfg: dict = CONFIG) -> dict[str, Any]:
    """Train, judge and report every label variant. Finished folds are checkpointed in out_dir/checkpoints
    (rerunning resumes). `max_folds` / `n_trees_override` exist only for smoke tests and are recorded."""
    from strategies.model_training.training_report import ReportConfig, build_report

    t_start = time.time()
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    meta = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    if meta["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"bundle built for config {meta['config_hash']}, this code is {config_hash(cfg)}: "
                           "re-export the bundle so data and recipe match")
    if meta.get("arm_features", {}) != cfg["arms"]:
        raise RuntimeError("bundle arm features differ from the config; re-export the bundle")
    arms = cfg["arms"]
    arm_cols = sorted({col for v in arms.values() for col in v})
    if any(v and sorted(v) != arm_cols for v in arms.values()):
        raise NotImplementedError("each arm must use all arm columns (column layout: features, then arm columns)")
    feats = meta["features"]
    df, X = load_bundle(bundle_dir, feats, arm_cols, cfg)
    if (df["timestamp"] >= pd.Timestamp(cfg["data_end"], tz="UTC")).any():
        raise RuntimeError(f"bundle has rows at or after data_end {cfg['data_end']} (sealed window)")
    sessions = df["session"].astype(str).to_numpy()
    nF = len(feats)
    store = FoldStore(out_dir / "checkpoints", stamp={"config_hash": config_hash(cfg), "hp_search": bool(hp_search),
                                                       "n_trees_override": n_trees_override})
    results: dict[str, Any] = {"unit": UNIT, "config": cfg, "config_hash": config_hash(cfg), "device": device,
                               "hp_search": hp_search, "smoke": {"max_folds": max_folds, "n_trees_override": n_trees_override},
                               "rows": int(len(df)), "features": nF, "note": FINAL_TEST_NOTE,
                               "hygiene": meta.get("hygiene"), "early_stopping": cfg.get("early_stopping"),
                               "phases": sorted(int(p) for p in df["phase"].unique())}
    log(f"loaded {len(df):,} rows x {X.shape[1]} columns ({X.nbytes / 1e9:.1f} GB), "
        f"{len(np.unique(sessions))} sessions, phases {results['phases']}")

    # ---- leak screen: features at fixed clocks vs the rest-of-session return from the decision
    ls = cfg["leak_screen"]
    local = df["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    at = local.isin(ls["clocks"]).to_numpy()
    rest = pd.Series(df["px_session_close"].to_numpy(float)[at] / df["px_fill"].to_numpy(float)[at] - 1)
    screen = leak_screen(pd.DataFrame(X[at], columns=feats + arm_cols), rest, threshold=ls["threshold"])
    results["leak_screen"] = screen
    write_json(out_dir / "leak_screen.json", screen)
    if screen["leaks"]:
        raise RuntimeError(f"leak screen stopped the unit: {len(screen['leaks'])} features above |rho| "
                           f"{ls['threshold']} with the rest-of-session return; see {out_dir / 'leak_screen.json'}")
    counters = [r["feature"] for r in screen["counters"]]
    if set(counters) & set(arm_cols):
        raise RuntimeError(f"context-block features look like calendar counters: {set(counters) & set(arm_cols)}")
    if counters:   # calendar proxies (the old day_id): dropped by the pre-set rule, recorded
        keep = [i for i, f in enumerate(feats) if f not in set(counters)] + list(range(nF, X.shape[1]))
        X = X[:, keep]
        feats = [f for f in feats if f not in set(counters)]
        nF = len(feats)
    results["dropped_counters"] = counters
    results["features"] = nF
    log(f"leak screen passed ({screen['n_checked']} features checked, {len(counters)} calendar counters dropped)")

    # ---- labels
    labels: dict[str, dict] = {}
    for name, spec in cfg["labels"].items():
        if variants and not any(v.split("__")[0] == name for v in variants):
            continue
        sign = 1 if spec["side"] == "long" else -1
        if spec["kind"] == "pivot":
            y = df[spec["column"]].to_numpy(float)
            labels[name] = {"spec": spec, "binary": y, "magnitude": df[spec["grade_by"]].to_numpy(float),
                            "report_label": y, "report_kind": "binary"}
        else:
            net = post_entry_net_bp(df["px_fill"].to_numpy(float), df[f"px_exit_h{spec['horizon_min']}"].to_numpy(float),
                                    df["can_enter"].to_numpy(bool), sign=sign, cost_bp=cfg["cost_bp"])
            binary = np.where(np.isfinite(net), (net > 0).astype(float), np.nan)
            labels[name] = {"spec": spec, "binary": binary, "magnitude": net, "net_bp": net,
                            "report_label": binary, "report_kind": "binary", "valid": np.isfinite(net)}

    folds = walk_forward_folds(df["timestamp"], sessions, cfg["folds"]["starts"], cfg["folds"]["end"],
                               cfg["folds"]["embargo_sessions"])
    if max_folds:
        folds = folds[:max_folds]
    grades = cfg["model"]["relevance_grades"]
    price = None
    if (bundle_dir / cfg["minutes_file"]).exists():
        price = pd.read_parquet(bundle_dir / cfg["minutes_file"]).set_index("timestamp")
        price.index = pd.to_datetime(price.index, utc=True)
    decision = pd.Series(pd.to_datetime(df["decision_time"], utc=True).to_numpy(), index=df["timestamp"])
    results["variants"] = {}

    plan = [(lab, arm) for lab in labels for arm in arms
            if not variants or (lab if arm == "base" else f"{lab}__{arm}") in variants]
    for label_name, arm in plan:
        L = labels[label_name]
        name = label_name if arm == "base" else f"{label_name}__{arm}"
        n_cols = nF + (len(arm_cols) if arms[arm] else 0)
        feats_v = feats + (arm_cols if arms[arm] else [])
        side = L["spec"]["side"]
        seed = cfg["seeds"][side]
        es = None if n_trees_override else cfg.get("early_stopping")
        fixed = n_trees_override or (None if es else cfg["n_trees"][side])
        valid = L.get("valid", np.isfinite(L["binary"]))
        objective = L["spec"].get("objective", cfg["model"]["objective"])
        for fold in folds:
            if store.has(name, fold.k):
                log(f"{name} fold {fold.k}: checkpoint found, skipped")
                continue
            t0 = time.time()
            tr = fold.train & valid
            te = fold.test
            overrides = None
            if hp_search:
                tr_idx = np.flatnonzero(tr)

                def fit_score(params, a, b):
                    m = fit_ranker(_take(X, a, n_cols), graded(L["binary"][a] > 0, L["magnitude"][a], grades),
                                   sessions[a], params=_xgb_params(cfg, params, device, objective),
                                   n_trees=fixed or cfg["hp_search"]["trial_trees"], seed=seed)
                    ok = np.isfinite(L["binary"][b])
                    return _auc(L["binary"][b][ok], m.predict(_take(X, b[ok], n_cols)))

                hs = nested_hp_search(tr_idx, sessions, fit_score, trials=cfg["hp_search"]["trials"], seed=seed + fold.k)
                overrides = hs["best"]
                write_json(out_dir / "hp_search" / f"{name}__fold{fold.k}.json", hs)
            rel_tr = graded(L["binary"][tr] > 0, L["magnitude"][tr], grades)
            params = _xgb_params(cfg, overrides, device, objective)
            trees = _trees(X, rel_tr, tr, sessions, n_cols, params=params, es=es, fixed=fixed,
                           embargo_sessions=cfg["folds"]["embargo_sessions"], seed=seed)
            n_trees = trees["n_trees"]
            X_tr = _take(X, tr, n_cols)
            model = fit_ranker(X_tr, rel_tr, sessions[tr], params=params, n_trees=n_trees, seed=seed)
            twin_rel = shuffle_within(rel_tr, sessions[tr], seed=seed + 1000 + fold.k)
            twin = fit_ranker(X_tr, twin_rel, sessions[tr], params=params, n_trees=n_trees, seed=seed)
            del X_tr
            X_te = _take(X, te, n_cols)
            part = pd.DataFrame({"timestamp": df["timestamp"][te].to_numpy(), "score": model.predict(X_te),
                                 "control": twin.predict(X_te), "fold": fold.k, "n_trees": n_trees,
                                 "inner_score": trees.get("inner_score", np.nan)})
            store.save(name, fold.k, part)
            log(f"{name} fold {fold.k} {fold.test_start.date()}..{fold.test_end.date()}: train {int(tr.sum()):,} "
                f"test {int(te.sum()):,}, {n_trees} trees{' (CAPPED)' if trees.get('capped') else ''} "
                f"({time.time() - t0:.0f}s)")
        oof = store.load_all(name).sort_values("timestamp")
        oof["timestamp"] = pd.to_datetime(oof["timestamp"], utc=True)
        trees_by_fold = ({int(k): {"n_trees": int(g["n_trees"].iloc[0]), "inner_score": float(g["inner_score"].iloc[0])}
                          for k, g in oof.groupby("fold")} if "n_trees" in oof.columns else {})
        fr = df[["timestamp", "session", "phase", "px_fill", "can_enter"]].merge(
            oof.drop(columns=[c for c in ("n_trees", "inner_score") if c in oof.columns]), on="timestamp")
        fr["label"] = pd.Series(L["report_label"], index=df["timestamp"]).reindex(fr["timestamp"]).to_numpy()
        # ---- report (signals drawn at the decision minute, on 1-minute candles)
        rep_dir = out_dir / name / "report"
        pred = pd.DataFrame({"timestamp": decision.reindex(fr["timestamp"]).to_numpy(), "entity": "SPY",
                             "score": fr["score"], "label": fr["label"], "split": "fold" + fr["fold"].astype(str),
                             "control": fr["control"], "day": fr["session"]})
        pred = pred[np.isfinite(pred["label"].to_numpy(float))]
        rcfg = ReportConfig(module=f"{UNIT}_{name}", label_kind=L["report_kind"], top_frac=cfg["report"]["top_frac"][side],
                            group_col="timestamp", example_bars=cfg["report"]["example_bars"])
        rep = build_report(pred, rep_dir, rcfg, price=price,
                           n_examples=cfg["report"]["n_examples"] if n_examples is None else n_examples,
                           extra={"label": L["spec"], "arm": arm, "arm_features": arms[arm], "objective": objective,
                                  "hp_search": bool(hp_search), "grid": "1-minute decisions, 10 phases"})
        # ---- policy replay: model and twin, at every cadence
        pol = {cad: {who: policy_results(cadence_rows(fr, phases), col, side, cfg)
                     for who, col in (("model", "score"), ("twin", "control"))}
               for cad, phases in cfg["policy"]["cadences"].items()}
        write_json(out_dir / name / "policy_replay.json", pol)
        fr.to_parquet(out_dir / name / "oof.parquet", index=False)
        sk = {who: skill(pred["label"].to_numpy(float), pred[col].to_numpy(float), pred["day"].to_numpy(),
                         L["report_kind"]) for who, col in (("model", "score"), ("twin", "control"))}
        if "net_bp" in L:   # what the top-scored rows' trades earn, pooled (before the policy's exits)
            net_s = pd.Series(L["net_bp"], index=df["timestamp"]).reindex(fr["timestamp"]).to_numpy()
            ok = np.isfinite(fr["label"].to_numpy(float))
            s = fr["score"].to_numpy(float)
            top = ok & (s >= np.quantile(s[ok], 1 - cfg["report"]["top_frac"][side]))
            sk["top_mean_net_bp"] = float(np.nanmean(net_s[top]))
            sk["all_mean_net_bp"] = float(np.nanmean(net_s[ok]))
        results["variants"][name] = {
            "label": L["spec"], "arm": arm, "overall": rep["overall"], "skill": sk, "skill_metric": "AUC (pooled)",
            "policy": {cad: {who: {p: v[who][p] for p in ("selection", "holdout")} for who in ("model", "twin")}
                       for cad, v in pol.items()},
            "chosen_threshold_by_fold": {cad: v["model"]["chosen_threshold_by_fold"] for cad, v in pol.items()},
            "trees_by_fold": trees_by_fold}
        # ---- final model on every labelled row before the folds' end (for deployment if chosen)
        fin_rows = valid & (df["timestamp"] < pd.Timestamp(cfg["folds"]["end"], tz="UTC")).to_numpy()
        rel_fin = graded(L["binary"][fin_rows] > 0, L["magnitude"][fin_rows], grades)
        params_fin = _xgb_params(cfg, None, device, objective)
        trees_fin = _trees(X, rel_fin, fin_rows, sessions, n_cols, params=params_fin, es=es, fixed=fixed,
                           embargo_sessions=cfg["folds"]["embargo_sessions"], seed=seed)
        n_trees = trees_fin["n_trees"]
        X_fin = _take(X, fin_rows, n_cols)
        final = fit_ranker(X_fin, rel_fin, sessions[fin_rows], params=params_fin, n_trees=n_trees, seed=seed)
        del X_fin
        final.get_booster().save_model(str(out_dir / name / "final_model.ubj"))
        write_json(out_dir / name / "final_model_meta.json", {"features": feats_v, "n_trees": n_trees, "seed": seed,
                                                              "early_stopping": trees_fin,
                                                              "rows": int(fin_rows.sum()), "config_hash": config_hash(cfg),
                                                              "grid": cfg["grid"]})
        log(f"{name}: report + replay + final model written")

    results["arm_verdicts"] = {}
    for lab in labels:
        for arm in arms:
            if arm == "base" or f"{lab}__{arm}" not in results["variants"] or lab not in results["variants"]:
                continue
            results["arm_verdicts"][f"{lab}__{arm}"] = arm_verdict(
                pd.read_parquet(out_dir / lab / "oof.parquet"), pd.read_parquet(out_dir / f"{lab}__{arm}" / "oof.parquet"),
                labels[lab]["report_kind"], cfg)
    results["headline"] = headline(results)
    results["seconds"] = round(time.time() - t_start, 1)
    write_json(out_dir / "results.json", results)
    return results


def skill(label: np.ndarray, score: np.ndarray, day: np.ndarray, kind: str) -> float:
    """Pooled AUC for a binary label; pooled Spearman IC for a numeric one."""
    ok = np.isfinite(label) & np.isfinite(score)
    if kind == "binary":
        return _auc(label[ok], score[ok])
    # pooled, never within-day: within-day ranks compare a bar with that day's future path
    return float(pd.Series(score[ok]).rank().corr(pd.Series(label[ok]).rank()))


def arm_verdict(base: pd.DataFrame, arm: pd.DataFrame, kind: str, cfg: dict = CONFIG) -> dict[str, Any]:
    """The plan's fixed keep rule for a context-block arm, on the SELECTION window only."""
    rule = cfg["arm_rule"]
    sel_end = pd.Timestamp(cfg["selection_end"], tz="UTC")
    j = base.merge(arm[["timestamp", "score", "control"]], on="timestamp", suffixes=("_b", "_x"))
    j["timestamp"] = pd.to_datetime(j["timestamp"], utc=True)
    j = j[(j["timestamp"] < sel_end) & np.isfinite(j["label"].to_numpy(float))]
    lab, day = j["label"].to_numpy(float), j["session"].to_numpy()

    def sk(col, m=None):
        m = np.ones(len(j), bool) if m is None else m
        return skill(lab[m], j[col].to_numpy(float)[m], day[m], kind)

    week = j["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%G-%V").to_numpy()
    weeks = np.unique(week)
    by_week = pd.Series(np.arange(len(j))).groupby(week).indices
    rng = np.random.default_rng(20261201)
    diffs = []
    for _ in range(rule["draws"]):
        idx = np.concatenate([by_week[w] for w in rng.choice(weeks, len(weeks))])
        m = np.zeros(len(j), bool)
        m[idx] = True    # rank metrics on a resample with repeats ~ on its support; repeats ignored
        diffs.append(sk("score_x", m) - sk("score_b", m))
    years = j["timestamp"].dt.year.to_numpy()
    year_gain = {int(y): float(sk("score_x", years == y) - sk("score_b", years == y)) for y in np.unique(years)}
    out = {"skill_base": sk("score_b"), "skill_x": sk("score_x"), "skill_x_twin": sk("control_x"),
           "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
           "year_gain": year_gain, "year_share_positive": float(np.mean([v > 0 for v in year_gain.values()])),
           "rule": rule["keep_if"]}
    out["keep"] = bool(out["diff_ci95"][0] > 0 and out["skill_x"] > out["skill_x_twin"]
                       and out["year_share_positive"] >= rule["min_year_share"])
    return out


def headline(results: dict) -> list[dict]:
    rows = []
    for name, v in results.get("variants", {}).items():
        for cad, by_who in v["policy"].items():
            for period in ("selection", "holdout"):
                for who in ("model", "twin"):
                    p = by_who[who][period]
                    rows.append({"variant": name, "cadence": cad, "period": period, "who": who,
                                 "skill_metric": v["skill_metric"], "skill": v["skill"][who],
                                 "live_thr_mean_bp": p["live"]["mean_bp"], "live_thr_sharpe": p["live"]["daily_sharpe"],
                                 "profit_thr_mean_bp": p["profit_chosen"]["mean_bp"],
                                 "profit_thr_sharpe": p["profit_chosen"]["daily_sharpe"],
                                 "profit_thr_trades_per_day": p["profit_chosen"]["trades_per_day"]})
    return rows
