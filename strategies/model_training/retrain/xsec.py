"""Cross-sectional ranking unit: one training recipe for every multi-ticker module.

Momentum, HTF swing, the 30m swing and Meta all rank many tickers at each decision time, so they share
this module. Each module only supplies a CONFIG (labels, horizon, folds, slots) and an exporter that
writes the bundle.

Bundle (built locally by the module's exporter; `bundle_manifest.json` carries the config hash):
  matrix files (`bundle_glob`): one row per (decision time, ticker), in any order, with
      timestamp      decision time (UTC), the moment every feature on the row is known;
      entity         ticker;
      session        the decision's session date, YYYY-MM-DD;
      can_enter      the row may open a position (tradable, priced, inside the universe);
      features, label columns, and per label variant its `outcome` column: the gross return of the
      trade the label describes, from the decision price to the exit `hold_sessions` sessions later at
      the same clock time.
  `closes_file`: entity, session, close (daily closes for marking open positions every session).

Recipe per label variant (fixed in CONFIG before any run):
  * walk-forward folds, embargo >= the label horizon; pooled binary:logistic XGBoost (the Stage 3 recipe);
    with `early_stopping` in CONFIG (2026-12-14) each fold picks its tree count on an embargoed inner split
    of its own training rows (last 15% of sessions, logloss, 60 rounds, <= 1,000 trees), then refits on all
    of them with that count; the final model does the same on every row before the folds' end;
  * a twin trained on labels shuffled WITHIN each cross-section (decision time): a ranker that learned
    nothing still shows top-k excess through a volatility or beta tilt, and the twin shows how much;
  * the standard report in ranking mode (rank correlation between score and the continuous outcome
    within each cross-section, top-decile excess), with example charts;
  * a slot replay: at most `k` names; at each decision time empty slots are filled with the top-scored
    names not already held; each position is held `hold_sessions` sessions and exits at the same clock
    time; cost per round trip; equal weight 1/k per slot; positions marked at every session close.
    Replayed at each cadence (the same model scored at coarser decision times only);
  * folds before `selection_end` are the selection window, the rest the holdout; rows from `data_end`
    are never exported.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategies.model_training.retrain.common import (FoldStore, config_hash, inner_split, leak_screen,
                                                       shuffle_within, walk_forward_folds, write_json)

META_COLS = ["timestamp", "entity", "session", "can_enter"]
VARIANT_DONE = "variant_done.json"      # written last in a variant: a rerun skips the whole variant


def _read_json(path: Path) -> Any:
    """A finished step's JSON, or None when it is missing or was cut off mid-write."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------

def _variant_cols(cfg: dict) -> list[str]:
    cols = set()
    for v in cfg["labels"].values():
        cols |= {v["column"], v["outcome"], v.get("report_label", v["outcome"]), v.get("exit_col", "exit_ts"),
                 "entry_px", "entry_session"}
    return sorted(cols)


def load_bundle(bundle_dir: Path, feats: list[str], arm_cols: list[str], cfg: dict,
                batch_rows: int = 200_000) -> tuple[pd.DataFrame, np.ndarray]:
    """Meta/label columns as a DataFrame and features (+ arm columns last) as one float32 array, both
    sorted by (timestamp, entity). Features are read in row batches straight into the array."""
    import pyarrow.parquet as pq

    files = sorted(Path(bundle_dir).glob(cfg["bundle_glob"]))
    if not files:
        raise FileNotFoundError(f"no {cfg['bundle_glob']} in {bundle_dir}")
    small = META_COLS + _variant_cols(cfg)   # includes entry_px and exit_ts
    df = pd.concat([pd.read_parquet(f, columns=small) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    order = np.lexsort((df["entity"].to_numpy(), df["timestamp"].to_numpy()))
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))
    df = df.iloc[order].reset_index(drop=True)
    if df.duplicated(["timestamp", "entity"]).any():
        raise RuntimeError("duplicate (timestamp, entity) rows")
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
# Slot replay
# ---------------------------------------------------------------------------

def replay_slots(frame: pd.DataFrame, score_col: str, outcome_col: str, *, k: int, cost_bp: float,
                 exit_col: str = "exit_ts", entry_px_col: str = "entry_px", side: int = 1) -> pd.DataFrame:
    """Top-k slot policy on one contiguous block. `frame` rows: timestamp, entity, session, can_enter,
    score, outcome (gross return of the hold), exit timestamp. A slot frees at its exit time and can be
    refilled at that same decision time. Trades whose exit lies past the block's last decision are
    kept (their outcome is known) and flagged `past_block`."""
    f = frame.sort_values(["timestamp", score_col], ascending=[True, False], kind="stable")
    f = f[f["can_enter"].astype(bool) & np.isfinite(f[score_col].to_numpy(float))
          & np.isfinite(f[outcome_col].to_numpy(float))]
    last = frame["timestamp"].max()
    held: dict[str, pd.Timestamp] = {}
    trades = []
    for ts, rows in f.groupby("timestamp", sort=True):
        for name in [e for e, x in held.items() if x <= ts]:
            del held[name]
        free = k - len(held)
        if free <= 0:
            continue
        pick = rows[~rows["entity"].isin(held.keys())].head(free)
        for r in pick.itertuples(index=False):
            ex = getattr(r, exit_col)
            held[r.entity] = ex
            # the position starts on its ENTRY session (a 16:00 decision fills at the next open)
            trades.append((ts, r.entity, getattr(r, "entry_session", r.session), ex, float(getattr(r, entry_px_col)),
                           float(getattr(r, outcome_col))))
    t = pd.DataFrame(trades, columns=["entry_ts", "entity", "entry_session", "exit_ts", "entry_px", "gross"])
    t["exit_session"] = (pd.to_datetime(t["exit_ts"], utc=True).dt.tz_convert("America/New_York")
                         .dt.strftime("%Y-%m-%d"))
    t["net"] = t["gross"] - cost_bp / 1e4
    t["side"] = side            # +1 long, -1 short (gross is already the short's return)
    t["past_block"] = t["exit_ts"] > last
    return t


def mark_daily(trades: pd.DataFrame, closes: pd.DataFrame | None, sessions: list[str], k: int,
               cost_bp: float) -> pd.Series:
    """Daily portfolio return, equal weight 1/k per slot. With `closes` (same price basis as the entry
    prices), each open position is marked at every session close: entry day close/entry - 1, then
    close-to-close, then exit/previous close - 1 minus the cost on the exit day. Without closes (or with
    a gap in a position's close path) the whole trade lands on its exit session, which understates
    drawdowns; `marked_share` in the summary says how much was marked."""
    out = pd.Series(0.0, index=pd.Index(sessions, name="session"))
    out.attrs["marked"] = 0
    if trades.empty:
        return out
    pos = {s: i for i, s in enumerate(sessions)}
    px = closes.set_index(["entity", "session"])["close"] if closes is not None else None
    for tr in trades.itertuples(index=False):
        i0, i1 = pos.get(tr.entry_session), pos.get(tr.exit_session)
        if i0 is None or i1 is None or i1 <= i0 or px is None:
            out[tr.exit_session if tr.exit_session in pos else sessions[-1]] += tr.net / k
            continue
        days = sessions[i0:i1 + 1]
        c = px.reindex([(tr.entity, d) for d in days[:-1]]).to_numpy(float)
        if not np.isfinite(c).all() or not np.isfinite(tr.entry_px) or tr.entry_px <= 0:
            out[tr.exit_session] += tr.net / k
            continue
        side = getattr(tr, "side", 1)
        exit_px = tr.entry_px * (1 + side * tr.gross)          # a short's gross = -(exit/entry - 1)
        levels = np.r_[tr.entry_px, c, exit_px]
        rets = side * (levels[1:] / levels[:-1] - 1)           # a short marked as a daily-rebalanced -1x
        rets[-1] -= cost_bp / 1e4
        out[days] += rets / k
        out.attrs["marked"] += 1
    return out


def summarize(trades: pd.DataFrame, daily: pd.Series) -> dict[str, float]:
    sd = daily.std()
    eq = (1 + daily).cumprod()
    return {"trades": int(len(trades)), "trades_per_session": float(len(trades) / max(len(daily), 1)),
            "mean_net_pct": float(trades["net"].mean() * 100) if len(trades) else float("nan"),
            "win_rate": float((trades["net"] > 0).mean()) if len(trades) else float("nan"),
            "total_return_pct": float((eq.iloc[-1] - 1) * 100) if len(eq) else float("nan"),
            "daily_sharpe": float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
            "max_drawdown_pct": float(((eq / eq.cummax()) - 1).min() * 100) if len(eq) else float("nan")}


def cadence_rows(frame: pd.DataFrame, clocks: list[str] | None) -> pd.DataFrame:
    """Rows whose decision clock time (America/New_York, HH:MM) is in `clocks`; None = every row."""
    if clocks is None:
        return frame
    hhmm = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    return frame[hhmm.isin(clocks).to_numpy()]


def policy_results(frame: pd.DataFrame, score_col: str, outcome_col: str, closes: pd.DataFrame | None,
                   cfg: dict, exit_col: str = "exit_ts", side: int = 1) -> dict[str, Any]:
    """One continuous replay over all out-of-fold rows (every score is out of sample, so slots carry
    across fold boundaries), split into the selection window and the holdout by session."""
    pol = cfg["policy"]
    tr = replay_slots(frame, score_col, outcome_col, k=pol["k"], cost_bp=pol["cost_bp"], exit_col=exit_col, side=side)
    first = frame["session"].min()
    last = max([frame["session"].max()] + (tr["exit_session"].tolist() if len(tr) else []))
    if closes is not None:
        cal = sorted(closes["session"].unique())
    else:
        cal = sorted(set(frame["session"]) | set(tr["exit_session"]))
    sessions = [d for d in cal if first <= d <= last]
    daily = mark_daily(tr, closes, sessions, pol["k"], pol["cost_bp"])
    sel = pd.Timestamp(cfg["selection_end"]).strftime("%Y-%m-%d")
    out = {"marked_share": float(daily.attrs["marked"] / max(len(tr), 1))}
    for period, tmask, dmask in (("selection", tr["entry_session"] < sel, daily.index < sel),
                                 ("holdout", tr["entry_session"] >= sel, daily.index >= sel)):
        if dmask.any():
            out[period] = summarize(tr[tmask.to_numpy()], daily[dmask])
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _params(cfg: dict, device: str) -> dict:
    p = dict(cfg["model"])
    p.update({"device": device, "verbosity": 0})
    return p


def _fit(X: np.ndarray, y: np.ndarray, params: dict, n_trees: int, seed: int):
    import xgboost as xgb

    m = xgb.XGBClassifier(**params, n_estimators=n_trees, random_state=seed)
    m.fit(X, y.astype(int))
    return m


def early_stopped_trees(X: np.ndarray, y: np.ndarray, rows: np.ndarray, sessions: np.ndarray, n_cols: int, *,
                        params: dict, es: dict, embargo_sessions: int, seed: int) -> dict[str, Any]:
    """Tree count for `rows` (a fold's training rows): fit on the inner split's training part, stop when
    logloss on its last `inner_share` of sessions has not improved for `rounds` trees."""
    import xgboost as xgb

    a, b = inner_split(rows, sessions, inner_share=es["inner_share"], embargo_sessions=embargo_sessions)
    m = xgb.XGBClassifier(**params, n_estimators=es["max_trees"], early_stopping_rounds=es["rounds"],
                          eval_metric="logloss", random_state=seed)
    X_a = _take(X, a, n_cols)
    X_b = _take(X, b, n_cols)
    m.fit(X_a, y[a].astype(int), eval_set=[(X_b, y[b].astype(int))], verbose=False)
    n = int(m.best_iteration) + 1
    return {"n_trees": n, "inner_logloss": float(m.best_score), "capped": n >= es["max_trees"],
            "inner_rows": [int(len(a)), int(len(b))]}


def _take(X: np.ndarray, rows: np.ndarray, n_cols: int) -> np.ndarray:
    idx = np.flatnonzero(rows) if rows.dtype == bool else rows
    return X[idx, :n_cols]


def run(bundle_dir: Path, out_dir: Path, *, cfg: dict, device: str = "cpu", hp_search: bool = False,
        n_examples: int | None = None, max_folds: int | None = None, n_trees_override: int | None = None,
        variants: list[str] | None = None, log=print) -> dict[str, Any]:
    """Train, judge and report every label variant (and arm). Folds checkpoint to out_dir/checkpoints."""
    from strategies.model_training.training_report import ReportConfig, build_report

    if hp_search:
        log("hp_search is not implemented for cross-sectional units yet; using the fixed parameters")
    t_start = time.time()
    unit = cfg["unit"]
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    meta = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    if meta["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"bundle built for config {meta['config_hash']}, this code is {config_hash(cfg)}: "
                           "re-export the bundle so data and recipe match")
    arms = cfg["arms"]
    if meta.get("arm_features", {}) != arms:
        raise RuntimeError("bundle arm features differ from the config; re-export the bundle")
    arm_cols = sorted({c for v in arms.values() for c in v})
    if any(v and sorted(v) != arm_cols for v in arms.values()):
        raise NotImplementedError("each arm must use all arm columns (column layout: features, then arm columns)")
    feats = meta["features"]
    df, X = load_bundle(bundle_dir, feats, arm_cols, cfg)
    if (df["timestamp"] >= pd.Timestamp(cfg["data_end"], tz="UTC")).any():
        raise RuntimeError(f"bundle has rows at or after data_end {cfg['data_end']} (sealed window)")
    closes = None
    if cfg.get("closes_file") and (bundle_dir / cfg["closes_file"]).exists():
        closes = pd.read_parquet(bundle_dir / cfg["closes_file"])
    sessions = df["session"].astype(str).to_numpy()
    xsec = pd.factorize(df["timestamp"])[0]
    nF = len(feats)
    results: dict[str, Any] = {"unit": unit, "config": cfg, "config_hash": config_hash(cfg), "device": device,
                               "smoke": {"max_folds": max_folds, "n_trees_override": n_trees_override},
                               "rows": int(len(df)), "features": nF, "entities": int(df["entity"].nunique()),
                               "decision_times": int(xsec.max() + 1), "hygiene": meta.get("hygiene"),
                               "early_stopping": cfg.get("early_stopping")}
    log(f"{unit}: {len(df):,} rows x {X.shape[1]} columns ({X.nbytes / 1e9:.1f} GB), "
        f"{results['entities']} tickers, {results['decision_times']:,} decision times")

    # ---- leak screen: features vs each variant's outcome (the forward return), at the configured clocks
    ls = cfg["leak_screen"]
    first = next(iter(cfg["labels"].values()))
    at = cadence_rows(df.assign(_i=np.arange(len(df))), ls["clocks"])["_i"].to_numpy()
    at = at[np.isfinite(df[first["outcome"]].to_numpy(float)[at])]
    if len(at) > ls.get("max_rows", 200_000):
        at = np.sort(np.random.default_rng(0).choice(at, ls.get("max_rows", 200_000), replace=False))
    screen = leak_screen(pd.DataFrame(X[at], columns=feats + arm_cols),
                         pd.Series(df[first["outcome"]].to_numpy(float)[at]), threshold=ls["threshold"])
    write_json(out_dir / "leak_screen.json", screen)
    results["leak_screen"] = screen
    if screen["leaks"]:
        raise RuntimeError(f"leak screen stopped the unit: {len(screen['leaks'])} features above |rho| "
                           f"{ls['threshold']} with the forward return; see {out_dir / 'leak_screen.json'}")
    log(f"leak screen passed ({screen['n_checked']} features checked)")

    folds = walk_forward_folds(df["timestamp"], sessions, cfg["folds"]["starts"], cfg["folds"]["end"],
                               cfg["folds"]["embargo_sessions"])
    if max_folds:
        folds = folds[:max_folds]
    store = FoldStore(out_dir / "checkpoints", stamp={"config_hash": config_hash(cfg), "n_trees_override": n_trees_override})
    params = _params(cfg, device)
    # example charts: each ticker's decision-time prices (markers line up with the decisions exactly)
    price = df[["timestamp", "entity", "entry_px"]].dropna().set_index("timestamp")
    price = price.assign(open=price["entry_px"], high=price["entry_px"], low=price["entry_px"],
                         close=price["entry_px"])[["entity", "open", "high", "low", "close"]]
    results["variants"] = {}
    # every label's base model first, then the arms: Meta stacks the base out-of-fold scores, so a run cut
    # short (credits, disconnect) still leaves Meta's inputs done
    plan = [(lab, arm) for arm in arms for lab in cfg["labels"]
            if not variants or (lab if arm == "base" else f"{lab}__{arm}") in variants]
    chash = config_hash(cfg)
    run_stamp = {"config_hash": chash, "n_trees_override": n_trees_override, "max_folds": max_folds}
    # A rerun reuses a finished wrap-up step (report, replay, final model) instead of redoing it. Only in full
    # runs: the checkpoint stamp pins the config and tree override of this folder, not a smoke run's max_folds.
    reuse = max_folds is None and n_trees_override is None
    for label_name, arm in plan:
        spec = cfg["labels"][label_name]
        name = label_name if arm == "base" else f"{label_name}__{arm}"
        vdir = out_dir / name
        done = _read_json(vdir / VARIANT_DONE)
        if done is not None and done.get("stamp") == run_stamp and (vdir / "final_model.ubj").exists():
            results["variants"][name] = done["result"]
            log(f"{name}: already complete (report, replay, final model), skipped")
            continue
        n_cols = nF + (len(arm_cols) if arms[arm] else 0)
        y = df[spec["column"]].to_numpy(float)
        valid = np.isfinite(y)
        seed = cfg["seeds"].get(label_name, 42)
        es = None if n_trees_override else cfg.get("early_stopping")
        fixed = n_trees_override or (None if es else cfg["n_trees"].get(label_name, 400))

        def trees_for(rows):
            if fixed:
                return {"n_trees": int(fixed)}
            return early_stopped_trees(X, y, rows, sessions, n_cols, params=params, es=es,
                                       embargo_sessions=cfg["folds"]["embargo_sessions"], seed=seed)

        for fold in folds:
            if store.has(name, fold.k):
                log(f"{name} fold {fold.k}: checkpoint found, skipped")
                continue
            t0 = time.time()
            tr, te = fold.train & valid, fold.test
            trees = trees_for(tr)
            n_trees = trees["n_trees"]
            X_tr = _take(X, tr, n_cols)
            model = _fit(X_tr, y[tr], params, n_trees, seed)
            twin = _fit(X_tr, shuffle_within(y[tr], xsec[tr], seed=seed + 1000 + fold.k), params, n_trees, seed)
            del X_tr
            X_te = _take(X, te, n_cols)
            part = pd.DataFrame({"timestamp": df["timestamp"][te].to_numpy(), "entity": df["entity"][te].to_numpy(),
                                 "score": model.predict_proba(X_te)[:, 1], "control": twin.predict_proba(X_te)[:, 1],
                                 "fold": fold.k, "n_trees": n_trees,
                                 "inner_logloss": trees.get("inner_logloss", np.nan)})
            store.save(name, fold.k, part)
            log(f"{name} fold {fold.k} {fold.test_start.date()}..{fold.test_end.date()}: train {int(tr.sum()):,} "
                f"test {int(te.sum()):,}, {n_trees} trees{' (CAPPED)' if trees.get('capped') else ''} "
                f"({time.time() - t0:.0f}s)")
        t_wrap = time.time()
        steps = []
        vdir.mkdir(parents=True, exist_ok=True)
        oof = store.load_all(name)
        oof["timestamp"] = pd.to_datetime(oof["timestamp"], utc=True)
        exit_col = spec.get("exit_col", "exit_ts")
        keep = META_COLS + sorted({spec["outcome"], spec.get("report_label", spec["outcome"]), exit_col, "entry_px",
                                   "entry_session"})
        fr = df[keep].merge(oof, on=["timestamp", "entity"])
        fr["label"] = fr[spec.get("report_label", spec["outcome"])]
        rep_dir = out_dir / name / "report"
        pred = pd.DataFrame({"timestamp": fr["timestamp"], "entity": fr["entity"], "score": fr["score"],
                             "label": fr["label"], "split": "fold" + fr["fold"].astype(str), "control": fr["control"],
                             "day": fr["session"]})
        pred = pred[np.isfinite(pred["label"].to_numpy(float))]
        steps.append(f"scores joined {time.time() - t_wrap:.0f}s")
        t0 = time.time()
        rep = _read_json(rep_dir / "metrics.json") if reuse else None     # build_report writes it last
        if rep is None or "overall" not in rep:
            rcfg = ReportConfig(module=f"{unit}_{name}", label_kind="ranking", top_frac=cfg["report"]["top_frac"],
                                group_col="timestamp", example_bars=cfg["report"]["example_bars"])
            rep = build_report(pred, rep_dir, rcfg, price=price,
                               n_examples=cfg["report"]["n_examples"] if n_examples is None else n_examples,
                               extra={"label": spec, "arm": arm, "arm_features": arms[arm]})
            steps.append(f"report {time.time() - t0:.0f}s")
        else:
            steps.append("report reused")
        t0 = time.time()
        side = -1 if spec.get("side") == "short" else 1
        pol = _read_json(vdir / "policy_replay.json") if reuse else None
        if pol is None or set(pol) != set(cfg["policy"]["cadences"]):
            pol = {cad: {who: policy_results(cadence_rows(fr, clocks), col, spec["outcome"], closes, cfg, exit_col, side)
                         for who, col in (("model", "score"), ("twin", "control"))}
                   for cad, clocks in cfg["policy"]["cadences"].items()}
            write_json(vdir / "policy_replay.json", pol)
            steps.append(f"replay {time.time() - t0:.0f}s")
        else:
            steps.append("replay reused")
        if not (reuse and (vdir / "oof.parquet").exists()):
            tmp = vdir / "oof.parquet.tmp"
            fr.to_parquet(tmp, index=False)
            tmp.replace(vdir / "oof.parquet")
        results["variants"][name] = {"label": spec, "arm": arm, "overall": rep["overall"],
                                     "skill": {"model": float(rep["overall"]["ic_mean"]), "twin": _ic_mean(pred, "control")},
                                     "skill_metric": "mean IC within each decision time", "policy": pol,
                                     "trees_by_fold": _trees_by_fold(oof)}
        t0 = time.time()
        fmeta = _read_json(vdir / "final_model_meta.json") if reuse else None   # written after the model
        if fmeta is not None and fmeta.get("config_hash") == chash and (vdir / "final_model.ubj").exists():
            steps.append("final model reused")
        else:
            fin = valid & (df["timestamp"] < pd.Timestamp(cfg["folds"]["end"], tz="UTC")).to_numpy()
            trees_fin = trees_for(fin)
            n_trees = trees_fin["n_trees"]
            X_fin = _take(X, fin, n_cols)
            final = _fit(X_fin, y[fin], params, n_trees, seed)
            del X_fin
            vdir.mkdir(parents=True, exist_ok=True)
            final.get_booster().save_model(str(vdir / "final_model.ubj"))
            write_json(vdir / "final_model_meta.json",
                       {"features": feats + (arm_cols if arms[arm] else []), "n_trees": n_trees, "seed": seed,
                        "early_stopping": trees_fin, "rows": int(fin.sum()), "config_hash": chash})
            steps.append(f"final model {time.time() - t0:.0f}s")
        write_json(vdir / VARIANT_DONE, {"stamp": run_stamp, "result": results["variants"][name]})
        log(f"{name}: report + replay + final model written ({', '.join(steps)}; {time.time() - t_wrap:.0f}s)")
    results["headline"] = headline(results)
    results["seconds"] = round(time.time() - t_start, 1)
    write_json(out_dir / "results.json", results)
    return results


def _trees_by_fold(oof: pd.DataFrame) -> dict[int, dict]:
    """Tree count and inner logloss of each fold's model (constant columns of its checkpoint)."""
    if "n_trees" not in oof.columns:
        return {}
    g = oof.groupby("fold")[["n_trees", "inner_logloss"]].first()
    return {int(k): {"n_trees": int(r["n_trees"]), "inner_logloss": float(r["inner_logloss"])} for k, r in g.iterrows()}


def _ic_mean(pred: pd.DataFrame, col: str) -> float:
    g = pred.dropna(subset=[col, "label"]).groupby("timestamp")
    ic = g.apply(lambda x: x[col].rank().corr(x["label"].rank()) if len(x) >= 5 else np.nan, include_groups=False)
    return float(ic.dropna().mean())


def headline(results: dict) -> list[dict]:
    rows = []
    for name, v in results.get("variants", {}).items():
        for cad, by_who in v["policy"].items():
            for who in ("model", "twin"):
                for period, p in by_who[who].items():
                    if not isinstance(p, dict):
                        continue
                    rows.append({"variant": name, "cadence": cad, "period": period, "who": who,
                                 "ic": v["skill"][who], **{f"replay_{k}": val for k, val in p.items()}})
    return rows
