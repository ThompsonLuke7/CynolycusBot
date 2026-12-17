"""SPY level-touch unit of the unified retrain: can context pick level touches worth fading, and is it the level?

Pre-registration (frozen 2026-12-14 02:13 ET, before any training):
research/level_scope_2026-12-09/08_ml_preregistration.md. Data: research/level_scope_2026-12-09/05_event_table.py.

Rows: resolved visit events (1-minute closes within 0.05 ATR of a line) at real SPY lines (TA, same-day and 0-2 DTE
options levels) and at 3 shifted copies of each day's whole line set (fake lines), 2023-03-01..2026-05-29.
Label `held`: a close 0.10 ATR back on the approach side before one 0.10 ATR through. Trade: fade the touch, next-minute
open in, open after the barrier close out, minus $0.02/share (`usd_net`).

Per arm (base; X = base + the shared market context block) and fold, three models with one fixed recipe:
  R  trained and scored on real-line events;
  F  trained and scored on fake-line events;
  T  R's twin with labels shuffled within each session.
A model takes an event when its predicted hold probability is >= the 80th percentile of its own out-of-fold predictions
on all EARLIER folds (fold 1: skill only). Measures (development = test folds before 2026; the 2026 fold is the
holdout, read once for the arm chosen on development): P1 AUC(R) - AUC(T), P2 R's selected real events' net $/share,
P3 P2 minus F's selected fake events' net $/share; session bootstrap.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategies.model_training.retrain.common import (FoldStore, config_hash, leak_screen, shuffle_within,
                                                      walk_forward_folds, write_json)

UNIT = "spy_levels"
KINDS = ["PDH", "PDL", "PDC", "PMH", "PML", "ORH", "ORL", "OPT"]
BASE_FEATURES = (["side", "entry_off", "rw_hold", "minute", "dow", "mv5", "mv15", "mv30", "rv30", "vol5_rel",
                  "range_so_far", "pos_in_range", "trend_into", "vwap_side", "gap_toward", "lvl_from_open", "atr_pct",
                  "visit_no", "mins_since_prev", "n_near_ta", "n_near_opt",
                  "d0_cw", "d0_pw", "d0_mag", "d012_cw", "d012_pw", "d012_mag", "oi_call", "oi_put", "oi_d0", "oi_rank",
                  "gex_sign", "flip_side", "cw_dist", "pw_dist"]
                 + [f"kind_{k}" for k in KINDS])
NEVER = {"day", "copy", "real", "tid", "layer", "level", "orig_level", "e", "exit_e", "held", "pnl_atr", "pnl_exec_atr",
         "atr", "usd_net", "timestamp", "kind"}
MARKET_FEATURES = ["ctx_mkt_breadth20", "ctx_mkt_sectors_weak", "ctx_mkt_sectors_breakdown", "ctx_mkt_regime_votes"]
CONFIG: dict[str, Any] = {
    "unit": UNIT,
    "version": "spy-levels@2",           # @2: arm X from context-block@3 (prereg amendment 2026-12-15, before any run)
    "prereg": "research/level_scope_2026-12-09/08_ml_preregistration.md",
    "source": "Data/research/level_scope/event_table.parquet",
    "context_block": {"version": "context-block@3",
                      "file": "Data/research/context_block/context_block_v3_market.parquet"},
    "data_end": "2026-06-01",
    "labels": {"held": {"column": "held", "outcome": "usd_net"}},
    "cost_per_share": 0.02,
    "model": {"objective": "binary:logistic", "tree_method": "hist", "learning_rate": 0.03, "max_depth": 4,
              "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8},
    "n_trees": 400,
    "seeds": {"R": 61, "F": 62, "T": 63},
    "folds": {"starts": ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01", "2025-01-01", "2025-04-01",
                         "2025-07-01", "2025-10-01", "2026-01-01"], "end": "2026-06-01", "embargo_sessions": 2},
    "selection_end": "2026-01-01",
    "policy": {"take_quantile": 0.80, "floor_usd": 0.03},
    "leak_screen": {"threshold": 0.30, "allow": ["entry_off", "rw_hold"]},
    "bootstrap": {"B": 2000, "B_auc": 1000, "seed": 7},
    "arms": {"base": [], "X": MARKET_FEATURES},
}


# ------------------------------------------------------------------------------------------------ export (local)
def export_bundle(repo: Path, out_dir: Path, cfg: dict = CONFIG) -> dict:
    from signals.group_state.feature_block import join_market_block

    ev = pd.read_parquet(repo / cfg["source"])
    ev = ev[ev["held"] >= 0].reset_index(drop=True)
    day = pd.to_datetime(ev["day"])
    ev["timestamp"] = ((day + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize("America/New_York")
                       + pd.to_timedelta(ev["e"] + 1, unit="min")).dt.tz_convert("UTC")
    ev = ev[ev["timestamp"] < pd.Timestamp(cfg["data_end"], tz="UTC")].reset_index(drop=True)
    ev["day"] = day.dt.strftime("%Y-%m-%d")
    ev["usd_net"] = ev["pnl_exec_atr"] * ev["atr"] - cfg["cost_per_share"]
    for k in KINDS:
        ev[f"kind_{k}"] = (ev["kind"] == k).astype(np.int8)
    block = pd.read_parquet(repo / cfg["context_block"]["file"])
    joined = join_market_block(ev[["timestamp"]], block)
    for c in MARKET_FEATURES:
        ev[c] = joined[c].to_numpy(np.float32)
    keep = ["day", "timestamp", "real", "copy", "held", "usd_net"] + BASE_FEATURES + MARKET_FEATURES
    out_dir.mkdir(parents=True, exist_ok=True)
    ev[keep].to_parquet(out_dir / "events.parquet", index=False)
    meta = {"unit": UNIT, "config_hash": config_hash(cfg), "rows": int(len(ev)), "rows_real": int(ev["real"].sum()),
            "sessions": int(ev["day"].nunique()), "features": BASE_FEATURES, "arm_X": MARKET_FEATURES,
            "span": [ev["timestamp"].min().isoformat(), ev["timestamp"].max().isoformat()],
            "arm_X_coverage": {c: float(ev[c].notna().mean()) for c in MARKET_FEATURES},
            "hold_rate": {"real": float(ev.loc[ev.real, "held"].mean()), "fake": float(ev.loc[~ev.real, "held"].mean())}}
    write_json(out_dir / "bundle_manifest.json", meta)
    return meta


# ------------------------------------------------------------------------------------------------ helpers
def _fit(X: np.ndarray, y: np.ndarray, cfg: dict, n_trees: int, seed: int, device: str):
    import xgboost as xgb

    m = xgb.XGBClassifier(**cfg["model"], n_estimators=n_trees, random_state=seed, device=device, n_jobs=-1)
    m.fit(X, y)
    return m


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC (ties averaged)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def thresholds(oof: pd.DataFrame, q: float) -> dict[int, float]:
    """Per fold k: the q-quantile of this model's out-of-fold predictions on folds < k (none for the first)."""
    out = {}
    for k in sorted(oof["fold"].unique()):
        prev = oof.loc[oof["fold"] < k, "pred"]
        if len(prev):
            out[int(k)] = float(prev.quantile(q))
    return out


def select(oof: pd.DataFrame, q: float) -> pd.DataFrame:
    th = thresholds(oof, q)
    t = oof["fold"].map(th)
    return oof[t.notna() & (oof["pred"] >= t)]


def _str_keys(d: dict) -> dict:
    return {str(k): {kk: (int(vv) if isinstance(vv, (np.integer,)) else vv) for kk, vv in v.items()} for k, v in d.items()}


def _session_rows(df: pd.DataFrame, days: np.ndarray) -> list[np.ndarray]:
    idx = df.groupby("day").indices
    return [idx.get(d, np.empty(0, int)) for d in days]


def boot_mean(df: pd.DataFrame, col: str, B: int, rng: np.random.Generator) -> dict:
    """Mean of `col` over rows, CI from resampling sessions (sum/count per session)."""
    if df.empty:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "sessions": 0}
    g = df.groupby("day")[col].agg(["sum", "size"])
    idx = rng.integers(0, len(g), (B, len(g)))
    bs = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
    return {"mean": float(df[col].mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n": int(len(df)), "sessions": int(len(g))}


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, col: str, B: int, rng: np.random.Generator) -> dict:
    """mean(a) - mean(b), sessions resampled jointly (a session absent from one side contributes nothing there)."""
    days = np.array(sorted(set(a["day"]) | set(b["day"])))
    ga = a.groupby("day")[col].agg(["sum", "size"]).reindex(days).fillna(0)
    gb = b.groupby("day")[col].agg(["sum", "size"]).reindex(days).fillna(0)
    idx = rng.integers(0, len(days), (B, len(days)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (ga["sum"].to_numpy()[idx].sum(1) / ga["size"].to_numpy()[idx].sum(1)
              - gb["sum"].to_numpy()[idx].sum(1) / gb["size"].to_numpy()[idx].sum(1))
    return {"diff": float(a[col].mean() - b[col].mean()), "lo": float(np.nanpercentile(bs, 2.5)),
            "hi": float(np.nanpercentile(bs, 97.5))}


def boot_auc_diff(r: pd.DataFrame, t: pd.DataFrame, B: int, rng: np.random.Generator) -> dict:
    """AUC(R) - AUC(T) on the same real test rows, sessions resampled."""
    m = r[["day", "held", "pred"]].reset_index(drop=True).assign(pred_t=t["pred"].to_numpy())
    days = np.array(sorted(m["day"].unique()))
    rows = _session_rows(m, days)
    y, pr, pt = m["held"].to_numpy(), m["pred"].to_numpy(), m["pred_t"].to_numpy()
    out = []
    for _ in range(B):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(days), len(days))])
        out.append(auc(y[i], pr[i]) - auc(y[i], pt[i]))
    return {"auc_R": auc(y, pr), "auc_T": auc(y, pt), "diff": auc(y, pr) - auc(y, pt),
            "lo": float(np.nanpercentile(out, 2.5)), "hi": float(np.nanpercentile(out, 97.5))}


def verdict(p2: dict, p3: dict, hold_p2: float, floor: float) -> str:
    if p2["lo"] > 0 and p3["lo"] > 0 and hold_p2 > 0:
        return "Works: levels plus context"
    if p2["lo"] > 0 and p3["lo"] <= 0 <= p3["hi"]:
        return "Works as context only (any line), not a level edge"
    if p2["hi"] < floor:
        return "Doesn't work"
    return "Can't tell yet"


# ------------------------------------------------------------------------------------------------ run (Colab)
def run(bundle_dir: Path, out_dir: Path, *, device: str = "cpu", hp_search: bool = False, n_examples: int | None = None,
        max_folds: int | None = None, n_trees_override: int | None = None, log=print, cfg: dict = CONFIG) -> dict:
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    meta = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    if meta["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"bundle config {meta['config_hash']} != unit config {config_hash(cfg)}; re-export the kit")
    if hp_search:
        log(f"{UNIT}: HP_SEARCH ignored (pre-registered fixed recipe)")
    ev = pd.read_parquet(bundle_dir / "events.parquet")
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True)
    banned = NEVER & set(BASE_FEATURES + MARKET_FEATURES)
    if banned:
        raise RuntimeError(f"banned columns in the feature list: {sorted(banned)}")
    sessions = ev["day"].to_numpy()
    folds = walk_forward_folds(ev["timestamp"], sessions, cfg["folds"]["starts"], cfg["folds"]["end"],
                               cfg["folds"]["embargo_sessions"])
    if max_folds:
        folds = folds[:max_folds]
    real = ev["real"].to_numpy(bool)
    y = ev["held"].to_numpy(int)
    n_trees = n_trees_override or cfg["n_trees"]
    out_dir.mkdir(parents=True, exist_ok=True)

    screen = leak_screen(ev.loc[real, BASE_FEATURES + MARKET_FEATURES], ev.loc[real, "held"].astype(float),
                         threshold=cfg["leak_screen"]["threshold"])
    stop = [r for r in screen["leaks"] if r["feature"] not in cfg["leak_screen"]["allow"]]
    write_json(out_dir / "leak_screen.json", screen)
    if stop:
        raise RuntimeError(f"leak screen stopped the unit: {stop}")
    log(f"{UNIT}: {len(ev)} events ({real.sum()} real), {ev['day'].nunique()} sessions, {len(folds)} folds; "
        f"leak screen ok (allowed: {[r['feature'] for r in screen['leaks']]})")

    store = FoldStore(out_dir / "checkpoints", stamp={"config_hash": config_hash(cfg), "n_trees_override": n_trees_override})
    sel_end = pd.Timestamp(cfg["selection_end"], tz="UTC")
    importances = {}
    for arm, extra in cfg["arms"].items():
        feats = BASE_FEATURES + list(extra)
        X = ev[feats].to_numpy(np.float32)
        for fold in folds:
            for name, rows, seed, shuffled in (("R", real, cfg["seeds"]["R"], False), ("F", ~real, cfg["seeds"]["F"], False),
                                               ("T", real, cfg["seeds"]["T"], True)):
                key = f"{arm}_{name}"
                if store.has(key, fold.k):
                    continue
                tr, te = fold.train & rows, fold.test & rows
                y_tr = shuffle_within(y[tr], sessions[tr], seed=seed + fold.k) if shuffled else y[tr]
                model = _fit(X[tr], y_tr, cfg, n_trees, seed + fold.k, device)
                p = model.predict_proba(X[te])[:, 1]
                store.save(key, fold.k, pd.DataFrame({"day": sessions[te], "timestamp": ev.loc[te, "timestamp"].to_numpy(),
                                                      "held": y[te], "usd_net": ev.loc[te, "usd_net"].to_numpy(),
                                                      "pred": p, "fold": fold.k,
                                                      "dev": bool(fold.test_start < sel_end)}))
                if name == "R":                       # the last R fold trained in this session
                    importances[arm] = dict(sorted(zip(feats, model.feature_importances_.astype(float)),
                                                   key=lambda kv: -kv[1]))
                log(f"  {arm} {name} fold {fold.k} ({fold.test_start:%Y-%m}): train {tr.sum()}, test {te.sum()}")

    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    B, q, floor = cfg["bootstrap"]["B"], cfg["policy"]["take_quantile"], cfg["policy"]["floor_usd"]
    results: dict[str, Any] = {"unit": UNIT, "config_hash": config_hash(cfg), "version": cfg["version"],
                               "prereg": cfg["prereg"], "device": device,
                               "smoke": {"max_folds": max_folds, "n_trees_override": n_trees_override},
                               "rows": meta["rows"], "sessions": meta["sessions"], "arms": {}}
    for arm in cfg["arms"]:
        oof = {m: store.load_all(f"{arm}_{m}") for m in ("R", "F", "T")}
        if oof["R"].empty:
            continue
        for m in oof:
            oof[m] = oof[m].sort_values(["fold", "timestamp", "pred"], kind="stable").reset_index(drop=True)
        # R and T score the same real test rows in the same order (same fold masks); check it before pairing them
        r_rows = store.load_all(f"{arm}_R").reset_index(drop=True)
        t_rows = store.load_all(f"{arm}_T").reset_index(drop=True)
        if len(r_rows) != len(t_rows) or not (r_rows[["day", "timestamp", "held"]].equals(t_rows[["day", "timestamp", "held"]])):
            raise RuntimeError(f"{arm}: R and twin checkpoints do not cover the same rows; delete the checkpoints")
        sel = {m: select(oof[m], q) for m in oof}
        res: dict[str, Any] = {}
        for part, flag in (("development", True), ("holdout", False)):
            d = {m: s[s["dev"] == flag] for m, s in sel.items()}
            rr, tt = r_rows[r_rows["dev"] == flag], t_rows[t_rows["dev"] == flag]
            if rr.empty:
                continue
            base_all = boot_mean(oof["R"][oof["R"]["dev"] == flag], "usd_net", B, rng)
            p1 = boot_auc_diff(rr, tt, cfg["bootstrap"]["B_auc"], rng)
            p2 = boot_mean(d["R"], "usd_net", B, rng)
            p3 = boot_diff(d["R"], d["F"], "usd_net", B, rng)
            ff = oof["F"][oof["F"]["dev"] == flag]
            res[part] = {"P1_auc": p1, "P2_R_selected_usd": p2, "P3_R_minus_F_usd": p3,
                         "F_selected_usd": boot_mean(d["F"], "usd_net", B, rng),
                         "T_selected_usd": boot_mean(d["T"], "usd_net", B, rng),
                         "all_real_events_usd": base_all, "auc_F": auc(ff["held"], ff["pred"]),
                         "R_selected_hold": float(d["R"]["held"].mean()) if len(d["R"]) else np.nan,
                         "R_selected_by_year": _str_keys(d["R"].assign(yr=d["R"]["day"].str[:4]).groupby("yr")["usd_net"]
                                                         .agg(["mean", "size"]).round(4).to_dict("index")),
                         "calibration_R": _str_keys(oof["R"][oof["R"]["dev"] == flag].assign(
                             dec=lambda x: pd.qcut(x["pred"], 10, labels=False, duplicates="drop"))
                             .groupby("dec").agg(pred=("pred", "mean"), held=("held", "mean"), n=("held", "size"))
                             .round(4).to_dict("index"))}
        res["importance_R_last_fold"] = dict(list(importances.get(arm, {}).items())[:20])
        results["arms"][arm] = res
    dev = {a: r["development"]["P2_R_selected_usd"]["mean"] for a, r in results["arms"].items() if "development" in r}
    if dev:
        chosen = max(dev, key=dev.get)
        r = results["arms"][chosen]
        hold_p2 = r.get("holdout", {}).get("P2_R_selected_usd", {}).get("mean", np.nan)
        results["chosen_arm"] = chosen
        results["verdict"] = verdict(r["development"]["P2_R_selected_usd"], r["development"]["P3_R_minus_F_usd"],
                                     hold_p2, floor)
    results["headline"] = headline(results)
    write_json(out_dir / "results.json", results)
    log(pd.DataFrame(results["headline"]).to_string(index=False))
    log(f"{UNIT}: verdict ({results.get('chosen_arm')} arm): {results.get('verdict')}")
    return results


def headline(results: dict) -> list[dict]:
    rows = []
    for arm, r in results["arms"].items():
        for part in ("development", "holdout"):
            if part not in r:
                continue
            x = r[part]
            rows.append({"arm": arm, "part": part, "auc_R": x["P1_auc"]["auc_R"], "auc_twin": x["P1_auc"]["auc_T"],
                         "auc_fake_model": x["auc_F"],
                         "R picks $/sh": x["P2_R_selected_usd"]["mean"], "lo": x["P2_R_selected_usd"]["lo"],
                         "hi": x["P2_R_selected_usd"]["hi"], "n picks": x["P2_R_selected_usd"]["n"],
                         "R minus F $/sh": x["P3_R_minus_F_usd"]["diff"], "R-F lo": x["P3_R_minus_F_usd"]["lo"],
                         "R-F hi": x["P3_R_minus_F_usd"]["hi"], "twin picks $/sh": x["T_selected_usd"]["mean"],
                         "fade all real $/sh": x["all_real_events_usd"]["mean"]})
    return rows
