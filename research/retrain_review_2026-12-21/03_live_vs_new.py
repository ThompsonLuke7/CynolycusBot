"""Model vs model: today's live momentum / HTF boosters against this run's retrained models.

Same rows, same outcome, same top-10 replay, same costs. Only the score differs.

Live models (fit 2026-06-15 on the old 4H matrices 2020-09..2026-05/06, first 80% of days = fit, last 20% =
early-stopping validation, so they never trained on the holdout below, but it helped pick their tree count):
  momentum  strategies/momentum_expansion/models/expansion_v1/expansion_xgb.json (106 features)
  HTF       strategies/multi_ticker_swing_htf/models/htf_swing_xgb.json (108 features)
Each is scored on its OWN training matrix (old 4H bars, its own feature code), so no feature is rebuilt.

Join to the retrain's out-of-fold rows (1h clock, PIT universe) on (ticker, session, decision slot):
  old 4H bar starting 10:00 ET (closes 14:00 ET)       -> new 14:00 ET decision
  old 4H bar starting 14:00 ET (the session's last bar) -> new 16:00 ET decision (fills at the next open)
Both live inputs are known before the matched entry price, so the join adds no look-ahead.

Window: the retrain's holdout, 2025-07-01 .. 2026-05-15 (never used for any choice in the retrain).
Rows: only (ticker, session, slot) present in both (the old matrix is today's 1,081 names, survivor-shaped).

    PYTHONPATH=. .venv/bin/python -I research/retrain_review_2026-12-21/03_live_vs_new.py
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from common import OUT, REPO, RUNS, IC_HURDLE, et_clock, load_oof, per_time_ic, unit_config, week_block_ci
from strategies.model_training.retrain import xsec

HOLDOUT_START = "2025-07-01"
LIVE = {
    "momentum_L2_20": dict(
        matrix="strategies/momentum_expansion/data/processed/training_matrix_4h.parquet",
        booster="strategies/momentum_expansion/models/expansion_v1/expansion_xgb.json",
        manifest="strategies/momentum_expansion/models/expansion_v1/feature_manifest.json"),
    "htf_PIV": dict(
        matrix="strategies/multi_ticker_swing_htf/data/processed/training_matrix_4h.parquet",
        booster="strategies/multi_ticker_swing_htf/models/htf_swing_xgb.json",
        manifest="strategies/multi_ticker_swing_htf/models/feature_manifest.json"),
}


def live_scores(spec: dict) -> pd.DataFrame:
    booster = xgb.Booster()
    booster.load_model(str(REPO / spec["booster"]))
    # live scoring (inference/ranker.py, inference/scorer.py) feeds the manifest's column order
    cols = json.loads((REPO / spec["manifest"]).read_text())["feature_columns"]
    if booster.num_features() != len(cols):
        raise RuntimeError(f"{spec['booster']} expects {booster.num_features()} features, manifest has {len(cols)}")
    pf = pq.ParquetFile(REPO / spec["matrix"])
    missing = [c for c in cols if c not in pf.schema_arrow.names]
    if missing:
        raise KeyError(f"{spec['matrix']} lacks live features {missing}")
    df = pq.read_table(REPO / spec["matrix"], columns=cols + ["timestamp", "ticker"],
                       filters=[("timestamp", ">=", pd.Timestamp(HOLDOUT_START, tz="UTC"))]).to_pandas()
    df = df.reset_index() if "timestamp" not in df.columns else df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    score = booster.predict(xgb.DMatrix(df[cols].astype(np.float32).to_numpy(), missing=np.nan, feature_names=cols))
    # old 4H buckets start 10:00 / 14:00 ET (DST-aware); an illiquid name's bucket is stamped at its first
    # print, so 10:00-13:59 ET = the bar closing 14:00 ET, 14:00-16:59 ET = the session's last bar
    hour = df["timestamp"].dt.tz_convert("America/New_York").dt.hour
    if not hour.between(10, 16).all():
        raise RuntimeError(f"unexpected old 4H bar starts (ET hours) {sorted(hour.unique())}")
    out = pd.DataFrame({"entity": df["ticker"].astype(str),
                        "session": df["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d"),
                        "slot": np.where(hour < 14, "14:00", "16:00"), "live": score})
    dup = out.duplicated(["entity", "session", "slot"]).sum()
    if dup:
        raise RuntimeError(f"{dup} duplicate (ticker, session, slot) rows in {spec['matrix']}")
    return out


def compare(variant: str, cfg: dict, closes: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    lab = cfg["labels"][variant]
    outcome, report_label, exit_col = lab["outcome"], lab["report_label"], lab["exit_col"]
    cols = ["timestamp", "entity", "session", "can_enter", "entry_px", "entry_session", exit_col, outcome,
            report_label, "score", "control"]
    new = load_oof("momentum_htf_1h", variant, cols, start=HOLDOUT_START)
    newx = load_oof("momentum_htf_1h", variant + "__X", ["timestamp", "entity", "score"], start=HOLDOUT_START)
    new = new.merge(newx.rename(columns={"score": "score_X"}), on=["timestamp", "entity"], how="left")
    new["slot"] = et_clock(new["timestamp"])
    new = new[new["slot"].isin(["14:00", "16:00"])].copy()
    live = live_scores(LIVE[variant])
    m = new.merge(live, on=["entity", "session", "slot"], how="inner")
    cover = {"new_rows_every_4h": int(len(new)), "live_rows": int(len(live)), "matched_rows": int(len(m)),
             "matched_share_of_new": float(len(m) / max(len(new), 1)),
             "matched_names": int(m["entity"].nunique()), "decisions": int(m["timestamp"].nunique())}
    rows = []
    ics = {}
    for name, col in (("live (today)", "live"), ("new base", "score"), ("new X arm", "score_X"),
                      ("new twin", "control")):
        ic = per_time_ic(m, col, report_label)
        ics[name] = ic
        pol = xsec.policy_results(m.rename(columns={}), col, outcome, closes,
                                  {**cfg, "selection_end": HOLDOUT_START}, exit_col=exit_col)["holdout"]
        rows.append({"variant": variant, "score": name, "ic_mean": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic)),
                     "ic_hurdle_x2": 2 * IC_HURDLE[variant], **{f"replay_{k}": v for k, v in pol.items()}, **cover})
    # plain 12-1 momentum on the same rows (the ship rule's baseline), and the daily replay gaps with CIs
    sc = importlib.import_module("01_scorecard")
    m = m.merge(sc.momentum_12_1(closes), on=["entity", "session"], how="left")
    cfg_h = {**cfg, "selection_end": HOLDOUT_START}
    daily = {c: sc.replay_daily(m, c, outcome, closes, cfg_h, exit_col, 1) for c in ("live", "score", "mom_12_1")}
    pol = xsec.summarize(daily["mom_12_1"].attrs["trades"], daily["mom_12_1"])
    rows.append({"variant": variant, "score": "plain 12-1 momentum", "ic_mean": per_time_ic(m, "mom_12_1", report_label).mean(),
                 "ic_hurdle_x2": 2 * IC_HURDLE[variant], **{f"replay_{k}": v for k, v in pol.items()}, **cover})
    for a, b in (("score", "live"), ("score", "mom_12_1"), ("live", "mom_12_1")):
        g = daily[a] - daily[b]
        g.index = pd.to_datetime(g.index).tz_localize("America/New_York")
        glo, ghi = week_block_ci(g)
        for r in rows:
            r[f"daily_gap_{a}_minus_{b}_bp"] = float(g.mean() * 1e4)
            r[f"daily_gap_{a}_minus_{b}_lo_bp"], r[f"daily_gap_{a}_minus_{b}_hi_bp"] = glo * 1e4, ghi * 1e4
    pd.DataFrame(daily).to_parquet(OUT / f"daily_live_vs_new_{variant}.parquet")
    ics["plain 12-1 momentum"] = per_time_ic(m, "mom_12_1", report_label)
    for a, b in (("new base", "plain 12-1 momentum"), ("live (today)", "plain 12-1 momentum")):
        g = (ics[a] - ics[b]).dropna()
        glo, ghi = week_block_ci(g)
        tag = "new" if a == "new base" else "live"
        for r in rows:
            r[f"ic_gap_{tag}_minus_mom12_1"], r[f"ic_gap_{tag}_minus_mom12_1_lo"], r[f"ic_gap_{tag}_minus_mom12_1_hi"] = \
                float(g.mean()), glo, ghi
    rows[-1]["ic_t"] = float(ics["plain 12-1 momentum"].mean() / ics["plain 12-1 momentum"].std()
                             * np.sqrt(len(ics["plain 12-1 momentum"])))
    d = (ics["new base"] - ics["live (today)"]).dropna()
    lo, hi = week_block_ci(d)
    for r in rows:
        r["new_minus_live_ic"] = float(d.mean())
        r["new_minus_live_ic_lo"], r["new_minus_live_ic_hi"] = lo, hi
    # everything the replay could have picked: equal weight of all enterable names (the "no skill" floor)
    base = m[m["can_enter"].astype(bool)].groupby("timestamp")[outcome].mean().mean()
    for r in rows:
        r["all_names_mean_gross_pct"] = float(base * 100)
    # how much the two models agree on what to buy
    top = {}
    for col in ("live", "score"):
        t = m[m["can_enter"].astype(bool)].sort_values(["timestamp", col], ascending=[True, False])
        top[col] = set(map(tuple, t.groupby("timestamp").head(10)[["timestamp", "entity"]].to_numpy()))
    overlap = len(top["live"] & top["score"]) / max(len(top["live"]), 1)
    rank_corr = per_time_ic(m, "live", "score").mean()
    for r in rows:
        r["top10_overlap_live_vs_new"] = overlap
        r["score_rank_corr_live_vs_new"] = float(rank_corr)
    return rows, m


def main() -> None:
    cfg = unit_config("momentum_htf_1h")
    closes = pd.read_parquet(REPO / cfg["source"] / cfg["closes_file"])
    all_rows = []
    for variant in LIVE:
        rows, _ = compare(variant, cfg, closes)
        all_rows += rows
        print(pd.DataFrame(rows)[["variant", "score", "ic_mean", "ic_t", "replay_trades", "replay_mean_net_pct",
                                  "replay_win_rate", "replay_total_return_pct", "replay_daily_sharpe",
                                  "replay_max_drawdown_pct"]].round(4).to_string(index=False))
        r0 = rows[0]
        print(f"  matched {r0['matched_rows']:,} rows ({r0['matched_share_of_new']:.0%} of new every-4h rows), "
              f"{r0['matched_names']} names; new-live IC {r0['new_minus_live_ic']:+.4f} "
              f"[{r0['new_minus_live_ic_lo']:+.4f}, {r0['new_minus_live_ic_hi']:+.4f}]; "
              f"top-10 overlap {r0['top10_overlap_live_vs_new']:.0%}; score rank corr {r0['score_rank_corr_live_vs_new']:+.3f}; "
              f"all-names mean gross {r0['all_names_mean_gross_pct']:+.2f}%")
        print(f"  IC gap new-12_1 {r0['ic_gap_new_minus_mom12_1']:+.4f} [{r0['ic_gap_new_minus_mom12_1_lo']:+.4f}, "
              f"{r0['ic_gap_new_minus_mom12_1_hi']:+.4f}]; live-12_1 {r0['ic_gap_live_minus_mom12_1']:+.4f} "
              f"[{r0['ic_gap_live_minus_mom12_1_lo']:+.4f}, {r0['ic_gap_live_minus_mom12_1_hi']:+.4f}]")
        print("  daily replay gaps (bp/day, week-block 95% CI): " + "; ".join(
            f"{k[10:-3]} {r0[k]:+.1f} [{r0[k[:-3] + '_lo_bp']:+.1f}, {r0[k[:-3] + '_hi_bp']:+.1f}]"
            for k in r0 if k.startswith("daily_gap_") and k.endswith("_bp") and not k.endswith(("_lo_bp", "_hi_bp"))))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(all_rows).to_csv(OUT / "live_vs_new_momentum_htf.csv", index=False)
    print("wrote", OUT / "live_vs_new_momentum_htf.csv")


if __name__ == "__main__":
    main()
