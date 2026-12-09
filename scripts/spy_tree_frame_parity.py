"""Replay SPY decisions through the cached tree frame and hold it to the full rebuild.

The live SPY agent used to rebuild `build_tree_feature_frame_from_1m` over the whole
50,000-minute buffer on every decision; it now keeps an `IncrementalTreeFrame`. This replays
real sessions decision by decision exactly as the live loop would (a 50,000-minute buffer
that ends one minute into the forming 10-minute bar), updating the cache at every decision.
At a subset of decisions it also runs the full build on the same buffer and compares the
newest complete row: every feature the live setup models use, and the models' probabilities.

Expectations (what counts as a pass):
  * base (10-minute) features: equal at every decision;
  * a higher timeframe at a decision where the cache recomputed it: equal (the full build
    and the cache use the same bars);
  * a higher timeframe between its recomputes: the full build drifts as its buffer's first
    minute moves forward, on features that have not converged inside the buffer (1d, 4h).
    Reported as drift, not a failure: neither value is "right", the training matrix used
    years of history;
  * window-anchored levels (running sums, PVI, VHM_610, swing_leg_count): the cache carries
    them on from its first build's window, the full build re-anchors on every decision as its
    first minute moves. Reported separately ("anchored_worst_sd"), with the models'
    probabilities showing what they add up to;
  * excluded: TOS_STDEVALL (pandas-ta fits it over the whole series, forming bar included).

    PYTHONPATH=. .venv/bin/python scripts/spy_tree_frame_parity.py --out <dir> [--sessions 2026-12-04 2026-12-07]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core.API.Alpaca_API.inference.live_inference import (
    IncrementalTreeFrame,
    LiveIndependentMetaXGBAgent,
    _LiveMulticlassXGBArtifact,
    build_tree_feature_frame_from_1m,
    complete_rows_only,
)
from strategies.spy_intraday.Models.competition_ranker import CompetitionSwingRanker

TZ = "America/New_York"
RAW = Path("Data/raw/spy/spy_intraday_1min_runtime_rth_cache.parquet")
BASE = Path("Data/inference/spy/10min/debug_matrices_warmup/spy/live_meta_matrix_on_trace_ts.parquet")
COMPETITION = Path("Data/models/ga_xgboost/10min/competition_20260619")
SWING_SINGLE = Path("Data/models/ga_xgboost/10min/single/swing_support_single")
BUFFER_ROWS = 50_000  # UI.live_dashboard buffer_size
KW = dict(label_timeframe="10min", resample_label="left", resample_closed="left",
          tz=TZ, assume_tz="UTC", include_vix_features=True)
# Found 2026-12-08 (tree_tail experiment and core/tests/test_incremental_tree_frame.py).
ANCHORED = re.compile(r"^(?:OBV|OBVe_\d+|AD|NVI_\d+|PVI|PVIe_\d+|PVT|VHM_610|swing_leg_count)(?:__\w+)?$")
EXCLUDED = re.compile(r"^TOS_STDEVALL\w*(?:__\w+)?$")
TIMEFRAMES = ("30m", "1h", "4h", "1d")
TOL_SD = 1e-6


def timeframe(col: str) -> str:
    for tf in TIMEFRAMES:
        if col.endswith(f"__{tf}"):
            return tf
    return "10m"


def decision_cuts(minutes: pd.DataFrame, day: pd.Timestamp) -> list[pd.Timestamp]:
    """Newest minute at each decision: the first minute of the next bar, and the last minute."""
    local = minutes.index.tz_convert(TZ)
    session = local[local.normalize() == day]
    firsts = [ts for ts in session if ts.minute % 10 == 0 and ts > session[0] and ts.hour < 16]
    return firsts + ([session[-1]] if session[-1] not in firsts else [])


def setup_rows(tree: pd.DataFrame, base: pd.DataFrame, ts: pd.Timestamp, rows: int) -> pd.DataFrame:
    agent = object.__new__(LiveIndependentMetaXGBAgent)
    window = base.loc[base.index <= ts].tail(rows)
    return agent._build_setup_feature_frame(df_1m=pd.DataFrame(), base_frame=window, x_tree=tree)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sessions", nargs="*", default=None, help="sessions to replay (default: last two)")
    ap.add_argument("--compare-every", type=int, default=4, help="full build every Nth decision")
    ap.add_argument("--context-checks", type=int, default=2,
                    help="decisions at which new-row scoring is checked against scoring every row")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(RAW)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    minutes = raw.sort_values("timestamp").set_index("timestamp")
    days = pd.DatetimeIndex(minutes.index.tz_convert(TZ).normalize().unique())
    sessions = ([pd.Timestamp(s, tz=TZ) for s in args.sessions] if args.sessions else list(days[-2:]))
    prior = days[days < sessions[0]][-1]

    base = pd.read_parquet(BASE)
    competition = CompetitionSwingRanker(COMPETITION)
    single = _LiveMulticlassXGBArtifact(SWING_SINGLE)
    model_feats = set(competition.feature_columns) | set(single.feature_cols)

    def buffer(cut: pd.Timestamp) -> pd.DataFrame:
        return minutes.loc[minutes.index <= cut.tz_convert("UTC")].tail(BUFFER_ROWS).reset_index()

    cache = IncrementalTreeFrame(label_timeframe="10min", tz=TZ, include_vix_features=True)
    t0 = time.monotonic()
    cache.update(buffer(decision_cuts(minutes, prior)[-1]))
    init_s = time.monotonic() - t0

    records, diffs, update_s, context = [], [], [], []
    n = 0
    for day in sessions:
        cuts = decision_cuts(minutes, day)
        for i, cut in enumerate(cuts):
            buf = buffer(cut)
            before = dict(cache.htf_recomputes)
            t0 = time.monotonic()
            cached = cache.update(buf)
            update_s.append(time.monotonic() - t0)
            recomputed = [tf for tf in TIMEFRAMES if cache.htf_recomputes.get(tf, 0) != before.get(tf, 0)]
            n += 1
            if not (i == 0 or i % args.compare_every == 0 or {"4h", "1d"} & set(recomputed)):
                continue

            t0 = time.monotonic()
            full_all = build_tree_feature_frame_from_1m(buf, **KW)
            full_s = time.monotonic() - t0
            full = complete_rows_only(full_all, last_minute=buf["timestamp"].max().tz_convert(TZ), rule="10min")
            ts = full.index[-1]
            if cached.index[-1] != ts:
                raise SystemExit(f"newest row differs at {cut}: cache {cached.index[-1]} vs full {ts}")

            usable = [c for c in full.columns if c in model_feats and c in cached.columns and not EXCLUDED.match(c)]
            cols = [c for c in usable if not ANCHORED.match(c)]
            anchored = [c for c in usable if ANCHORED.match(c)]
            scale = full[cols].apply(pd.to_numeric, errors="coerce").std()
            a = pd.to_numeric(cached.loc[ts, cols], errors="coerce").astype(float)
            b = pd.to_numeric(full.loc[ts, cols], errors="coerce").astype(float)
            both_nan = a.isna() & b.isna()
            d = ((a - b).abs() / scale.where(scale > 0, np.maximum(1.0, b.abs()))).where(~both_nan, 0.0)
            d = d.fillna(np.inf)  # NaN on one side only
            an_a = pd.to_numeric(cached.loc[ts, anchored], errors="coerce").astype(float)
            an_b = pd.to_numeric(full.loc[ts, anchored], errors="coerce").astype(float)
            an_s = full[anchored].apply(pd.to_numeric, errors="coerce").std()
            an_d = ((an_a - an_b).abs() / an_s.where(an_s > 0, 1.0)).fillna(0.0)
            row = {"decision": str(cut.tz_convert(TZ)), "row": str(ts), "recomputed": recomputed,
                   "anchored_worst_sd": float(an_d.max()) if len(an_d) else 0.0,
                   "anchored_worst": str(an_d.idxmax()) if len(an_d) else "",
                   "update_s": round(update_s[-1], 2), "full_s": round(full_s, 1), "features": len(cols),
                   "missing_in_cache": sorted(set(full.columns) - set(cached.columns))[:10]}
            for tf in ("10m",) + TIMEFRAMES:
                tf_d = d[[c for c in cols if timeframe(c) == tf]]
                bad = tf_d[tf_d > TOL_SD]
                row[f"bad_{tf}"] = int(len(bad))
                row[f"worst_{tf}"] = float(tf_d.replace(np.inf, 1e9).max()) if len(tf_d) else 0.0
                diffs += [{"decision": row["decision"], "feature": f, "tf": tf, "diff_sd": float(v),
                           "recomputed_here": tf in recomputed} for f, v in bad.items()]

            p = {}
            for name, tree in (("cache", cached), ("full", full)):
                setup = setup_rows(tree, base, ts, rows=500)
                p[name] = (float(competition.predict_frame(setup)["long"].loc[ts]),
                           float(single.predict_frame(setup)["short"].loc[ts]))
            row["p_long_competition"] = p["cache"][0]
            row["dp_long_competition"] = p["cache"][0] - p["full"][0]
            row["p_short_swing_single"] = p["cache"][1]
            row["dp_short_swing_single"] = p["cache"][1] - p["full"][1]

            if len(context) < args.context_checks:
                whole = setup_rows(cached, base, ts, rows=len(base))
                every = competition.predict_frame(whole)["long"].loc[ts]
                tail = competition.predict_frame(whole.iloc[-(401):])["long"].loc[ts]
                context.append({"row": str(ts), "every_row": float(every), "last_401_rows": float(tail),
                                "diff": float(tail - every)})
            records.append(row)
            print(json.dumps({k: v for k, v in row.items() if not k.startswith("worst")}), flush=True)

    table = pd.DataFrame(records)
    summary = {
        "sessions": [str(s.date()) for s in sessions],
        "decisions_replayed": n,
        "decisions_compared": len(records),
        "cache_init_s": round(init_s, 1),
        "cache_update_s": {"median": round(float(np.median(update_s)), 2), "max": round(float(np.max(update_s)), 2)},
        "full_build_s_median": round(float(table["full_s"].median()), 1),
        "htf_recomputes": cache.htf_recomputes,
        "base_10m_mismatches": int(table["bad_10m"].sum()),
        "htf_mismatches_at_recompute": int(sum(
            1 for x in diffs if x["tf"] != "10m" and x["recomputed_here"])),
        "htf_drift_between_recomputes": {
            tf: {"decisions": int((table[f"bad_{tf}"] > 0).sum()),
                 "worst_sd": float(table[f"worst_{tf}"].max())} for tf in TIMEFRAMES},
        "anchored_worst_sd": float(table["anchored_worst_sd"].max()),
        "max_abs_dp_long_competition": float(table["dp_long_competition"].abs().max()),
        "max_abs_dp_short_swing_single": float(table["dp_short_swing_single"].abs().max()),
        "new_row_scoring_context": context,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    table.to_csv(args.out / "decisions.csv", index=False)
    pd.DataFrame(diffs).to_csv(args.out / "feature_diffs.csv", index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
