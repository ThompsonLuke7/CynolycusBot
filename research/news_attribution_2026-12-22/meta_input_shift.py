"""How much does issuer-subject filtering move the live Meta Ranker's news inputs and picks?

Read-only against live artifacts: writes only to OUT_DIR (scratch) and to this folder's
meta_input_shift.json. Never touches news_catalyst_signal.parquet or the Meta matrix.

Arms (same per-record cache, same aggregation code; only the record membership differs):
  unfiltered - every (record_id, ticker) in news_records (the pre-policy definition)
  filtered   - only issuer/structured pairs (signals.news.subject, current VERSION)

Then the last N decision timestamps of meta_ranker_matrix.parquet get their 16 news_*
columns re-joined from each arm exactly as build_meta_ranker_matrix does (as-of prior UTC
day, backward, per ticker), are scored by the live boosters (score_frame, combo rank),
and compared per timestamp: top-10 / top-20 overlap and Spearman rank correlation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import signals.meta_context.build_news_signal as bns  # noqa: E402
from signals.meta_context.build_meta_ranker_matrix import NEWS_CATALYST_COLS, _asof_prior_day_ticker  # noqa: E402
from signals.meta_context.meta_ranker.score import score_frame  # noqa: E402
from signals.news.subject import VERSION  # noqa: E402

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/news_shift")
N_TIMESTAMPS = 60
HERE = Path(__file__).resolve().parent
RECORDS = Path(bns.NEWS_RECORDS_PATH)
PER_RECORD = REPO / bns.PER_RECORD_PATH
LIVE_SIGNAL = REPO / bns.OUTPUT_PATH
MATRIX = REPO / "signals/meta_context/meta_ranker/meta_ranker_matrix.parquet"


def build_arms() -> dict[str, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cached = [OUT_DIR / "filtered.parquet", OUT_DIR / "unfiltered.parquet"]
    if all(c.exists() and c.stat().st_mtime > PER_RECORD.stat().st_mtime for c in cached):
        return {"filtered": pd.read_parquet(cached[0]), "unfiltered": pd.read_parquet(cached[1]),
                "live": pd.read_parquet(LIVE_SIGNAL)}
    per_record = pd.read_parquet(PER_RECORD)
    filtered = bns._aggregate_from_per_record_df(per_record.copy(), OUT_DIR / "filtered.parquet", RECORDS)
    real = bns.eligible_record_keys
    try:
        def _all(path, *, tickers=None):
            df = pd.read_parquet(path, columns=["record_id", "ticker"])
            return set(zip(df["record_id"].astype(str), df["ticker"].astype(str).str.upper()))
        bns.eligible_record_keys = _all
        unfiltered = bns._aggregate_from_per_record_df(per_record.copy(), OUT_DIR / "unfiltered.parquet", RECORDS)
    finally:
        bns.eligible_record_keys = real
    return {"unfiltered": unfiltered, "filtered": filtered, "live": pd.read_parquet(LIVE_SIGNAL)}


def signal_stats(arms: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, df in arms.items():
        ts = pd.to_datetime(df["timestamp"], utc=True)
        for label, days in (("all", None), ("last_30d", 30), ("last_90d", 90)):
            sub = df if days is None else df[ts >= ts.max() - pd.Timedelta(days=days)]
            out.setdefault(name, {})[label] = {
                "ticker_days": int(len(sub)),
                "records": int(sub["news_catalyst_count"].sum()),
                "tickers": int(sub["ticker"].nunique()),
                "max_date": str(ts.max().date()),
            }
    key = ["ticker", "timestamp"]
    u = arms["unfiltered"].set_index(key)
    f = arms["filtered"].set_index(key)
    live = arms["live"].set_index(key)
    both = u.index.intersection(f.index)
    out["ticker_days_losing_all_news_share"] = float(1 - len(both) / len(u))
    out["records_kept_share"] = float(f["news_catalyst_count"].sum() / u["news_catalyst_count"].sum())
    common = u.index.intersection(live.index)
    out["unfiltered_vs_live_parity"] = {
        "unfiltered_rows": int(len(u)), "live_rows": int(len(live)), "common_rows": int(len(common)),
        "count_equal_share": float((u.loc[common, "news_catalyst_count"] == live.loc[common, "news_catalyst_count"]).mean()),
        "score_max_abs_diff": float((u.loc[common, "news_catalyst_score"] - live.loc[common, "news_catalyst_score"]).abs().max()),
    }
    out["on_kept_days_score_corr"] = float(u.loc[both, "news_catalyst_score"].corr(f.loc[both, "news_catalyst_score"]))
    return out


def rejoin(spine: pd.DataFrame, signal: pd.DataFrame) -> pd.DataFrame:
    ncs = signal.copy()
    ncs["date"] = pd.to_datetime(ncs["timestamp"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    cols = [c for c in NEWS_CATALYST_COLS if c in ncs.columns]
    base = spine.drop(columns=[c for c in NEWS_CATALYST_COLS if c in spine.columns])
    return _asof_prior_day_ticker(base, ncs.sort_values(["ticker", "date"])[["ticker", "date"] + cols])


def pick_shift(arms: dict[str, pd.DataFrame]) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # timestamp is stored as a pandas index column; read through pyarrow.
    stamps = pc.unique(pq.read_table(MATRIX, columns=["timestamp"])["timestamp"]).to_pylist()
    last = sorted(stamps)[-N_TIMESTAMPS:]
    table = pq.read_table(MATRIX, filters=[("timestamp", ">=", last[0])])
    spine = table.to_pandas().reset_index()
    spine = spine[spine["timestamp"].isin(pd.to_datetime(last, utc=True))].reset_index(drop=True)
    spine["date"] = pd.to_datetime(spine["date"]).dt.normalize()
    scored = {}
    for name in ("unfiltered", "filtered"):
        frame = rejoin(spine, arms[name])
        scored[name] = score_frame(frame).set_index(["timestamp", "ticker"])
    stored = score_frame(spine).set_index(["timestamp", "ticker"])
    rows = []
    for ts, grp in scored["unfiltered"].groupby(level=0):
        u = grp["s_combo"].droplevel(0)
        f = scored["filtered"].loc[ts, "s_combo"]
        s = stored.loc[ts, "s_combo"]
        r = {"timestamp": str(ts), "n": int(len(u)), "spearman": float(u.rank().corr(f.rank()))}
        for k in (10, 20):
            top_u, top_f = set(u.nlargest(k).index), set(f.nlargest(k).index)
            r[f"top{k}_overlap"] = len(top_u & top_f) / k
            r[f"top{k}_overlap_stored_vs_unfiltered"] = len(set(s.nlargest(k).index) & top_u) / k
        rows.append(r)
    per = pd.DataFrame(rows)
    news_feat_nonnull = {
        name: float(scored[name]["news_catalyst_score"].notna().mean()) for name in scored
    }
    return {
        "timestamps": [str(last[0]), str(last[-1])], "n_timestamps": len(last),
        "candidates_per_timestamp_median": float(per["n"].median()),
        "news_feature_nonnull_share": news_feat_nonnull,
        "top10_overlap_mean": float(per["top10_overlap"].mean()),
        "top10_overlap_min": float(per["top10_overlap"].min()),
        "top20_overlap_mean": float(per["top20_overlap"].mean()),
        "spearman_median": float(per["spearman"].median()),
        "top10_overlap_stored_vs_unfiltered_mean": float(per["top10_overlap_stored_vs_unfiltered"].mean()),
    }


def main() -> None:
    arms = build_arms()
    result = {"subject_policy": VERSION, "signal": signal_stats(arms), "meta_picks": pick_shift(arms)}
    (HERE / "meta_input_shift.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
