"""Does the live Meta Ranker rank better or worse with issuer-filtered news features?

Window 2026-05-15..2026-09-11 (labels end by ~09-30): after the live bundles' training data (to 2026-05-14) and
before the sealed Oct-Nov 2026 test. Both arms re-join news from the current files
(as-of prior UTC day, like build_meta_ranker_matrix), so late-arriving news affects them
equally; only record membership differs. Run meta_input_shift.py first (it caches the arms).

Per decision timestamp: Spearman IC of the live combo score vs each forward label, and the
mean forward close return of the top 10. Differences are paired by timestamp; the interval
is a block bootstrap by trading day (consecutive 4H bars share forward windows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from meta_input_shift import MATRIX, rejoin  # noqa: E402
from signals.meta_context.meta_ranker.score import score_frame  # noqa: E402

ARMS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/news_shift")
# END leaves the 25-bar (~12.5 session) forward window inside September: no sealed Oct prices.
START, END = pd.Timestamp("2026-05-15", tz="UTC"), pd.Timestamp("2026-09-11 23:59", tz="UTC")
LABELS = ["fwd_close_return", "fwd_max_return", "trade_quality"]


def forward_labels(spine: pd.DataFrame) -> pd.DataFrame:
    """The matrix carries labels only to 2026-05 (momentum OOF end). Rebuild the same
    momentum expansion labels (25 4H bars forward, SPY benchmark) from the 4H cache with
    the project function, and trade_quality with build_meta_ranker_matrix's weights."""
    from signals.meta_context.build_meta_ranker_matrix import TRADE_QUALITY_WEIGHTS as w
    from strategies.momentum_expansion.data.load_bars import load_4h
    from strategies.momentum_expansion.labels.expansion_labels import build_ticker_labels_4h

    bench = load_4h("SPY")
    frames = []
    for ticker in sorted(spine["ticker"].unique()):
        try:
            lab = build_ticker_labels_4h(ticker=ticker, df_4h=load_4h(ticker), df_bench_4h=bench)
        except FileNotFoundError:
            continue
        if lab is None:
            continue
        lab.index.name = "timestamp"
        frames.append(lab.reset_index().assign(ticker=ticker))
    labels = pd.concat(frames, ignore_index=True)
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], utc=True)
    giveback = (labels["fwd_max_return"] - labels["fwd_close_return"]).clip(lower=0.0)
    labels["trade_quality"] = (w["alpha"] * labels["fwd_max_alpha"] + w["persist"] * labels["trend_persistence"].fillna(0.0)
                               - w["mae"] * labels["fwd_max_drawdown"] - w["vol"] * giveback)
    labels = labels[["timestamp", "ticker", *LABELS]]
    base = spine.drop(columns=[c for c in labels.columns if c in spine.columns and c not in ("timestamp", "ticker")])
    return base.merge(labels, on=["timestamp", "ticker"], how="left")


def main() -> None:
    table = pq.read_table(MATRIX, filters=[("timestamp", ">=", START.to_pydatetime()),
                                           ("timestamp", "<=", END.to_pydatetime())])
    spine = table.to_pandas().reset_index()
    spine["date"] = pd.to_datetime(spine["date"]).dt.normalize()
    # Full decision cross-sections only: the matrix also holds stray off-clock rows
    # (11:00-16:00 ET, 1-6 tickers each) that are not ranking decisions.
    sizes = spine.groupby("timestamp")["ticker"].transform("size")
    spine = spine[sizes >= 500].reset_index(drop=True)
    spine = forward_labels(spine)
    label_coverage = float(spine["fwd_close_return"].notna().mean())
    print(f"label coverage {label_coverage:.1%} of {len(spine):,} rows")
    per = {}
    for arm in ("unfiltered", "filtered"):
        scored = score_frame(rejoin(spine, pd.read_parquet(ARMS / f"{arm}.parquet")))
        rows = []
        for ts, g in scored.groupby("timestamp"):
            g = g.dropna(subset=["s_combo"])
            r = {"timestamp": ts, "n": len(g)}
            for lab in LABELS:
                ok = g[lab].notna()
                r[f"ic_{lab}"] = g.loc[ok, "s_combo"].rank().corr(g.loc[ok, lab].rank()) if ok.sum() > 50 else np.nan
            ret = g["fwd_close_return"].clip(-0.5, 0.5)  # cache has a few unadjusted split jumps
            r["top10_fwd_close"] = ret.loc[g.nlargest(10, "s_combo").index].mean()
            r["all_fwd_close"] = ret.mean()
            rows.append(r)
        per[arm] = pd.DataFrame(rows).set_index("timestamp")
    u, f = per["unfiltered"], per["filtered"]
    diff = (f - u).drop(columns=["n"])
    days = pd.Series(diff.index.tz_convert("America/New_York").date, index=diff.index)
    rng = np.random.default_rng(20261222)
    uniq = days.unique()
    day_sum = diff.groupby(days.values).sum(min_count=1)
    day_n = diff.notna().groupby(days.values).sum()
    picks = rng.integers(0, len(uniq), size=(2000, len(uniq)))
    boots = pd.DataFrame({col: day_sum[col].fillna(0).to_numpy()[picks].sum(1) / day_n[col].to_numpy()[picks].sum(1)
                          for col in diff.columns})
    out = {"window": [str(START.date()), str(END.date())], "timestamps": int(len(u)), "trading_days": int(len(uniq)),
           "candidates_median": float(u["n"].median()), "label_coverage": label_coverage,
           "labels": "momentum expansion labels rebuilt from the 4H cache (25 bars, SPY benchmark); trade_quality as in build_meta_ranker_matrix",
           "metrics": {}}
    for col in diff.columns:
        lo, hi = boots[col].quantile([0.05, 0.95])
        out["metrics"][col] = {"unfiltered": round(float(u[col].mean()), 5), "filtered": round(float(f[col].mean()), 5),
                               "diff": round(float(diff[col].mean()), 5), "diff_90ci": [round(float(lo), 5), round(float(hi), 5)]}
    (HERE / "meta_ic_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
