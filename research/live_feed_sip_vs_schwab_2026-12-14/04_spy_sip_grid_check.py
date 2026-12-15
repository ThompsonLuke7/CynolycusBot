"""SPY minute grid on SIP (spy-minute-grid@2) vs the IEX grid (@1): warm-up start and what the feed changes.

For the SPY day trader retrain on SIP (user 2026-12-14). Reads phase 0 of each grid (the 10-minute bars ending on the
clock's 10-minute marks; every phase has the same features), only the features the retrain unit keeps
(`strategies/model_training/retrain/spy.py`: not excluded, not all-empty).

  1. warm start: for each feature, the first session that starts a run of 60 sessions each at most 1% blank (a
     later odd session, e.g. a half day, does not move it; such sessions are counted); `data_start` = the latest
     warm start over every feature that is normally filled (>= 90% filled in 2022-2025; the structurally sparse
     ones, e.g. VWAP slopes, are listed separately);
  2. SIP vs IEX on the sessions both grids have: per-feature correlation of the values, and the median ratio for
     volume-type features; agreement of the pivot labels (long/short_swing_label).

    PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/04_spy_sip_grid_check.py
Out: out/spy_sip_grid_check.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.model_training.retrain.spy import CONFIG, excluded

REPO = Path(__file__).resolve().parents[2]
SIP = REPO / "Data" / "processed" / "spy" / "minute_grid_sip"
IEX = REPO / "Data" / "processed" / "spy" / "minute_grid"
OUT = Path(__file__).resolve().parent / "out" / "spy_sip_grid_check.json"
ET = "America/New_York"
BATCH = 150
RUN = 60


def kept_features(grid: Path) -> tuple[list[str], dict]:
    gm = json.loads((grid / "grid_manifest.json").read_text())
    empty = set(gm["coverage"]["all_nan_features"])
    return [f for f in gm["features"] if not excluded(f, CONFIG) and f not in empty], gm


def session_of(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(ET).dt.date


def warm_start(grid: Path, feats: list[str]) -> dict:
    ts = pd.read_parquet(grid / "phase_0.parquet", columns=["timestamp"])["timestamp"]
    day = session_of(ts).to_numpy()
    days = np.array(sorted(set(day)))
    idx = np.searchsorted(days, day)
    first, filled, later_bad = {}, {}, {}
    yr = pd.to_datetime(pd.Series(days)).dt.year.to_numpy()
    mid = (yr >= 2022) & (yr <= 2025)
    for i in range(0, len(feats), BATCH):
        cols = feats[i:i + BATCH]
        f = pd.read_parquet(grid / "phase_0.parquet", columns=cols)
        for c in cols:
            blank = np.bincount(idx, weights=f[c].isna().to_numpy(), minlength=len(days)) / np.bincount(idx, minlength=len(days))
            clean = (blank <= 0.01).astype(int)
            run = np.convolve(clean, np.ones(RUN, dtype=int), mode="valid")   # clean sessions in [k, k+RUN)
            ok = np.nonzero(run == RUN)[0]
            k = int(ok[0]) if len(ok) else None
            first[c] = str(days[k]) if k is not None else None
            later_bad[c] = int((clean[k:] == 0).sum()) if k is not None else None
            filled[c] = float(1 - blank[mid].mean())
    normal = {c: d for c, d in first.items() if filled[c] >= 0.9}
    sparse = sorted(c for c in first if filled[c] < 0.9)
    dated = sorted((d, c) for c, d in normal.items() if d is not None)
    never = sorted(c for c, d in normal.items() if d is None)
    starts = pd.Series([pd.Timestamp(d) for d, _ in dated])
    return {
        "sessions": [str(days[0]), str(days[-1]), int(len(days))],
        "features": len(feats), "normally_filled": len(normal), "structurally_sparse": sparse,
        "never_settles": never,
        "later_bad_sessions": {c: later_bad[c] for c in sorted(normal, key=lambda c: -(later_bad[c] or 0))[:10]},
        "data_start": dated[-1][0] if dated else None, "last_to_warm": [c for d, c in dated[-5:]],
        "share_warm_by": {q: str(starts.quantile(q).date()) for q in (0.5, 0.9, 0.99)} if len(starts) else {},
    }


def compare(feats_sip: list[str], feats_iex: list[str]) -> dict:
    both = [c for c in feats_sip if c in set(feats_iex)]
    a_ts = pd.read_parquet(SIP / "phase_0.parquet", columns=["timestamp"])["timestamp"]
    b_ts = pd.read_parquet(IEX / "phase_0.parquet", columns=["timestamp"])["timestamp"]
    common = pd.Index(pd.to_datetime(a_ts, utc=True)).intersection(pd.Index(pd.to_datetime(b_ts, utc=True)))
    ia = pd.Index(pd.to_datetime(a_ts, utc=True)).get_indexer(common)
    ib = pd.Index(pd.to_datetime(b_ts, utc=True)).get_indexer(common)
    corr, vol_ratio = {}, {}
    for i in range(0, len(both), BATCH):
        cols = both[i:i + BATCH]
        a = pd.read_parquet(SIP / "phase_0.parquet", columns=cols).iloc[ia].reset_index(drop=True)
        b = pd.read_parquet(IEX / "phase_0.parquet", columns=cols).iloc[ib].reset_index(drop=True)
        for c in cols:
            x, y = a[c].astype("float64"), b[c].astype("float64")
            ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 1000 and x[ok].std() > 0 and y[ok].std() > 0:
                corr[c] = float(np.corrcoef(x[ok], y[ok])[0, 1])
            if "vol" in c.lower() and ok.sum() > 1000:
                r = (x[ok].abs() / y[ok].abs().replace(0, np.nan)).dropna()
                if len(r):
                    vol_ratio[c] = float(r.median())
    s = pd.Series(corr)
    labels = {}
    for lab in ("long_swing_label", "short_swing_label"):
        x = pd.read_parquet(SIP / "phase_0.parquet", columns=[lab])[lab].iloc[ia].to_numpy()
        y = pd.read_parquet(IEX / "phase_0.parquet", columns=[lab])[lab].iloc[ib].to_numpy()
        ok = ~(pd.isna(x) | pd.isna(y))
        labels[lab] = {"agreement": float((x[ok] == y[ok]).mean()), "rate_sip": float(np.mean(x[ok])),
                       "rate_iex": float(np.mean(y[ok]))}
    big = pd.Series(vol_ratio)
    return {
        "common_rows": int(len(common)), "span": [str(common.min()), str(common.max())],
        "features_compared": int(len(s)),
        "corr_quantiles": {q: round(float(s.quantile(q)), 4) for q in (0.05, 0.25, 0.5, 0.75)},
        "share_corr_above_0.95": float((s > 0.95).mean()),
        "lowest_corr": s.sort_values().head(15).round(3).to_dict(),
        "volume_feature_median_ratio_sip_over_iex": {
            "n": int(len(big)), "median": float(big.median()) if len(big) else None,
            "largest": big.sort_values(ascending=False).head(8).round(2).to_dict()},
        "labels": labels,
    }


def main() -> None:
    fs, gs = kept_features(SIP)
    fi, gi = kept_features(IEX)
    out = {"sip_grid": {"version": gs["version"], "feature_feed": gs.get("feature_feed"), "rows": gs["rows"],
                        "kept_features": len(fs)},
           "iex_grid": {"version": gi["version"], "rows": gi["rows"], "kept_features": len(fi)},
           "kept_only_in_sip": sorted(set(fs) - set(fi)), "kept_only_in_iex": sorted(set(fi) - set(fs)),
           "warm_sip": warm_start(SIP, fs), "sip_vs_iex": compare(fs, fi)}
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("sip_grid", "iex_grid")}, default=str))
    print(json.dumps(out["warm_sip"], indent=1, default=str)[:3000])
    print(json.dumps(out["sip_vs_iex"], indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
