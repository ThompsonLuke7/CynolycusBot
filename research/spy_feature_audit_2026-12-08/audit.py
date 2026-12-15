"""SPY feature audit: which features use future bars, and which depend on where the data starts?

Runs the retrain grid's own feature code (strategies/spy_intraday/Features/minute_grid.py, phase 0:
base 10-minute features, liquidity zones, 30m/1h/4h/1d shifted one bar) on the IEX minutes it was
built from, and checks every one of the grid's 1,562 features two ways:

  A. Future bars. Build the features on data that stops at the end of bar t (as live would see it)
     and on data that runs weeks past t. A causal feature has the same value at t in both. Any
     difference means the value at t used bars after t: a look-ahead leak in training.
  B. Where the data starts. Build the features on histories that all end on the same session but
     start 2020-07-27 (as training saw them), 600, 250 and 128 sessions back (128 ~ the live
     50,000-minute buffer), and compare the last two sessions' rows. A feature that differs
     between the 2020 start and a 128-session start will not match training live. One that still
     differs with 600 sessions never converges: its value depends on the start itself (running
     totals, whole-series fits).

Differences are in units of the feature's standard deviation over the last 250 sessions.

    PYTHONPATH=. .venv/bin/python research/spy_feature_audit_2026-12-08/audit.py --out research/spy_feature_audit_2026-12-08/out
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.spy_intraday.Features import minute_grid as mg

TZ = mg.TZ
TIMEFRAMES = ("30m", "1h", "4h", "1d")
STARTS = {"s600": 600, "s250": 250, "s128": 128}
# Bars whose row is checked for look-ahead: (sessions before the last one, bar start ET).
CUTS = [(14, "09:30"), (13, "10:20"), (11, "11:00"), (10, "11:50"), (8, "12:00"),
        (6, "13:30"), (5, "14:10"), (3, "15:00"), (2, "15:40"), (1, "15:50")]
EXACT = 1e-6     # sd units: below this a difference is rounding
MATERIAL = 0.01  # sd units: at or above this a difference can move a tree split


def timeframe(col: str) -> str:
    for tf in TIMEFRAMES:
        if col.endswith(f"__{tf}"):
            return tf
    return "10m"


def features(spy: pd.DataFrame, vix: pd.DataFrame, feature_list: list[str]) -> pd.DataFrame:
    """minute_grid.build_phase's feature block for phase 0 (no labels, prices; float64)."""
    keep = set(feature_list)
    bars = mg.phase_bars(spy, 0)
    vbars = mg.phase_bars(vix, 0)
    f = mg.base_features(bars, vbars)
    liq = mg.liquidity_features(bars)
    frames = [f.loc[:, [c for c in f.columns if c in keep]],
              liq.loc[:, [c for c in liq.columns if c in keep and c not in f.columns]]]
    for frame in mg.htf_feature_frames(spy, vix).values():
        frames.append(frame.loc[:, [c for c in frame.columns if c in keep]].reindex(bars.index, method="ffill"))
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.reindex(columns=feature_list).apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan)


def sessions_slice(df: pd.DataFrame, sessions: list[str]) -> pd.DataFrame:
    return df[df["session"].isin(set(sessions))]


def sd_diff(a: pd.DataFrame, b: pd.DataFrame, scale: pd.Series) -> pd.Series:
    """Per feature: the largest |a - b| over the shared rows, in sd units; inf when only one is NaN."""
    a, b = a.align(b, join="inner")
    one_nan = (a.isna() ^ b.isna()).any()
    d = (a - b).abs().div(scale.where(scale > 0, 1.0), axis=1).max()
    d = d.fillna(0.0)
    d[one_nan] = np.inf
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--end", default=None, help="last session (default: the last one on disk)")
    ap.add_argument("--future-sessions", type=int, default=150, help="history behind each look-ahead cut")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def log(msg: str) -> None:
        print(f"[{time.monotonic() - t0:6.0f}s] {msg}", flush=True)

    manifest = json.loads((mg.REPO / "Data/processed/spy/minute_grid/grid_manifest.json").read_text())
    feature_list = list(manifest["features"])
    spy = mg.regular_session(mg.load_minutes(mg.IEX_DIR, "SPY"))
    vix = mg.regular_session(mg.load_minutes(mg.IEX_DIR, "VIXY"))
    sessions = sorted(set(spy["session"]) & set(vix["session"]))
    first = max(sessions[0], manifest["sessions"][0])
    sessions = [s for s in sessions if s >= first and (args.end is None or s <= args.end)]
    end = sessions[-1]
    log(f"{len(sessions)} sessions {sessions[0]}..{end}; {len(feature_list)} features")

    # ---- A. future bars -------------------------------------------------------------------
    hist = sessions[-args.future_sessions:]
    full = features(sessions_slice(spy, hist), sessions_slice(vix, hist), feature_list)
    log(f"A: reference build over {len(hist)} sessions")
    scale_a = full.iloc[-39 * 100:].std()
    future_rows = []
    for back, hhmm in CUTS:
        day = sessions[-1 - back]
        wanted = pd.Timestamp(f"{day} {hhmm}", tz=TZ)
        same_day = full.index[(full.index.normalize() == wanted.normalize()) & (full.index <= wanted)]
        t = same_day[-1]  # early closes (13:00) have no afternoon bars
        cut = (t + pd.Timedelta(minutes=mg.BAR_MINUTES)).tz_convert("UTC")
        part = features(sessions_slice(spy, hist).loc[lambda d: d.index < cut],
                        sessions_slice(vix, hist).loc[lambda d: d.index < cut], feature_list)
        if part.index[-1] != t:
            raise SystemExit(f"cut {t}: truncated build ends at {part.index[-1]}")
        d = sd_diff(part.loc[[t]], full.loc[[t]], scale_a)
        d.name = str(t)
        future_rows.append(d)
        log(f"A: {t}: {int((d > EXACT).sum())} features differ")
    future = pd.concat(future_rows, axis=1)

    # ---- B. where the data starts ---------------------------------------------------------
    last_two = None
    builds = {}
    for name, n in [("s_full", len(sessions))] + list(STARTS.items()):
        part = sessions[-n:]
        b = features(sessions_slice(spy, part), sessions_slice(vix, part), feature_list)
        last_two = b.index[b.index >= pd.Timestamp(sessions[-2], tz=TZ)] if last_two is None else last_two
        builds[name] = b.loc[last_two]
        if name == "s_full":
            scale_b = b.iloc[-39 * 250:].std()
        log(f"B: start {part[0]} ({n} sessions) built")
    start = pd.DataFrame({name: sd_diff(builds[name], builds["s_full"], scale_b) for name in STARTS})

    # ---- table ----------------------------------------------------------------------------
    table = pd.DataFrame(index=pd.Index(feature_list, name="feature"))
    table["timeframe"] = [timeframe(c) for c in feature_list]
    table["future_cuts_differ"] = (future > EXACT).sum(axis=1)
    table["future_max_sd"] = future.max(axis=1)
    for name in STARTS:
        table[f"start_{name}_max_sd"] = start[name]
    table["all_nan_full"] = builds["s_full"].isna().all()

    def verdict(r) -> str:
        if r["future_cuts_differ"] > 0:
            return "uses_future_bars"
        if r["start_s600_max_sd"] >= MATERIAL:
            return "depends_on_start"
        if r["start_s128_max_sd"] >= MATERIAL:
            return "needs_more_than_live_buffer"
        return "ok"

    table["verdict"] = table.apply(verdict, axis=1)
    table.to_csv(args.out / "feature_audit.csv")
    future.to_csv(args.out / "future_by_cut.csv")
    summary = {
        "sessions": [sessions[0], end],
        "features": len(feature_list),
        "verdicts": table["verdict"].value_counts().to_dict(),
        "verdicts_by_timeframe": table.groupby(["verdict", "timeframe"]).size().unstack(fill_value=0).to_dict(),
        "seconds": round(time.monotonic() - t0),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
