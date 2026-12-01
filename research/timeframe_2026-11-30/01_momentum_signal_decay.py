"""How fast does the momentum signal pay? (decides whether a 1-hour decision clock could beat 4 hours)

Pre-registered 2026-11-30, before any result was computed. User: are 4H bars verified as the right bars,
or should a module decide on 1H bars while trading the same horizon? Bar size for FEATURES needs a model
rebuild (planned separately). This answers the cheaper half: the decision CLOCK. If the top names' edge
over the rest of the universe builds over days, deciding every hour instead of every 4 hours can only
recover the part that accrues in the first few hours.

Data: Stage 3 validation (momentum slot L2_20__pit out-of-fold scores, 4H bars, before the sealed test
minus the 20-session embargo). Point-in-time hourly SIP bars (Data/research/bars_1h_sip_adj, adjusted),
regular-hours buckets 10:00..15:00 ET (the 09:30-10:00 move is folded into the next hourly return).
Start price: the close of the last regular-hours hourly bar inside the signal's 4H bucket (14:00 for the
10:00 bar, 16:00 for the 14:00 bar), i.e. when the 4H decision is made.
Measure: excess = mean return of the top 10 by score - mean return of every scored name that bar, from
the start price to +1, 2, 3, 4, 6 hourly bars, +1, 2, 5, 10 and 20 sessions (6 hourly bars = 1 session).
CIs: 4-week block bootstrap (E7-M's blocks), 1,000 draws.
Read (fixed now): the share of the 20-session excess earned within the first 4 hourly bars is the most a
1H clock could add over a 4H clock (an hourly decision is on average ~2 hours earlier). If that share is
small and its CI includes 0, the 4H clock is not the constraint and a 1H decision clock is not worth
building for this module.

    PYTHONPATH=.:research/regime_experiments_2026-11-24 .venv/bin/python -W ignore research/timeframe_2026-11-30/01_momentum_signal_decay.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from strategies.momentum_expansion.ablation import eval_stage2 as E  # noqa: E402
from strategies.momentum_expansion.ablation.export_stage2 import FINAL_TEST_START  # noqa: E402

OOF = REPO / "stage3_results/oof_L2_20__pit.parquet"
BARS = REPO / "Data/research/bars_1h_sip_adj"
OUT = Path(__file__).resolve().parent / "out"
K = 10
H_BARS = {"1h": 1, "2h": 2, "3h": 3, "4h": 4, "6h": 6, "1d": 6, "2d": 12, "5d": 30, "10d": 60, "20d": 120}
SEED = 20261130
DRAWS = 1000


def main() -> int:
    OUT.mkdir(exist_ok=True)
    o = pd.read_parquet(OOF, columns=["timestamp", "ticker", "score"])
    o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True)
    cut = pd.Timestamp(FINAL_TEST_START, tz="UTC") - pd.Timedelta(days=E.embargo_days(20))
    o = o[o["timestamp"] < cut]
    n_per_bar = o.groupby("timestamp")["ticker"].transform("size")
    o = o[n_per_bar >= E.MIN_PAIRS].copy()
    o["rank"] = o.groupby("timestamp")["score"].rank(ascending=False, method="first")
    o["top"] = o["rank"] <= K
    # int64 ns: tz-aware .to_numpy() yields Python objects, which made every lookup crawl (first run hung 14 h)
    o["decision_ns"] = (o["timestamp"] + pd.Timedelta(hours=4)).astype("int64")
    rets = {h: np.full(len(o), np.nan) for h in H_BARS}
    missing = 0
    import time
    t0 = time.time()
    groups_by_ticker = o.groupby("ticker").indices
    print(f"{len(o):,} scored rows, {len(groups_by_ticker):,} tickers", flush=True)
    for n_done, (tic, idx) in enumerate(groups_by_ticker.items()):
        if n_done % 500 == 0:
            print(f"  {n_done} tickers, {time.time() - t0:.0f}s", flush=True)
        path = BARS / f"{tic}.parquet"
        if not path.exists():
            missing += 1
            continue
        b = pd.read_parquet(path)
        b = b.reset_index() if "timestamp" not in b.columns else b
        et = pd.to_datetime(b["timestamp"], utc=True)
        loc = et.dt.tz_convert("America/New_York")
        rth = ((loc.dt.hour >= 10) & (loc.dt.hour <= 15)).to_numpy()
        starts = et[rth].astype("int64").to_numpy()
        close = b.loc[rth, "close"].to_numpy(float)
        dec = o["decision_ns"].to_numpy()[idx]
        k0 = np.searchsorted(starts, dec, side="left") - 1   # last regular-hours bar starting before the decision
        ok = k0 >= 0
        for h, step in H_BARS.items():
            k1 = k0 + step
            good = ok & (k1 < len(close))
            r = np.full(len(idx), np.nan)
            r[good] = close[k1[good]] / close[k0[good]] - 1
            rets[h][idx] = r
    for h in H_BARS:
        o[f"r_{h}"] = rets[h]
    # corporate-action guard: an hourly-bar return above +300% or below -80% inside the window is dropped
    for h in H_BARS:
        o.loc[(o[f"r_{h}"] > 3.0) | (o[f"r_{h}"] < -0.8), f"r_{h}"] = np.nan
    per_bar = {}
    for h in H_BARS:
        g = o.groupby("timestamp")
        top = o[o["top"]].groupby("timestamp")[f"r_{h}"].mean()
        allm = g[f"r_{h}"].mean()
        per_bar[h] = (top - allm)
    pb = pd.DataFrame(per_bar).dropna()
    blocks = E._blocks(pd.DatetimeIndex(pb.index), 20)
    ub = np.unique(blocks, return_inverse=True)[1]
    groups = [np.flatnonzero(ub == g) for g in range(ub.max() + 1)]
    rng = np.random.default_rng(SEED)
    res = {"bars": int(len(pb)), "first": str(pb.index.min().date()), "last": str(pb.index.max().date()),
           "tickers_missing_hourly": missing, "excess_pct": {}}
    X = pb.to_numpy()
    boots = np.empty((DRAWS, X.shape[1]))
    for d in range(DRAWS):
        m = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        boots[d] = X[m].mean(axis=0)
    for j, h in enumerate(H_BARS):
        res["excess_pct"][h] = [float(100 * X[:, j].mean()), float(100 * np.percentile(boots[:, j], 2.5)), float(100 * np.percentile(boots[:, j], 97.5))]
    j4, j20 = list(H_BARS).index("4h"), list(H_BARS).index("20d")
    share = boots[:, j4] / boots[:, j20]
    res["share_of_20d_excess_in_first_4h"] = [float(X[:, j4].mean() / X[:, j20].mean()), float(np.percentile(share, 2.5)), float(np.percentile(share, 97.5))]
    (OUT / "01_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
