"""Meta's regime panel: does a session's row use bars after that session?

`signals.market_regime.daily_regime.build_daily_regime` takes an injectable bar loader. Build it once on all
bars and once per test date on bars that stop at that date (inclusive); the date's row must match. Meta joins
the panel as of the PRIOR day, so a match here means Meta's regime inputs use nothing after the decision.
Also compares the full build with the stored panel Meta's export read (Data/shared/market_regime/daily_regime.parquet).

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_regime.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signals.market_regime.daily_regime import build_daily_regime
from signals.meta_context.build_meta_ranker_matrix import REGIME_PANEL, REGIME_PANEL_COLS
from strategies.momentum_expansion.data.load_bars import load_1d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dates", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache: dict[str, pd.DataFrame] = {}

    def loader_until(end):
        def load(ticker):
            if ticker not in cache:
                cache[ticker] = load_1d(ticker)
            d = cache[ticker]
            if end is None:
                return d
            idx = pd.DatetimeIndex(d.index if isinstance(d.index, pd.DatetimeIndex) else pd.to_datetime(d["timestamp"], utc=True))
            day = (idx.tz_convert("America/New_York") if idx.tz is not None else idx).normalize().tz_localize(None)
            return d[day <= end]
        return load

    full = build_daily_regime(loader=loader_until(None))
    full.index = pd.DatetimeIndex(pd.to_datetime(full["date"] if "date" in full.columns else full.index)).tz_localize(None).normalize()
    cols = [c for c in REGIME_PANEL_COLS if c in full.columns]
    scale = full[cols].std()
    rng = np.random.default_rng(3)
    pool = full.index[full.index >= "2019-07-01"]
    dates = sorted(rng.choice(pool, args.dates, replace=False))
    rows = {}
    for d in dates:
        d = pd.Timestamp(d)
        part = build_daily_regime(loader=loader_until(d))
        part.index = pd.DatetimeIndex(pd.to_datetime(part["date"] if "date" in part.columns else part.index)).tz_localize(None).normalize()
        a, b = part.loc[d, cols].astype(float), full.loc[d, cols].astype(float)
        diff = ((a - b).abs() / scale).where(~(a.isna() & b.isna()), 0.0)
        diff[a.isna() ^ b.isna()] = np.inf
        rows[str(d.date())] = diff
        print(d.date(), "max diff (sd):", float(diff.replace(np.inf, 1e9).max()), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(args.out / "meta_regime_future.csv")
    stored = pd.read_parquet(REGIME_PANEL)
    stored.index = pd.DatetimeIndex(pd.to_datetime(stored["date"])).tz_localize(None).normalize()
    common = stored.index.intersection(full.index)
    common = common[common < "2026-05-15"]
    sd = ((stored.loc[common, cols].astype(float) - full.loc[common, cols].astype(float)).abs() / scale)
    summary = {"dates": [str(pd.Timestamp(d).date()) for d in dates], "features": cols,
               "uses_future": {c: float(t.loc[c].replace(np.inf, 1e9).max()) for c in cols if (t.loc[c] > 1e-6).any()},
               "stored_vs_fresh_rows": int(len(common)),
               "stored_vs_fresh_worst_sd": {c: float(sd[c].max()) for c in cols},
               "stored_vs_fresh_share_rows_over_0.01sd": {c: float((sd[c] > 0.01).mean()) for c in cols}}
    (args.out / "meta_regime_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
