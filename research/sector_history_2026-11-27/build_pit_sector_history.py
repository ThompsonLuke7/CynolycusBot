"""Point-in-time sector history for research: every PIT stock, every month, 2017-2026.

Why: momentum's `sector_id` is constant (candidate metadata says "Unknown" for all 1,125
names) and `rs_sector_*` falls back to XLK for 1,029 of them, so no sector condition or
sector-relative feature can be tested historically. The live regime resolver
(signals/market_regime/sector_map.py) already defines a PIT rule but only caches
2026-09..11. This applies the SAME rule (`correlate_to_sectors`: best Pearson correlation
of daily log returns vs the 11 SPDR sector ETFs over the trailing 120 sessions, at least
60 overlapping) to the PIT universe, with one stricter cutoff: only sessions BEFORE the
month's first calendar day (the live resolver includes a session dated on the 1st), so an
assignment used on any day of month m never contains m's own closes.

Inputs:  Data/research/pit_universe/securities.parquet (kind == "stock", no aliases)
         Data/research/bars_1d_sip_adj_pit/<sec_id>.parquet (adjustment=all; returns only)
Output:  Data/research/sector_history_pit/sector_assignments_pit.parquet
         (sec_id, symbol, snapshot_month, sector_etf, correlation, n_obs,
          runner_up_etf, runner_up_corr) -- research only; the live cache is not touched.
Coverage: the PIT bars end 2026-09-24, so the last snapshot is 2026-09-01... 2026-10-01.
XLC exists from 2018-06 and XLRE from 2015-10; before that they cannot be assigned.

    PYTHONPATH=. .venv/bin/python research/sector_history_2026-11-27/build_pit_sector_history.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.market_regime.config import (SECTOR_ETFS_LIST, SECTOR_RESOLVER_MIN_OBS,  # noqa: E402
                                          SECTOR_RESOLVER_WINDOW_DAYS)

BARS = REPO / "Data/research/bars_1d_sip_adj_pit"
SECURITIES = REPO / "Data/research/pit_universe/securities.parquet"
OUT = REPO / "Data/research/sector_history_pit/sector_assignments_pit.parquet"
FIRST_MONTH = pd.Timestamp("2017-01-01")


def log_returns(path: Path) -> pd.Series:
    df = pd.read_parquet(path, columns=["timestamp", "close"])
    ts = pd.to_datetime(df["timestamp"], utc=True)
    dates = ts.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    close = pd.Series(df["close"].to_numpy(float), index=dates)
    close = close[~close.index.duplicated(keep="last")].sort_index()
    ratio = close / close.shift(1)
    return np.log(ratio.where(ratio > 0)).dropna()


def assign(ret: pd.Series, etf: pd.DataFrame, months: pd.DatetimeIndex) -> list[tuple]:
    """Per month start m: best/runner-up sector by correlation over the trailing window < m."""
    out = []
    joined = etf.join(ret.rename("_t"), how="inner")
    if joined.empty:
        return out
    t_all = joined["_t"].to_numpy()
    e_all = joined[SECTOR_ETFS_LIST].to_numpy()
    idx = joined.index.to_numpy()
    for m in months:
        end = np.searchsorted(idx, np.datetime64(m), side="left")          # sessions strictly before m
        start = max(0, end - SECTOR_RESOLVER_WINDOW_DAYS)
        if end - start < SECTOR_RESOLVER_MIN_OBS:
            continue
        t, e = t_all[start:end], e_all[start:end]
        corrs = np.full(len(SECTOR_ETFS_LIST), np.nan)
        for j in range(e.shape[1]):
            ok = np.isfinite(t) & np.isfinite(e[:, j])
            if ok.sum() >= SECTOR_RESOLVER_MIN_OBS and np.std(t[ok]) > 0 and np.std(e[ok, j]) > 0:
                corrs[j] = np.corrcoef(t[ok], e[ok, j])[0, 1]
        if not np.isfinite(corrs).any():
            continue
        order = np.argsort(np.where(np.isfinite(corrs), -corrs, np.inf))
        best, second = order[0], order[1] if np.isfinite(corrs[order[1]]) else None
        out.append((m, SECTOR_ETFS_LIST[best], float(corrs[best]), int(end - start),
                    SECTOR_ETFS_LIST[second] if second is not None else None,
                    float(corrs[second]) if second is not None else np.nan))
    return out


def main() -> int:
    sec = pd.read_parquet(SECURITIES)
    sec = sec[(sec["kind"] == "stock") & sec["alias_of"].isna()]
    etf = pd.DataFrame({e: log_returns(BARS / f"{e}.parquet") for e in SECTOR_ETFS_LIST})
    last = etf.index.max()
    months = pd.date_range(FIRST_MONTH, last + pd.offsets.MonthBegin(1), freq="MS")
    rows, missing = [], 0
    for i, r in enumerate(sec.itertuples(index=False)):
        path = BARS / f"{r.sec_id}.parquet"
        if not path.exists():
            missing += 1
            continue
        for m, etf_name, corr, n, ru, ruc in assign(log_returns(path), etf, months):
            rows.append((r.sec_id, r.symbol, m, etf_name, corr, n, ru, ruc))
        if i % 1000 == 0:
            print(f"{i}/{len(sec)} securities, {len(rows):,} rows", flush=True)
    df = pd.DataFrame(rows, columns=["sec_id", "symbol", "snapshot_month", "sector_etf", "correlation",
                                     "n_obs", "runner_up_etf", "runner_up_corr"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    per_month = df.groupby("snapshot_month").size()
    summary = {"rows": len(df), "securities": int(df["sec_id"].nunique()), "missing_bar_files": missing,
               "months": [str(per_month.index.min().date()), str(per_month.index.max().date())],
               "names_per_month_median": int(per_month.median()),
               "sector_share": df["sector_etf"].value_counts(normalize=True).round(3).to_dict(),
               "median_corr": round(float(df["correlation"].median()), 3),
               "share_margin_below_0.05": round(float((df["correlation"] - df["runner_up_corr"] < 0.05).mean()), 3)}
    (OUT.parent / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
