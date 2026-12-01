"""Daily momentum-scalper candidates: the main point-in-time stock universe filtered by the v1 scanner
criteria, from the research extended-hours block. The scalper has no fixed universe of its own
(`utils/load_universe.py` writes an empty schema without vendor files); its candidates are whichever
universe stocks pass the premarket criteria that day.

Universe: stocks in Data/research/pit_universe/securities.parquet (delisted names included; ETFs and
funds excluded), i.e. the same point-in-time universe as the 4H research caches. Live, the equivalent
is the shared eligible universe.

Two cuts per (symbol, session):
  strict_available  every v1 criterion we have data for, evaluated at 09:30 on the full pre-market:
                    raw last pre-market price in [min_price, max_price], gap from the adjusted prior
                    close >= min_gap_pct, raw pre-market volume >= min_premarket_volume, pre-market
                    RVOL >= min_rvol (vs the previous 20 sessions).
  superset          a deliberately loose cut used only to choose which sessions get full 1-minute
                    bars: the price range touched 04:00-10:00 overlaps [min, max], the high through
                    10:00 is >= min_gap_pct above the prior close, and raw volume through 10:00 >=
                    min_premarket_volume. The live scanner decides from 04:00 onward, so a name can
                    qualify at 07:00 and fade by 09:30; the superset keeps those (no RVOL cut, since
                    time-of-day RVOL can pass earlier). The replay must re-scan causally.
Unavailable criteria (no point-in-time source yet): float, material catalyst, two-sided quote/spread,
halts. They are reported as NaN, never assumed to pass.

Raw vs adjusted: the block is split+dividend adjusted. Price and share thresholds use as-traded values
via the per-session factor raw/adjusted from the two daily snapshots (daily_raw/ vs daily/). Ratios
(gap, RVOL) are adjustment-invariant.

    PYTHONPATH=. .venv/bin/python -m strategies.momentum_scalper.data.candidates
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.momentum_scalper.configs.v1 import ScannerConfigV1, load_config

REPO = Path(__file__).resolve().parents[3]
BLOCK = REPO / "Data" / "research" / "extended_hours_block"
STORE = REPO / "Data" / "research" / "bars_1m_ext_sip_adj"
SECURITIES = REPO / "Data" / "research" / "pit_universe" / "securities.parquet"
OUT = REPO / "Data" / "research" / "momentum_scalper"
ET = "America/New_York"
VERSION = "scalper-candidates@1"


def adjustment_factors(daily_adj: pd.DataFrame, daily_raw: pd.DataFrame) -> pd.DataFrame:
    """Per (symbol, session_date): price_factor = raw/adjusted close, volume_factor = raw/adjusted volume.

    Corporate actions are announced before they take effect, so using the session's own factor is
    not market information.
    """
    keys = ["symbol", "session_date"]
    j = daily_adj[keys + ["close", "volume"]].merge(daily_raw[keys + ["close", "volume"]], on=keys,
                                                     suffixes=("_adj", "_raw"), validate="one_to_one")
    j["price_factor"] = j["close_raw"] / j["close_adj"]
    j["volume_factor"] = j["volume_raw"] / j["volume_adj"].replace(0, np.nan)
    return j[keys + ["price_factor", "volume_factor"]]


def scan(block: pd.DataFrame, open30: pd.DataFrame, factors: pd.DataFrame, stocks: set[str],
         cfg: ScannerConfigV1) -> pd.DataFrame:
    """Criteria flags for every universe stock-session; see the module docstring."""
    keys = ["symbol", "session_date"]
    b = block[block["symbol"].isin(stocks)]
    o = open30[keys + ["high", "low", "volume"]].rename(columns={"high": "o30_high", "low": "o30_low",
                                                                "volume": "o30_volume"})
    d = b.merge(o, on=keys, how="left", validate="one_to_one").merge(factors, on=keys, how="left",
                                                                     validate="one_to_one")
    pf, vf = d["price_factor"], d["volume_factor"]
    d["raw_prior_close"] = d["prior_close"] * pf          # today's factor: the prior close as quoted today
    d["raw_pm_last"] = d["prior_close"] * (1 + d["pm_gap_pct"]) * pf   # last pre-market print
    d["raw_pm_volume"] = d["pm_volume"] * vf
    hi_10 = d[["pm_high", "o30_high"]].max(axis=1)
    lo_10 = d[["pm_low", "o30_low"]].min(axis=1)
    vol_10 = d["pm_volume"] + d["o30_volume"].fillna(0)

    lo_p, hi_p = cfg.min_price, cfg.max_price
    d["price_ok"] = d["raw_pm_last"].between(lo_p, hi_p)
    d["gap_ok"] = d["pm_gap_pct"] >= cfg.min_gap_pct / 100
    d["pm_volume_ok"] = d["raw_pm_volume"] >= cfg.min_premarket_volume
    d["rvol_ok"] = d["pm_volume_rel"] >= cfg.min_rvol
    known = d[["raw_pm_last", "pm_gap_pct", "raw_pm_volume", "pm_volume_rel"]].notna().all(axis=1)
    d["strict_available"] = known & d["price_ok"] & d["gap_ok"] & d["pm_volume_ok"] & d["rvol_ok"]
    d["float_ok"] = np.nan
    d["catalyst_ok"] = np.nan
    d["quote_ok"] = np.nan

    touched_lo, touched_hi = lo_10 * pf, hi_10 * pf
    d["superset"] = ((touched_hi >= lo_p) & (touched_lo <= hi_p)
                     & (hi_10 / d["prior_close"] - 1 >= cfg.min_gap_pct / 100)
                     & (vol_10 * vf >= cfg.min_premarket_volume))
    d["max_gap_to_1000"] = hi_10 / d["prior_close"] - 1
    d["candidate_version"] = VERSION
    cols = keys + ["available_at", "superset", "strict_available", "price_ok", "gap_ok", "pm_volume_ok",
                   "rvol_ok", "float_ok", "catalyst_ok", "quote_ok", "raw_prior_close", "raw_pm_last",
                   "raw_pm_volume", "pm_gap_pct", "max_gap_to_1000", "pm_volume_rel", "pm_high", "pm_low",
                   "prior_close", "price_factor", "volume_factor", "candidate_version"]
    return d[cols]


def _load_daily(sub: str) -> pd.DataFrame:
    parts = sorted((STORE / sub).glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no daily bars in {STORE / sub}")
    d = pd.concat([pd.read_parquet(p, columns=["symbol", "timestamp", "close", "volume"]) for p in parts])
    d["session_date"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(ET).dt.date
    return d.drop(columns=["timestamp"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    cfg = load_config().scanner
    block = pd.read_parquet(BLOCK / "ext_block_v1.parquet")
    open30 = pd.read_parquet(BLOCK / "open30.parquet")
    factors = adjustment_factors(_load_daily("daily"), _load_daily("daily_raw"))
    sec = pd.read_parquet(SECURITIES, columns=["symbol", "kind"])
    stocks = set(sec.loc[sec["kind"] == "stock", "symbol"].astype(str).str.upper())
    res = scan(block, open30, factors, stocks, cfg)
    sup = res[res["superset"]].reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sup.to_parquet(args.out_dir / "candidates_v1.parquet", index=False)
    per_day = sup.groupby("session_date").agg(superset=("symbol", "size"), strict=("strict_available", "sum"))
    summary = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": VERSION,
        "scanner_config": cfg.__dict__, "universe_stocks": len(stocks),
        "stock_sessions_scanned": int(len(res)), "superset_rows": int(len(sup)),
        "strict_rows": int(sup["strict_available"].sum()),
        "per_day": {"superset_median": float(per_day["superset"].median()),
                    "strict_median": float(per_day["strict"].median()),
                    "days_with_strict": int((per_day["strict"] > 0).sum()), "days": int(len(per_day))},
        "missing_factor_rows": int(res["price_factor"].isna().sum()),
        "unavailable_criteria": ["float", "material catalyst", "two-sided quote/spread", "halts"],
    }
    (args.out_dir / "candidates_v1_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
