"""Build RESEARCH regular-session bars that include the 09:30 open, at the 1h / 2h / 4h / 1d clocks.

Sources (live code never reads either):
  Data/research/bars_1h_sip_adj/{SYMBOL}.parquet        hourly buckets 10:00..15:00 (+ a 16:00 after-hours bucket)
  Data/research/extended_hours_block/open30.parquet     the 09:30-10:00 bar per symbol/session
                                                        (signals.extended_hours.build, from the 1-minute store)
Output:
  Data/research/session_bars_sip_adj/{clock}/{SYMBOL}.parquet   columns timestamp, bar_end, session_date,
      open, high, low, close, volume, n_sub, trade_count, vwap    (clock split times: core.session_bars.CLOCKS)
  Data/research/session_bars_sip_adj/_manifest.json

What changes against the live 4H definition (`resample_1h_to_4h`): bar A gains 09:30-10:00, bar B loses
the 16:00-17:00 after-hours bucket; the 14:00 split is unchanged. One file per SYMBOL like the hourly
cache: reused tickers' lives are separated downstream (build_stage3_pit life windows).

Adjustment basis: both sources are split+dividend adjusted, but as of different fetch dates
(hourly 2026-11-08..12, minutes later). A corporate action in between rescales one of them. Per
symbol the builder compares the 09:30 bar's close (09:59) with the 10:00 hourly open over every
overlapping session; when the median ratio is off by more than REBASE_TOL it rescales the 09:30 bars
to the hourly basis (prices x f; volume / f when |f| looks like a split) and records f in the manifest.
Sessions outside the hourly cache's date range are dropped (a lone 09:30 bar is not a session).

    PYTHONPATH=. .venv/bin/python -m scripts.research_data.build_session_bars --workers 6
    PYTHONPATH=. .venv/bin/python -m scripts.research_data.build_session_bars --symbols SPY AAPL --out-dir /tmp/sb
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.session_bars import CLOCK_VERSION, CLOCKS, label_sessions, regular_session_bars

REPO = Path(__file__).resolve().parents[2]
HOURLY_DIR = REPO / "Data" / "research" / "bars_1h_sip_adj"
OPEN30 = REPO / "Data" / "research" / "extended_hours_block" / "open30.parquet"
OUT_DIR = REPO / "Data" / "research" / "session_bars_sip_adj"
ET = "America/New_York"
REBASE_TOL = 0.0005         # 5 bp: liquid names agree to ~1 bp; dividends between snapshots showed as 7-117 bp (AAPL, MSFT, F)
SPLIT_LIKE = np.log(1.25)   # |log f| above this is a split (volume rescales too), below a dividend
MIN_OVERLAP = 20
BAR_COLS = ["timestamp", "bar_end", "session_date", "open", "high", "low", "close", "volume", "n_sub",
            "trade_count", "vwap"]

logger = logging.getLogger("build_session_bars")


def basis_factor(hourly: pd.DataFrame, open30: pd.DataFrame) -> tuple[float, int]:
    """Median of hourly 10:00 open / 09:30-bar close over shared sessions (1.0 when too few)."""
    h = hourly.copy()
    local = h["timestamp"].dt.tz_convert(ET)
    h10 = h[local.dt.strftime("%H:%M") == "10:00"].assign(session_date=local.dt.date)
    j = open30.merge(h10[["session_date", "open"]], on="session_date", suffixes=("", "_h10"))
    j = j[(j["close"] > 0) & (j["open_h10"] > 0)]
    if len(j) < MIN_OVERLAP:
        return 1.0, int(len(j))
    return float(np.median(j["open_h10"] / j["close"])), int(len(j))


def rebase(open30: pd.DataFrame, f: float) -> pd.DataFrame:
    o = open30.copy()
    for c in ("open", "high", "low", "close", "vwap"):
        o[c] = o[c] * f
    if abs(np.log(f)) > SPLIT_LIKE:
        o["volume"] = o["volume"] / f
    return o


def build_symbol(symbol: str, open30: pd.DataFrame, out_dir: Path) -> dict:
    src = HOURLY_DIR / f"{symbol}.parquet"
    if not src.exists():
        return {"symbol": symbol, "status": "no_hourly"}
    h = pd.read_parquet(src)
    h = h.reset_index() if "timestamp" not in h.columns else h
    h["timestamp"] = pd.to_datetime(h["timestamp"], utc=True)
    h = h[h["volume"] > 0].drop_duplicates("timestamp", keep="last")
    if h.empty:
        return {"symbol": symbol, "status": "empty_hourly"}
    h["bar_end"] = h["timestamp"] + pd.Timedelta(hours=1)
    days = h["timestamp"].dt.tz_convert(ET).dt.date
    first, last = days.min(), days.max()
    o = open30[(open30["session_date"] >= first) & (open30["session_date"] <= last)]
    f, n_overlap = basis_factor(h, o)
    rebased = abs(np.log(f)) > REBASE_TOL
    if rebased:
        o = rebase(o, f)
    keep = ["timestamp", "bar_end", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
    sub = pd.concat([o[keep], h[[c for c in keep if c in h.columns]]], ignore_index=True)
    lab = label_sessions(sub)
    written = {}
    for clock in CLOCKS:
        bars = regular_session_bars(lab, clock)
        path = out_dir / clock / f"{symbol}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        bars[[c for c in BAR_COLS if c in bars.columns]].to_parquet(tmp, index=False)
        tmp.replace(path)
        written[clock] = int(len(bars))
    return {"symbol": symbol, "status": "written", "factor": round(f, 6), "rebased": bool(rebased),
            "overlap_sessions": n_overlap, "open30_sessions": int(len(o)), "bars": written,
            "non_regular_sub_bars_dropped": int(lab.attrs.get("dropped_outside_hours", 0) + (lab["segment"] != "rth").sum())}


def _job(args) -> dict:
    symbol, o30, out_dir = args
    try:
        return build_symbol(symbol, o30, Path(out_dir))
    except Exception as exc:  # noqa: BLE001 - reported per symbol in the manifest
        return {"symbol": symbol, "status": f"error: {exc}"[:300]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    open30 = pd.read_parquet(OPEN30)
    symbols = args.symbols or sorted(p.stem for p in HOURLY_DIR.glob("*.parquet"))
    groups = dict(tuple(open30[open30["symbol"].isin(symbols)].groupby("symbol", sort=False)))
    empty = open30.iloc[0:0]
    jobs = [(s, groups.get(s, empty), str(args.out_dir)) for s in symbols]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(_job, jobs, chunksize=16), 1):
            results.append(r)
            if k % 500 == 0:
                logger.info("%d/%d symbols", k, len(jobs))
    res = pd.DataFrame(results)
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clock_version": CLOCK_VERSION, "clocks": {k: [t.strftime("%H:%M") for t in v] for k, v in CLOCKS.items()},
        "sources": {"hourly": str(HOURLY_DIR.relative_to(REPO)), "open30": str(OPEN30.relative_to(REPO))},
        "status": res["status"].value_counts().to_dict(),
        "rebased": res.loc[res.get("rebased", pd.Series(False, index=res.index)).fillna(False).astype(bool),
                           ["symbol", "factor", "overlap_sessions"]].to_dict("records"),
        "no_open30": int((res.get("open30_sessions", pd.Series(dtype=float)) == 0).sum()),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    logger.info("status %s; rebased %d symbols", manifest["status"], len(manifest["rebased"]))


if __name__ == "__main__":
    main()
