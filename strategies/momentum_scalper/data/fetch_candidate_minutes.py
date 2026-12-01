"""Fetch as-traded (raw) SIP 1-minute bars, 04:00 to the close, for every momentum-scalper candidate
session (`candidates_v1.parquet`, superset cut). Raw prices because the scalper's price, share-volume
and dollar-risk rules are absolute.

Output: Data/raw/momentum_scalper/minute_bars_sip_raw/{YYYY}/{YYYY-MM-DD}.parquet
        columns ticker, timestamp (bar start, UTC), open, high, low, close, volume, trade_count, vwap
        (the replay's bar schema uses `ticker`). One file per session; existing files are skipped.
Bars only: the quote-aware replay also needs bid/ask quotes, point-in-time float, catalysts and halts,
none of which this fetches.

    PYTHONPATH=. .venv/bin/python -m strategies.momentum_scalper.data.fetch_candidate_minutes --start 2025-01-01
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from core.calendar import session_close_time
from scripts.research_data.fetch_research_bars_1d import throttle_http
from scripts.research_data.fetch_research_bars_1m_ext import _client, _get_bars, pipeline_busy

REPO = Path(__file__).resolve().parents[3]
CANDIDATES = REPO / "Data" / "research" / "momentum_scalper" / "candidates_v1.parquet"
OUT_DIR = REPO / "Data" / "raw" / "momentum_scalper" / "minute_bars_sip_raw"
ET = ZoneInfo("America/New_York")
COLS = ["ticker", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]

logger = logging.getLogger("fetch_candidate_minutes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=date.fromisoformat)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--max-rpm", type=int, default=120)
    ap.add_argument("--max-rpm-market", type=int, default=40)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    throttle_http(args.max_rpm, args.max_rpm_market, busy=pipeline_busy)
    cand = pd.read_parquet(CANDIDATES, columns=["symbol", "session_date"])
    if args.start:
        cand = cand[cand["session_date"] >= args.start]
    if args.end:
        cand = cand[cand["session_date"] <= args.end]
    client = _client()
    days = sorted(cand["session_date"].unique(), reverse=True)
    from alpaca.data.timeframe import TimeFrame

    for k, day in enumerate(days, 1):
        path = OUT_DIR / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet"
        if path.exists():
            continue
        syms = sorted(cand.loc[cand["session_date"] == day, "symbol"].unique())
        start = datetime.combine(day, time(4, 0), ET)
        end = datetime.combine(day, session_close_time(day), ET) - timedelta(seconds=1)   # end is inclusive
        df = _get_bars(client, syms, TimeFrame.Minute, start, end, adjustment="raw")
        df = df.rename(columns={"symbol": "ticker"})
        for c in COLS:
            if c not in df.columns:
                df[c] = pd.NA
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        df[COLS].to_parquet(tmp, index=False)
        tmp.replace(path)
        if k % 50 == 0:
            logger.info("%d/%d sessions (last %s, %d symbols, %d bars)", k, len(days), day, len(syms), len(df))


if __name__ == "__main__":
    main()
