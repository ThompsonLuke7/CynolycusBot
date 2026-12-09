"""How deep is the Schwab book we record? Per symbol and service for one recorded day:
messages and updates per minute, price levels per side, how far the deepest level sits from the inside quote
(cents and bp), and how many venues quote each level. Answers "can we see levels further out than the top
of book?" from data, not from documentation.

Reads Data/stream_recordings/schwab/{day}/{NASDAQ_BOOK,NYSE_BOOK}.jsonl[.gz]. Regular session only (09:30-16:00 ET).
Book messages are snapshots of the levels Schwab sends: each content row has BIDS/ASKS lists of
{BID_PRICE|ASK_PRICE, TOTAL_VOLUME, NUM_BIDS|NUM_ASKS, BIDS|ASKS: [{EXCHANGE, *_VOLUME, SEQUENCE}]}.

    .venv/bin/python research/order_flow_2026-12-02/04_book_depth_summary.py --day 2026-12-03
"""
from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / "Data" / "stream_recordings" / "schwab"
ET = ZoneInfo("America/New_York")


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def book_rows(day: str, service: str) -> pd.DataFrame:
    path = next((p for p in (REC / day / f"{service}.jsonl", REC / day / f"{service}.jsonl.gz") if p.exists()), None)
    if path is None:
        return pd.DataFrame()
    rows = []
    with _open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            ts = datetime.fromtimestamp(rec["recv_ns"] / 1e9, ET)
            if not dtime(9, 30) <= ts.time() < dtime(16, 0):
                continue
            for c in rec.get("content") or []:
                bids, asks = c.get("BIDS") or [], c.get("ASKS") or []
                if not bids or not asks:
                    continue
                bp = [b["BID_PRICE"] for b in bids]
                ap = [a["ASK_PRICE"] for a in asks]
                inside_b, inside_a = max(bp), min(ap)
                mid = (inside_b + inside_a) / 2
                rows.append({"symbol": c.get("key"), "ts": ts, "bid_levels": len(bids), "ask_levels": len(asks),
                             "bid_reach_c": 100 * (inside_b - min(bp)), "ask_reach_c": 100 * (max(ap) - inside_a),
                             "reach_bp": 1e4 * max(inside_b - min(bp), max(ap) - inside_a) / mid,
                             "venues_per_level": np.mean([len(x.get("BIDS") or x.get("ASKS") or [])
                                                          for x in bids + asks]),
                             "shares_shown": sum(x.get("TOTAL_VOLUME", 0) for x in bids + asks)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    args = ap.parse_args()
    out = []
    for service in ("NASDAQ_BOOK", "NYSE_BOOK"):
        df = book_rows(args.day, service)
        if df.empty:
            print(f"{service}: no regular-session book rows on {args.day}")
            continue
        span_min = max((df["ts"].max() - df["ts"].min()).total_seconds() / 60, 1)
        g = df.groupby("symbol").agg(
            updates=("ts", "size"), bid_levels_med=("bid_levels", "median"), bid_levels_max=("bid_levels", "max"),
            ask_levels_med=("ask_levels", "median"), ask_levels_max=("ask_levels", "max"),
            bid_reach_c_med=("bid_reach_c", "median"), ask_reach_c_med=("ask_reach_c", "median"),
            reach_bp_med=("reach_bp", "median"), reach_bp_p90=("reach_bp", lambda v: v.quantile(0.9)),
            venues_per_level=("venues_per_level", "median"), shares_shown_med=("shares_shown", "median"))
        g["updates_per_min"] = g["updates"] / span_min
        g.insert(0, "service", service)
        out.append(g.reset_index())
    if out:
        res = pd.concat(out, ignore_index=True)
        pd.set_option("display.width", 250)
        print(res.round(2).to_string(index=False))
        res.to_csv(Path(__file__).resolve().parent / "outputs" / f"book_depth_{args.day}.csv", index=False)


if __name__ == "__main__":
    main()
