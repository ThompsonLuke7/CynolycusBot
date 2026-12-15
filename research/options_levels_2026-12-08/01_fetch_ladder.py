"""Fetch SPY option-ladder inputs from Databento OPRA.PILLAR, one session at a time (raw, immutable, free quote first).

Contracts per session (ex ante: nothing from the session itself is used):
    expiries  the next --dte-max+1 weekdays from the session, as the live dealer runner's trading_expiration_buckets
              (a weekday with no listed expiry simply has no contracts; unresolved symbols are dropped by Databento)
    strikes   every whole-dollar strike within +-half_width of the prior session's SPY close (SIP minute store)
    symbols   OSI raw symbols, e.g. "SPY   260729C00630000"
Schemas:
    definition, statistics   [session 00:00 UTC, session 16:15 ET)   statistics carries the morning open interest
    cbbo-1m                  [--q-start ET, --q-end ET)              consolidated best bid/offer per minute
Files: Data/research/databento/OPRA.PILLAR/{schema}/SPY_{tag}/{date}.dbn.zst (never overwritten; .part then rename)
Ledger: Data/research/databento/manifest_opra.jsonl (one line per completed file)

    .venv/bin/python research/options_levels_2026-12-08/01_fetch_ladder.py --dates-file F --tag ladder          # free quote
    .venv/bin/python research/options_levels_2026-12-08/01_fetch_ladder.py --dates-file F --tag ladder --download --max-usd 1
"""
from __future__ import annotations

import argparse
import json
import time as _time
import warnings
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO))
from scripts.research_data.fetch_databento import load_key  # noqa: E402
from strategies.dealer_positioning.chain import trading_expiration_buckets  # noqa: E402

ET = ZoneInfo("America/New_York")
DATASET = "OPRA.PILLAR"
OUT = REPO / "Data" / "research" / "databento" / DATASET
LEDGER = REPO / "Data" / "research" / "databento" / "manifest_opra.jsonl"
MINUTES = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"


def with_retry(fn, *args, tries: int = 6, **kwargs):
    """Retry Databento 5xx errors and dropped streams ("Response ended prematurely") with backoff; 4xx (402 etc.)
    raise at once. A retried download rewrites the .part file from the start."""
    for i in range(tries):
        try:
            return fn(*args, **kwargs)
        except db.common.error.BentoError as exc:
            if isinstance(exc, db.common.error.BentoClientError) or i == tries - 1:
                raise
            _time.sleep(15 * (i + 1))


def prior_close(day: date) -> float:
    """Last regular-session SPY close before `day` (SIP minute store, split-adjusted as stored)."""
    frames = []
    for months_back in (0, 1):
        m = (pd.Timestamp(day) - pd.DateOffset(months=months_back)).strftime("%Y-%m")
        f = MINUTES / f"{m}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f, columns=["timestamp", "close"]))
    if not frames:
        raise FileNotFoundError(f"no SPY minute file for {day}")
    b = pd.concat(frames)
    et = b["timestamp"].dt.tz_convert(ET)
    b = b[(et.dt.date < day) & (et.dt.strftime("%H:%M") <= "15:59") & (et.dt.strftime("%H:%M") >= "09:30")]
    if b.empty:
        raise ValueError(f"no prior session before {day}")
    return float(b.sort_values("timestamp")["close"].iloc[-1])


def ladder_symbols(day: date, half_width: int, dte_max: int, dte_min: int = 0) -> tuple[list[str], float]:
    pc = prior_close(day)
    center = int(round(pc))
    expiries = sorted(trading_expiration_buckets(day, range(dte_min, dte_max + 1)))
    syms = [f"SPY   {date.fromisoformat(e):%y%m%d}{cp}{k * 1000:08d}"
            for e in expiries for cp in "CP" for k in range(center - half_width, center + half_width + 1)]
    return syms, pc


def windows(day: date, schema: str, q_start: time, q_end: time) -> tuple[datetime, datetime]:
    if schema == "cbbo-1m":
        return (datetime.combine(day, q_start, ET).astimezone(timezone.utc),
                datetime.combine(day, q_end, ET).astimezone(timezone.utc))
    return (datetime.combine(day, time(0, 0), timezone.utc),
            datetime.combine(day, time(16, 15), ET).astimezone(timezone.utc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates-file", required=True, type=Path)
    ap.add_argument("--tag", required=True, help="contract-set label, e.g. ladder or fomc")
    ap.add_argument("--schemas", default="definition,statistics,cbbo-1m")
    ap.add_argument("--half-width", type=int, default=45)
    ap.add_argument("--dte-max", type=int, default=2)
    ap.add_argument("--dte-min", type=int, default=0, help="first weekday offset, e.g. 3 to add days 3-4 only")
    ap.add_argument("--q-start", default="09:30", type=time.fromisoformat)
    ap.add_argument("--q-end", default="16:00", type=time.fromisoformat)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--max-usd", type=float)
    args = ap.parse_args()
    if args.download and args.max_usd is None:
        raise SystemExit("--download needs --max-usd")
    days = [date.fromisoformat(x.strip()) for x in args.dates_file.read_text().split() if x.strip()]
    schemas = args.schemas.split(",")
    client = db.Historical(load_key())

    plan, total = [], 0.0
    for d in days:
        syms, pc = ladder_symbols(d, args.half_width, args.dte_max, args.dte_min)
        for s in schemas:
            path = OUT / s / f"SPY_{args.tag}" / f"{d.isoformat()}.dbn.zst"
            if path.exists():
                continue
            start, end = windows(d, s, args.q_start, args.q_end)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                usd = with_retry(client.metadata.get_cost, dataset=DATASET, schema=s, symbols=syms, stype_in="raw_symbol",
                                               start=start, end=end)
            plan.append((d, s, syms, pc, start, end, path, usd))
            total += usd
    by_schema = pd.DataFrame([(p[1], p[7]) for p in plan], columns=["schema", "usd"]).groupby("schema")["usd"].agg(
        ["count", "sum", "median", "max"]) if plan else "nothing to fetch"
    print(f"{len(days)} sessions, {len(plan)} files to fetch, quoted ${total:.3f}\n{by_schema}", flush=True)
    if not args.download:
        return
    if total > args.max_usd:
        raise SystemExit(f"quote ${total:.3f} exceeds --max-usd {args.max_usd}")
    for i, (d, s, syms, pc, start, end, path, usd) in enumerate(plan, 1):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        t0 = _time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with_retry(client.timeseries.get_range, dataset=DATASET, schema=s, symbols=syms, stype_in="raw_symbol",
                                        start=start, end=end, path=part)
        part.rename(path)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"dataset": DATASET, "schema": s, "tag": args.tag, "session": d.isoformat(),
                                "n_symbols": len(syms), "prior_close": pc, "half_width": args.half_width,
                                "dte_max": args.dte_max, "dte_min": args.dte_min, "window_utc": [start.isoformat(), end.isoformat()],
                                "quoted_usd": usd, "file_bytes": path.stat().st_size,
                                "warnings": [str(w.message)[:200] for w in caught][:3],
                                "seconds": round(_time.time() - t0, 1), "study": "options_levels_2026-12-08",
                                "fetched_at": datetime.now(timezone.utc).isoformat()}) + "\n")
        if i % 25 == 0 or i == len(plan):
            print(f"  {i}/{len(plan)} files", flush=True)


if __name__ == "__main__":
    main()
