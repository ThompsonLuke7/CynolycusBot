"""Fetch Databento historical data (raw DBN) one session at a time, with a free cost check first.

Storage (immutable raw; an existing file is never refetched or overwritten):
    Data/research/databento/{DATASET}/{schema}/{SYMBOL}/{YYYY-MM-DD}.dbn.zst   bytes exactly as Databento streams them
    Data/research/databento/manifest.jsonl                                      one line per completed file
    Data/research/databento/cost_reports/*.csv                                  one row per session per cost check

Window per session: [00:00 UTC on the session date, --end-et ET on the session date). For GLBX.MDP3 MBO,
00:00 UTC is where Databento puts the start-of-day book snapshot (records flagged F_SNAPSHOT), so a later
start has no book to rebuild from. 00:00 UTC is 19:00 ET (EST) / 20:00 ET (EDT) the evening before, so the
window includes that overnight session. Default --end-et 16:15 ET covers the equity close.

Symbols default to Databento continuous symbology: ES.v.0 = front ES contract by volume. The contract each
session resolves to (e.g. ESH2) comes from the free symbology call and is written to the report and manifest.

Modes:
    cost (default)  free metadata calls only: billable bytes and USD per session. Nothing is billed.
    --download      prices the sessions not yet on disk, refuses if the total exceeds --max-usd, then streams
                    each one to a .part file and renames it when complete.

    .venv/bin/python -m scripts.research_data.fetch_databento --dates-file <one ISO date per line>
    .venv/bin/python -m scripts.research_data.fetch_databento --dates-file F --limit 5 --download --max-usd 10
"""
from __future__ import annotations

import argparse
import json
import logging
import time as _time
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from core.API.Alpaca_API.core.config import _read_env_file
from core.calendar import is_trading_day
from scripts.research_data.fetch_research_bars_1d import REPO

ET = ZoneInfo("America/New_York")
OUT_DIR = REPO / "Data" / "research" / "databento"
logger = logging.getLogger("fetch_databento")


def load_key(env_path: Path = REPO / ".env") -> str:
    key = _read_env_file(env_path).get("DATABENTO_API_KEY", "").strip()
    if not key.startswith("db-"):
        raise RuntimeError(f"DATABENTO_API_KEY missing or malformed in {env_path}")
    return key


def session_window(day: date, end_et: time) -> tuple[datetime, datetime]:
    """[00:00 UTC on `day`, end_et ET on `day`) as UTC datetimes."""
    if not is_trading_day(day):
        raise ValueError(f"{day} is not a trading day")
    if day >= date.today():
        raise ValueError(f"{day} is not a completed session")
    start = datetime.combine(day, time(0, 0), timezone.utc)
    end = datetime.combine(day, end_et, ET).astimezone(timezone.utc)
    return start, end


def out_path(day: date, dataset: str, schema: str, symbol: str, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / dataset / schema / symbol / f"{day.isoformat()}.dbn.zst"


def _retry(fn, *args, **kwargs):
    """Retry rate-limit (429) and server (5xx) errors with backoff; anything else raises at once."""
    for attempt in range(1, 7):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # databento raises BentoClientError / BentoServerError with http_status
            status = getattr(exc, "http_status", None)
            if attempt == 6 or not (status == 429 or (status or 0) >= 500):
                raise
            wait = min(60, 2 ** attempt)
            logger.warning("HTTP %s, retry %d in %ss", status, attempt, wait)
            _time.sleep(wait)


def _on(intervals: list[dict], d: date, what: str) -> str:
    hits = [iv["s"] for iv in intervals if date.fromisoformat(iv["d0"]) <= d < date.fromisoformat(iv["d1"])]
    if len(hits) != 1:
        raise RuntimeError(f"{what} on {d}: expected one mapping, symbology returned {hits}")
    return hits[0]


def resolve_contracts(client, dataset: str, symbol: str, stype_in: str, days: list[date]) -> dict[date, str]:
    """Free symbology calls: session date -> raw contract symbol (e.g. ES.v.0 -> ESH2).

    GLBX.MDP3 refuses continuous -> raw_symbol directly, so resolve continuous -> instrument_id, then
    instrument_id -> raw_symbol."""
    if stype_in == "raw_symbol":
        return {d: symbol for d in days}
    span = dict(dataset=dataset, start_date=min(days), end_date=max(days) + timedelta(days=1))
    ids = _retry(client.symbology.resolve, symbols=[symbol], stype_in=stype_in, stype_out="instrument_id",
                 **span).get("result", {}).get(symbol, [])
    id_by_day = {d: _on(ids, d, symbol) for d in days}
    names = _retry(client.symbology.resolve, symbols=sorted(set(id_by_day.values())), stype_in="instrument_id",
                   stype_out="raw_symbol", **span).get("result", {})
    return {d: _on(names.get(i, []), d, f"instrument {i}") for d, i in id_by_day.items()}


def price_sessions(client, days: list[date], dataset: str, schema: str, symbol: str, stype_in: str,
                   end_et: time, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    """One row per session: window, contract, billable bytes, USD (free metadata calls), already on disk."""
    contracts = resolve_contracts(client, dataset, symbol, stype_in, days)
    rows = []
    for i, d in enumerate(days, 1):
        start, end = session_window(d, end_et)
        q = dict(dataset=dataset, symbols=[symbol], schema=schema, stype_in=stype_in, start=start, end=end)
        nbytes = _retry(client.metadata.get_billable_size, **q)
        usd = _retry(client.metadata.get_cost, **q)
        rows.append({"session": d.isoformat(), "contract": contracts[d], "start_utc": start.isoformat(),
                     "end_utc": end.isoformat(), "billable_bytes": int(nbytes), "usd": float(usd),
                     "on_disk": out_path(d, dataset, schema, symbol, out_dir).exists()})
        if i % 20 == 0:
            logger.info("priced %d/%d sessions", i, len(days))
    return pd.DataFrame(rows)


def download_sessions(client, report: pd.DataFrame, dataset: str, schema: str, symbol: str, stype_in: str,
                      max_usd: float, out_dir: Path = OUT_DIR) -> int:
    """Stream every priced session not on disk; refuse up front if their total exceeds max_usd."""
    todo = report[~report["on_disk"]]
    total = float(todo["usd"].sum())
    if total > max_usd:
        raise RuntimeError(f"{len(todo)} sessions cost ${total:.2f}, above --max-usd {max_usd:.2f}; nothing fetched")
    for n, r in enumerate(todo.itertuples(index=False), 1):
        day = date.fromisoformat(r.session)
        path = out_path(day, dataset, schema, symbol, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.unlink(missing_ok=True)  # leftover of an interrupted stream; never a completed file
        t0 = _time.time()
        try:
            client.timeseries.get_range(dataset=dataset, symbols=[symbol], schema=schema, stype_in=stype_in,
                                        start=r.start_utc, end=r.end_utc, path=part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.rename(path)
        info = {"dataset": dataset, "schema": schema, "symbol": symbol, "stype_in": stype_in,
                "contract": r.contract, "session": r.session, "window_utc": [r.start_utc, r.end_utc],
                "billable_bytes": r.billable_bytes, "quoted_usd": r.usd, "file_bytes": path.stat().st_size,
                "seconds": round(_time.time() - t0, 1), "fetched_at": datetime.now(ET).isoformat()}
        with open(out_dir / "manifest.jsonl", "a") as fh:
            fh.write(json.dumps(info) + "\n")
        logger.info("%s %s [%d/%d] %s %.2f GB billable, $%.2f (%ss)", symbol, r.session, n, len(todo),
                    r.contract, r.billable_bytes / 1e9, r.usd, info["seconds"])
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dates-file", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="only the first N dates of the file (pilot)")
    ap.add_argument("--dataset", default="GLBX.MDP3")
    ap.add_argument("--schema", default="mbo")
    ap.add_argument("--symbol", default="ES.v.0")
    ap.add_argument("--stype-in", default="continuous")
    ap.add_argument("--end-et", default="16:15", type=time.fromisoformat)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--download", action="store_true", help="fetch (billed); default is the free cost check")
    ap.add_argument("--max-usd", type=float, help="required with --download: refuse if the total exceeds it")
    args = ap.parse_args()
    if args.download and args.max_usd is None:
        ap.error("--download needs --max-usd")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import databento

    days = [date.fromisoformat(x.strip()) for x in args.dates_file.read_text().split() if x.strip()]
    days = days[: args.limit] if args.limit else days
    client = databento.Historical(load_key())
    report = price_sessions(client, days, args.dataset, args.schema, args.symbol, args.stype_in, args.end_et,
                            args.out)
    rep_dir = args.out / "cost_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ET).strftime("%Y%m%dT%H%M")
    rep_path = rep_dir / f"{args.dataset}_{args.schema}_{args.symbol}_{args.dates_file.stem}_{stamp}.csv"
    report.to_csv(rep_path, index=False)
    missing = report[~report["on_disk"]]
    logger.info("%d sessions: %.1f GB billable, $%.2f total (median $%.2f, max $%.2f); %d not on disk = $%.2f",
                len(report), report["billable_bytes"].sum() / 1e9, report["usd"].sum(), report["usd"].median(),
                report["usd"].max(), len(missing), missing["usd"].sum())
    logger.info("report: %s", rep_path)
    if args.download:
        n = download_sessions(client, report, args.dataset, args.schema, args.symbol, args.stype_in,
                              args.max_usd, args.out)
        logger.info("complete: %d fetched, %d already present", n, len(report) - n)


if __name__ == "__main__":
    main()
