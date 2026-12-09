"""Fetch Alpaca SIP trades + NBBO quotes (raw tick history) for regular sessions, resumably.

Storage (immutable raw; an existing session is never refetched or overwritten):
    Data/research/sip_ticks/{SYMBOL}/{YYYY-MM-DD}_quotes.parquet   t, bp, bs, bx, ap, as, ax, c
    Data/research/sip_ticks/{SYMBOL}/{YYYY-MM-DD}_trades.parquet   t, p, s, x, c, i
    Data/research/sip_ticks/manifest.jsonl                          one line per completed session
Values are as Alpaca returns them: quotes are the NBBO, and their sizes are round lots at the single best venue
(not aggregate depth); `c` = condition codes joined into one string; trade `x` = reporting venue (`D` =
off-exchange TRF). Window: regular session [09:30, session close) ET.

Throttle (shared `throttle_http`): --rpm requests/min (default 120 of the 200/min account limit), dropping to
--market-rpm (default 10) on weekday market hours 08:00-17:00 ET and while a nightly/weekly data job holds
Data/runtime/live_data_jobs.lock, so live modules and pipelines keep their headroom.
Memory: pages stream into parquet row groups; a 10M-quote day never sits in memory as dicts.
Workers: --workers sessions in parallel (default 1). Measured 2026-12-03: one worker already runs near
the 120/min throttle (~1M quotes/min); 3 workers added only 429s. Extra workers help only on a slow link.

    .venv/bin/python -m scripts.research_data.fetch_sip_ticks --symbol SPY --dates-file <one ISO date per line>
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from core.API.Alpaca_API.core.config import AlpacaConfig
from core.calendar import is_trading_day, session_close_time
from scripts.research_data.fetch_research_bars_1d import REPO, throttle_http
from scripts.research_data.fetch_research_bars_1m_ext import pipeline_busy

ET = ZoneInfo("America/New_York")
OUT_DIR = REPO / "Data" / "research" / "sip_ticks"
URL = "https://data.alpaca.markets/v2/stocks/{sym}/{kind}"
ROW_GROUP = 200_000
SCHEMAS = {
    "quotes": pa.schema([("t", pa.timestamp("ns", tz="UTC")), ("bp", pa.float64()), ("bs", pa.float64()),
                         ("bx", pa.string()), ("ap", pa.float64()), ("as", pa.float64()), ("ax", pa.string()),
                         ("c", pa.string())]),
    "trades": pa.schema([("t", pa.timestamp("ns", tz="UTC")), ("p", pa.float64()), ("s", pa.float64()),
                         ("x", pa.string()), ("c", pa.string()), ("i", pa.int64())]),
}
logger = logging.getLogger("fetch_sip_ticks")
_MANIFEST_LOCK = threading.Lock()
_LOCAL = threading.local()


def _joined(c) -> str:
    return "".join(c) if isinstance(c, list) else str(c or "")


def to_table(kind: str, rows: list[dict]) -> pa.Table:
    """Alpaca JSON rows -> typed arrow table (schema fixed above)."""
    df = pd.DataFrame(rows)
    out = {"t": pd.to_datetime(df["t"], utc=True, format="ISO8601")}
    if kind == "quotes":
        for col in ("bp", "bs", "ap", "as"):
            out[col] = df[col].astype(float)
        out["bx"], out["ax"] = df["bx"].astype(str), df["ax"].astype(str)
    else:
        out["p"], out["s"] = df["p"].astype(float), df["s"].astype(float)
        out["x"] = df["x"].astype(str)
        out["i"] = df["i"].astype("int64")
    out["c"] = df["c"].map(_joined) if "c" in df else ""
    return pa.Table.from_pandas(pd.DataFrame(out), schema=SCHEMAS[kind], preserve_index=False)


def _get(session: requests.Session, url: str, params: dict) -> dict:
    for attempt in range(1, 9):
        try:
            r = session.get(url, params=params, timeout=60)
        except requests.RequestException as exc:
            logger.warning("network error (%s); retry %d", exc, attempt)
            time.sleep(5 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            logger.warning("HTTP %s; retry %d", r.status_code, attempt)
            time.sleep(10 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on {url} {params.get('start')} after repeated errors")


def fetch_kind(session: requests.Session, sym: str, kind: str, start: datetime, end: datetime,
               out_path: Path) -> tuple[int, int]:
    """Stream every page of one session into out_path (atomic rename). Returns (rows, pages)."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    writer, buf, rows, pages, tok = pq.ParquetWriter(tmp, SCHEMAS[kind]), [], 0, 0, None
    try:
        while True:
            params = {"start": start.isoformat(), "end": end.isoformat(), "feed": "sip", "limit": 10000}
            if tok:
                params["page_token"] = tok
            j = _get(session, URL.format(sym=sym, kind=kind), params)
            page = j.get(kind) or []
            buf.extend(page)
            rows, pages, tok = rows + len(page), pages + 1, j.get("next_page_token")
            if buf and (len(buf) >= ROW_GROUP or not tok):
                writer.write_table(to_table(kind, buf))
                buf = []
            if not tok:
                break
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()
    tmp.rename(out_path)
    return rows, pages


def session_paths(sym: str, day: date, out_dir: Path = OUT_DIR) -> dict[str, Path]:
    base = out_dir / sym.upper()
    return {k: base / f"{day.isoformat()}_{k}.parquet" for k in ("quotes", "trades")}


def fetch_session(session: requests.Session, sym: str, day: date, out_dir: Path = OUT_DIR) -> dict | None:
    if not is_trading_day(day):
        raise ValueError(f"{day} is not a trading day")
    if day >= date.today() - timedelta(days=1):
        raise ValueError(f"{day} is too recent for free-plan SIP history")
    paths = session_paths(sym, day, out_dir)
    if all(p.exists() for p in paths.values()):
        return None
    paths["quotes"].parent.mkdir(parents=True, exist_ok=True)
    start = datetime.combine(day, dtime(9, 30), ET)
    end = datetime.combine(day, session_close_time(day), ET)
    t0, info = time.time(), {"symbol": sym.upper(), "session": day.isoformat(), "feed": "sip",
                             "window_et": [start.isoformat(), end.isoformat()]}
    for kind, path in paths.items():
        if path.exists():
            continue
        rows, pages = fetch_kind(session, sym.upper(), kind, start, end, path)
        info[f"{kind}_rows"], info[f"{kind}_pages"] = rows, pages
    info["seconds"] = round(time.time() - t0, 1)
    info["fetched_at"] = datetime.now(ET).isoformat()
    with _MANIFEST_LOCK, open(out_dir / "manifest.jsonl", "a") as fh:
        fh.write(json.dumps(info) + "\n")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--dates-file", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--rpm", type=int, default=120)
    ap.add_argument("--market-rpm", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    days = [date.fromisoformat(x.strip()) for x in args.dates_file.read_text().split() if x.strip()]
    throttle_http(args.rpm, market_per_minute=args.market_rpm, busy=pipeline_busy)
    cfg = AlpacaConfig.from_env(str(REPO / ".env"))
    headers = {"APCA-API-KEY-ID": cfg.key_id, "APCA-API-SECRET-KEY": cfg.secret_key}

    def one(item: tuple[int, date]) -> bool:
        i, day = item
        if not hasattr(_LOCAL, "session"):  # requests.Session is not shared across threads
            _LOCAL.session = requests.Session()
            _LOCAL.session.headers.update(headers)
        info = fetch_session(_LOCAL.session, args.symbol, day, args.out)
        logger.info("%s %s [%d/%d] %s", args.symbol, day, i, len(days),
                    "cached" if info is None else
                    f"quotes {info.get('quotes_rows', 0):,} trades {info.get('trades_rows', 0):,} ({info['seconds']}s)")
        return info is not None

    # All workers share the one process-wide throttle (see the module docstring on when workers help).
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        done = sum(pool.map(one, enumerate(days, 1)))
    logger.info("complete: %d fetched, %d already present", done, len(days) - done)


if __name__ == "__main__":
    main()
