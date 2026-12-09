"""Market and macro inputs for the FOMC study (raw, cached, never overwritten).

1. Databento GLBX.MDP3 ohlcv-1m for ES.v.0, ZN.v.0, ZT.v.0 (front by volume) and ZQ.c.0, ZQ.c.1 (fed funds
   futures, current and next month by expiry). Window per event: [prior calendar day 20:00 UTC, event day 21:15 UTC),
   which covers the prior 16:00 ET close through the event-day close. GLBX starts 2010-06-06, so events before that are
   skipped. A free get_cost check runs first, and the fetch refuses if the total exceeds --max-usd.
   Files: Data/research/databento/GLBX.MDP3/ohlcv-1m/FOMC/{date}.dbn.zst; ledger Data/research/databento/manifest_ohlcv.jsonl
2. FRED (latest vintage unless noted): DFEDTARU, DFEDTARL, DGS2, CPIAUCNS, UNRATE; FEDTARMD (median fed funds
   projection) for every SEP vintage. Cached under Data/research/fomc/raw/fred/.

    PYTHONPATH=. .venv/bin/python research/fomc_reaction_2026-12-08/02_fetch.py --max-usd 2.5
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import databento as db
import pandas as pd
import requests

from core.API.Alpaca_API.core.config import _read_env_file

REPO = Path(__file__).resolve().parents[2]
EVENTS = REPO / "Data" / "research" / "fomc" / "events.parquet"
DBN_DIR = REPO / "Data" / "research" / "databento" / "GLBX.MDP3" / "ohlcv-1m" / "FOMC"
LEDGER = REPO / "Data" / "research" / "databento" / "manifest_ohlcv.jsonl"
FRED_DIR = REPO / "Data" / "research" / "fomc" / "raw" / "fred"
SYMBOLS = {"continuous": ["ES.v.0", "ZN.v.0", "ZT.v.0", "ZQ.c.0", "ZQ.c.1"]}
FRED_SERIES = ["DFEDTARU", "DFEDTARL", "DGS2", "CPIAUCNS", "UNRATE"]


def window(d: pd.Timestamp) -> tuple[str, str]:
    return ((d - pd.Timedelta(days=1)).strftime("%Y-%m-%dT20:00"), d.strftime("%Y-%m-%dT21:15"))


def fetch_bars(max_usd: float) -> None:
    env = _read_env_file(REPO / ".env")
    client = db.Historical(env["DATABENTO_API_KEY"].strip())
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["date"] >= "2010-06-08"]
    todo = [d for d in ev["date"] if not (DBN_DIR / f"{d.date()}.dbn.zst").exists()]
    quotes = {}
    for d in todo:
        s, e = window(d)
        quotes[d] = client.metadata.get_cost(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=SYMBOLS["continuous"],
                                             stype_in="continuous", start=s, end=e)
    total = sum(quotes.values())
    print(f"{len(todo)} events to fetch, quoted ${total:.2f}")
    if total > max_usd:
        raise SystemExit(f"quote ${total:.2f} exceeds --max-usd {max_usd}")
    DBN_DIR.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(todo, 1):
        s, e = window(d)
        path = DBN_DIR / f"{d.date()}.dbn.zst"
        part = path.with_suffix(".part")
        t0 = time.time()
        client.timeseries.get_range(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=SYMBOLS["continuous"],
                                    stype_in="continuous", start=s, end=e, path=part)
        part.rename(path)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"dataset": "GLBX.MDP3", "schema": "ohlcv-1m", "symbol": ",".join(SYMBOLS["continuous"]),
                                "stype_in": "continuous", "session": str(d.date()), "window_utc": [s, e],
                                "quoted_usd": quotes[d], "file_bytes": path.stat().st_size,
                                "seconds": round(time.time() - t0, 1), "study": "fomc_reaction_2026-12-08",
                                "fetched_at": datetime.now(timezone.utc).isoformat()}) + "\n")
        if i % 20 == 0:
            print(f"  {i}/{len(todo)}")


def fred(path: str, **params) -> dict:
    key = _read_env_file(REPO / ".env")["FRED_API_KEY"].strip()
    for attempt in range(5):
        r = requests.get(f"https://api.stlouisfed.org/fred/{path}", params={**params, "api_key": key,
                                                                            "file_type": "json"}, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return {}


def fetch_fred() -> None:
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = "20261208"
    for sid in FRED_SERIES:
        out = FRED_DIR / f"{sid}_{stamp}.parquet"
        if out.exists():
            continue
        obs = fred("series/observations", series_id=sid, observation_start="2000-01-01")["observations"]
        pd.DataFrame(obs)[["date", "value"]].to_parquet(out, index=False)
        print(sid, len(obs))
    out = FRED_DIR / f"FEDTARMD_vintages_{stamp}.parquet"
    if not out.exists():
        vint = fred("series/vintagedates", series_id="FEDTARMD")["vintage_dates"]
        rows = []
        for v in vint:
            for o in fred("series/observations", series_id="FEDTARMD", realtime_start=v, realtime_end=v)["observations"]:
                rows.append({"vintage": v, "year": o["date"][:4], "value": o["value"]})
            time.sleep(0.3)
        pd.DataFrame(rows).to_parquet(out, index=False)
        print("FEDTARMD vintages", len(vint))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-usd", type=float, required=True)
    args = ap.parse_args()
    fetch_fred()
    fetch_bars(args.max_usd)


if __name__ == "__main__":
    main()
