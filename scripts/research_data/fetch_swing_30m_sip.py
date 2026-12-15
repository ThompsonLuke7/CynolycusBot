"""30m SIP bars for the swing_30m training universe, into a research store (user 2026-12-14: "update ... swing
30min to the full sip feed").

Same rule as the IEX training store (`strategies/multi_ticker_swing/live/feature_builder.fetch_research_bars_multi`,
`fetch_data.fetch_ticker`): Alpaca 30-minute bars, split adjustment, bars whose START is 09:30-16:00 ET inclusive
(`keep_regular_hours`). Only the feed differs: SIP (every US venue) instead of IEX (one venue, 1-6% of volume).
The IEX store `strategies/multi_ticker_swing/data/raw/30m` is what live reads and is not touched.

Cost: Alpaca pages intraday bars by the underlying traded minutes (~10k a page, any bar size;
reference_alpaca_intraday_paging), measured 2026-12-14 at ~0.76 requests per name-month, so ~63k requests for 1,152
names over 2021-2026. Paced at --per-minute (default 150 of the account's 200), paused on trading days 09:00-16:45 ET
(the live server's window) and while a nightly data job holds Data/runtime/live_data_jobs.lock. Resumable: a ticker
whose file exists is skipped, and files are written atomically per ticker.

Out: Data/research/bars_30m_sip_split/{TICKER}.parquet (index `timestamp` UTC; symbol, open, high, low, close, volume,
trade_count, vwap, as the IEX store), _manifest.json, _fetch.log.

    PYTHONPATH=. .venv/bin/python -m scripts.research_data.fetch_swing_30m_sip
    PYTHONPATH=. .venv/bin/python -m scripts.research_data.fetch_swing_30m_sip --tickers AAPL NVDA --out /tmp/x
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "Data" / "research" / "bars_30m_sip_split"
UNIVERSE = REPO / "Data" / "research" / "swing_30m_wide_20261214" / "universe.csv"
LOCK = REPO / "Data" / "runtime" / "live_data_jobs.lock"
URL = "https://data.alpaca.markets/v2/stocks/bars"
ET = ZoneInfo("America/New_York")
SIP_DELAY = timedelta(minutes=20)          # the free plan refuses the newest 15 minutes of SIP
LIVE_WINDOW = ((9, 0), (16, 45))           # trading-day ET window left to the live server
COLUMNS = ["symbol", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
FIELD = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trade_count", "vw": "vwap"}
VERSION = "swing-30m-sip-store@1"

log = logging.getLogger("fetch_swing_30m_sip")


def bars_frame(payload: dict[str, list[dict]]) -> pd.DataFrame:
    """Alpaca v2 multi-symbol bars JSON -> the IEX store's long frame (before the regular-hours filter)."""
    rows = [{"symbol": sym, "timestamp": b["t"], **{FIELD[k]: b.get(k) for k in FIELD}}
            for sym, bars in payload.items() for b in bars]
    if not rows:
        return pd.DataFrame(columns=["timestamp", *COLUMNS])
    f = pd.DataFrame(rows)
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
    for c in COLUMNS[1:]:
        f[c] = pd.to_numeric(f[c], errors="coerce").astype("float64")
    return f[["timestamp", *COLUMNS]]


def in_live_window(now: datetime, is_trading_day) -> bool:
    et = now.astimezone(ET)
    lo, hi = (et.replace(hour=h, minute=m, second=0, microsecond=0) for h, m in LIVE_WINDOW)
    return bool(is_trading_day(et.date())) and lo <= et < hi


class Pacer:
    """At most `per_minute` request starts per minute; waits out the live window and nightly data jobs."""

    def __init__(self, per_minute: float, respect_live: bool = True):
        self.gap = 60.0 / per_minute
        self.last = 0.0
        self.respect_live = respect_live

    def wait(self) -> None:
        from core.calendar import is_trading_day
        from scripts.research_data.fetch_research_bars_1m_ext import pipeline_busy

        while True:
            now = datetime.now(timezone.utc)
            if self.respect_live and in_live_window(now, is_trading_day):
                log.info("live window (trading day 09:00-16:45 ET): pausing 5 min")
                time.sleep(300)
                continue
            if pipeline_busy(LOCK):
                log.info("a nightly data job holds %s: pausing 2 min", LOCK.name)
                time.sleep(120)
                continue
            break
        dt = self.gap - (time.monotonic() - self.last)
        if dt > 0:
            time.sleep(dt)
        self.last = time.monotonic()


def fetch_batch(session, headers: dict, symbols: list[str], start: datetime, end: datetime, pacer: Pacer) -> tuple[pd.DataFrame, int]:
    """Every page of one multi-symbol request; returns (regular-hours frame, requests made)."""
    from core.API.Alpaca_API.market_data.fetch_intraday import keep_regular_hours

    frames, token, n, backoff = [], None, 0, 5.0
    while True:
        params = {"symbols": ",".join(symbols), "timeframe": "30Min", "start": start.isoformat().replace("+00:00", "Z"),
                  "end": end.isoformat().replace("+00:00", "Z"), "adjustment": "split", "feed": "sip", "limit": 10000}
        if token:
            params["page_token"] = token
        pacer.wait()
        r = session.get(URL, headers=headers, params=params, timeout=90)
        n += 1
        if r.status_code == 429 or r.status_code >= 500:
            log.warning("HTTP %s on %s..: backing off %.0f s", r.status_code, symbols[0], backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 300.0)
            continue
        r.raise_for_status()
        backoff = 5.0
        body = r.json()
        frames.append(bars_frame(body.get("bars") or {}))
        token = body.get("next_page_token")
        if not token:
            break
    f = pd.concat(frames, ignore_index=True) if frames else bars_frame({})
    return keep_regular_hours(f), n


def write_ticker(out: Path, ticker: str, f: pd.DataFrame) -> int:
    g = f[f["symbol"] == ticker].drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    g = g.set_index("timestamp")[COLUMNS]
    tmp = out / f".{ticker}.parquet.tmp"
    g.to_parquet(tmp, compression="zstd")
    tmp.replace(out / f"{ticker}.parquet")
    return len(g)


def main(argv: list[str] | None = None) -> None:
    import requests

    from core.API.Alpaca_API.core.config import AlpacaConfig

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--universe", type=Path, default=UNIVERSE)
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None, help="ISO time; default now minus 20 minutes")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--per-minute", type=float, default=150.0)
    ap.add_argument("--ignore-live-window", action="store_true", help="tests only")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "_fetch.log")])
    tickers = args.tickers or pd.read_csv(args.universe)["ticker"].astype(str).tolist()
    start = pd.Timestamp(args.start, tz=ET).tz_convert("UTC").to_pydatetime()
    end = (pd.Timestamp(args.end).tz_convert("UTC").to_pydatetime() if args.end
           else datetime.now(timezone.utc) - SIP_DELAY)
    todo = [t for t in tickers if not (args.out / f"{t}.parquet").exists()]
    log.info("%d tickers, %d already done, %d to fetch, %s..%s", len(tickers), len(tickers) - len(todo), len(todo),
             start.date(), end.isoformat())
    cfg = AlpacaConfig.from_env()
    headers = {"APCA-API-KEY-ID": cfg.key_id, "APCA-API-SECRET-KEY": cfg.secret_key}
    pacer = Pacer(args.per_minute, respect_live=not args.ignore_live_window)
    manifest_path = args.out / "_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "version": VERSION, "feed": "sip", "adjustment": "split", "timeframe": "30Min",
        "rule": "bar start 09:30-16:00 ET inclusive (keep_regular_hours)", "start": str(start.date()),
        "universe": str(args.universe.relative_to(REPO)) if args.universe.is_relative_to(REPO) else str(args.universe),
        "tickers": {}, "no_bars": []}
    t0, total_req = time.time(), 0
    with requests.Session() as s:
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            f, n = fetch_batch(s, headers, batch, start, end, pacer)
            total_req += n
            for t in batch:
                if (f["symbol"] == t).any():
                    rows = write_ticker(args.out, t, f)
                    manifest["tickers"][t] = {"rows": rows, "end": end.isoformat()}
                else:
                    manifest["no_bars"] = sorted(set(manifest["no_bars"]) | {t})
            manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=1))
            done = i + len(batch)
            rate = total_req / max(time.time() - t0, 1) * 60
            log.info("batch %d/%d done (%s..%s): %d requests, %.0f req/min, %d/%d tickers", i // args.batch + 1,
                     -(-len(todo) // args.batch), batch[0], batch[-1], n, rate, done, len(todo))
    log.info("finished: %d requests in %.0f min; %d tickers without bars: %s", total_req, (time.time() - t0) / 60,
             len(manifest["no_bars"]), manifest["no_bars"][:20])


if __name__ == "__main__":
    main()
