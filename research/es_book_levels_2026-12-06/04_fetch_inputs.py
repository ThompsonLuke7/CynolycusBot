"""Fetch the free inputs of the walls-at-levels test (Alpaca SIP, raw = unadjusted prices, consistent with strikes).

  * 1-minute bars 09:30-16:00 ET for SPY, VIXY and 15 ETFs (cross-market agreement), for the 62 test sessions
    (level_days.txt) and the 160 calibration sessions (../order_flow_2026-12-02/03_spy_sessions.txt; used only to set
    the trend/chop cut points of H5, never for outcomes).
  * SPY daily bars 2021-12-01..2026-12-04 (ATR14 and prior-day high/low/close).
Output (raw, never overwritten): Data/research/es_book_levels/minute_bars/{YYYY-MM-DD}.parquet and spy_daily_raw.parquet.

    .venv/bin/python research/es_book_levels_2026-12-06/04_fetch_inputs.py
"""
from __future__ import annotations

import sys
import time
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from core.API.Alpaca_API.core.config import AlpacaConfig  # noqa: E402
from core.calendar import session_close_time  # noqa: E402

ET = ZoneInfo("America/New_York")
OUT = ROOT / "Data" / "research" / "es_book_levels"
ETFS = ["QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC", "XLRE", "SMH"]
SYMBOLS = ["SPY", "VIXY"] + ETFS
URL = "https://data.alpaca.markets/v2/stocks/bars"
MIN_INTERVAL_S = 1.0  # ~60/min, leaving headroom for the SIP tick fetcher sharing the 200/min account limit


class Client:
    def __init__(self) -> None:
        cfg = AlpacaConfig.from_env(str(ROOT / ".env"))
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": cfg.key_id, "APCA-API-SECRET-KEY": cfg.secret_key})
        self.last = 0.0

    def bars(self, symbols: list[str], timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        rows, tok = [], None
        while True:
            p = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start.isoformat(),
                 "end": end.isoformat(), "adjustment": "raw", "feed": "sip", "limit": 10000}
            if tok:
                p["page_token"] = tok
            for attempt in range(8):
                wait = MIN_INTERVAL_S - (time.time() - self.last)
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
                r = self.s.get(URL, params=p, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            else:
                raise RuntimeError(f"Alpaca bars failed after retries: {r.status_code}")
            j = r.json()
            for sym, bs in (j.get("bars") or {}).items():
                rows += [{"symbol": sym, **b} for b in bs]
            tok = j.get("next_page_token")
            if not tok:
                break
        df = pd.DataFrame(rows).rename(columns={"t": "ts", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df[["symbol", "ts", "open", "high", "low", "close", "volume"]]


def main() -> None:
    test = (HERE / "level_days.txt").read_text().split()
    calib = (HERE.parent / "order_flow_2026-12-02" / "03_spy_sessions.txt").read_text().split()
    days = sorted({date.fromisoformat(d) for d in test + calib})
    c = Client()
    (OUT / "minute_bars").mkdir(parents=True, exist_ok=True)
    daily = OUT / "spy_daily_raw.parquet"
    if not daily.exists():
        d = c.bars(["SPY"], "1Day", datetime(2021, 12, 1, tzinfo=ET), datetime(2026, 12, 5, tzinfo=ET))
        d.to_parquet(daily, index=False)
        print(f"SPY daily: {len(d)} bars {d.ts.min().date()}..{d.ts.max().date()}")
    for i, d in enumerate(days, 1):
        path = OUT / "minute_bars" / f"{d.isoformat()}.parquet"
        if path.exists():
            continue
        start = datetime.combine(d, dtime(9, 30), ET)
        end = datetime.combine(d, session_close_time(d), ET)
        df = c.bars(SYMBOLS, "1Min", start, end)
        df = df[df.ts < pd.Timestamp(end)]
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(path)
        n = df.groupby("symbol").size()
        print(f"[{i}/{len(days)}] {d} SPY {n.get('SPY', 0)} VIXY {n.get('VIXY', 0)} ETFs min {n.reindex(ETFS).min()}", flush=True)


if __name__ == "__main__":
    main()
