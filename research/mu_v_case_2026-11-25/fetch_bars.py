"""Fetch 1-minute SIP bars (raw, extended hours) for MU, AI peers, a non-AI control group and the indexes,
2026-11-23 .. 2026-11-30, for the MU V-reversal case study (README.md in this folder).

Immutable output: Data/research/case_studies/mu_20261125/bars_1m.parquet (refuses to overwrite).
    PYTHONPATH=. .venv/bin/python research/mu_v_case_2026-11-25/fetch_bars.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from alpaca.data.enums import Adjustment, DataFeed  # noqa: E402
from alpaca.data.historical import StockHistoricalDataClient  # noqa: E402
from alpaca.data.requests import StockBarsRequest  # noqa: E402
from alpaca.data.timeframe import TimeFrame  # noqa: E402

from core.API.Alpaca_API.core.config import AlpacaConfig  # noqa: E402

ET = ZoneInfo("America/New_York")
OUT = REPO / "Data" / "research" / "case_studies" / "mu_20261125" / "bars_1m.parquet"
AI = ["MU", "NVDA", "AMD", "AVGO", "TSM", "SNDK", "WDC", "STX", "LRCX", "AMAT", "KLAC", "MRVL", "INTC", "ARM",
      "DELL", "SMCI", "ORCL", "PLTR", "CRWV", "NBIS", "VRT", "ANET", "META", "MSFT", "GOOGL", "AMZN"]
CONTROL = ["AAPL", "JPM", "WMT", "UNH", "XOM", "COST", "LLY", "PG", "KO", "HD"]
INDEX = ["SPY", "QQQ", "IWM", "SMH", "DIA", "XLP", "XLU", "TLT", "GLD"]
START = datetime(2026, 11, 23, 4, 0, tzinfo=ET)
END = datetime(2026, 11, 30, 20, 0, tzinfo=ET)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    cfg = AlpacaConfig.from_env()
    client = StockHistoricalDataClient(api_key=cfg.key_id, secret_key=cfg.secret_key)
    syms = AI + CONTROL + INDEX
    resp = client.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Minute, start=START,
                                                  end=END, adjustment=Adjustment.RAW, feed=DataFeed.SIP, limit=None))
    df = resp.df.reset_index()
    df["group"] = df["symbol"].map({**{s: "ai" for s in AI}, **{s: "control" for s in CONTROL},
                                    **{s: "index" for s in INDEX}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(df.groupby("symbol").size().describe(), df["timestamp"].min(), df["timestamp"].max())


if __name__ == "__main__":
    main()
