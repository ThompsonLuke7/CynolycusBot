"""Descriptive check (2026-12-04): did the Congress copy-trading ETFs beat simply holding the index?

    .venv/bin/python research/fundamentals_2026-12-01/17_congress_etf_check.py > research/fundamentals_2026-12-01/17_results.txt

User: "why do congress people literally have copytraders made for them like the pelosi tracker?" NANC (Democratic) and
KRUZ (Republican) are ETFs that buy what members of Congress disclose (the disclosures arrive up to 45 days late).
Compares their total return (adjusted daily bars from Alpaca, dividends and splits included) with SPY and QQQ from
their common first full month, and regresses NANC's daily returns on SPY and QQQ to separate a tech tilt from skill.
Data request: Alpaca stock bars, daily, adjustment=all, SIP feed. Nothing here is a trading signal.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]
TICKERS = ["NANC", "KRUZ", "SPY", "QQQ"]


def main() -> None:
    load_dotenv(REPO / ".env")
    client = StockHistoricalDataClient(os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"])
    req = StockBarsRequest(symbol_or_symbols=TICKERS, timeframe=TimeFrame.Day, start=datetime(2023, 2, 1),
                           end=datetime(2026, 12, 3), adjustment=Adjustment.ALL, feed=DataFeed.SIP)
    df = client.get_stock_bars(req).df.reset_index()
    px = df.pivot(index="timestamp", columns="symbol", values="close")
    px.index = pd.to_datetime(px.index).tz_convert("America/New_York").tz_localize(None).normalize()
    for etf in ("NANC", "KRUZ"):
        sub = px[[etf, "SPY", "QQQ"]].dropna()
        start = sub.index[sub.index >= (sub.index.min() + pd.offsets.MonthBegin(1))][0]
        sub = sub.loc[start:]
        yrs = (sub.index[-1] - sub.index[0]).days / 365.25
        print(f"\n{etf}: {sub.index[0].date()}..{sub.index[-1].date()} ({yrs:.2f} years, {len(sub)} sessions; "
              f"its bars end here)")
        tot = sub.iloc[-1] / sub.iloc[0] - 1
        cagr = (1 + tot) ** (1 / yrs) - 1
        vol = np.log(sub).diff().std() * np.sqrt(252)
        dd = (sub / sub.cummax() - 1).min()
        for t in sub.columns:
            print(f"  {t:<5} total {tot[t]:+.1%}  per year {cagr[t]:+.1%}  volatility {vol[t]:.1%}  worst drawdown {dd[t]:.1%}")
        by_year = sub.groupby(sub.index.year).apply(lambda g: g.iloc[-1] / g.iloc[0] - 1)
        print("  calendar-year returns, % (partial first/last years):")
        print("  " + (100 * by_year).round(1).to_string().replace("\n", "\n  "))
        r = sub.pct_change().dropna()
        for bench in (["SPY"], ["QQQ"], ["SPY", "QQQ"]):
            X = np.column_stack([np.ones(len(r))] + [r[b_].to_numpy() for b_ in bench])
            beta, *_ = np.linalg.lstsq(X, r[etf].to_numpy(), rcond=None)
            res = r[etf].to_numpy() - X @ beta
            se = res.std(ddof=len(beta)) / np.sqrt(len(r))
            print(f"  {etf} on {'+'.join(bench):<8} alpha {beta[0] * 252:+.1%}/yr (t {beta[0] / se:+.1f})  betas "
                  + " ".join(f"{b_} {v:.2f}" for b_, v in zip(bench, beta[1:])))


if __name__ == "__main__":
    main()
