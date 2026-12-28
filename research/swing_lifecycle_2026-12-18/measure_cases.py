"""Report frozen chart cases and illustrative underlying benchmarks."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from core.calendar import next_trading_day

HERE = Path(__file__).resolve().parent
SIP = Path("Data/research/bars_1m_ext_sip_adj/daily_raw")
DAILY = Path("Data/shared/bars/1d")
ET = "America/New_York"
COLUMNS = ["timestamp", "open", "high", "low", "close"]


@lru_cache(maxsize=None)
def prices(ticker):
    first = pd.read_parquet(SIP, columns=COLUMNS, filters=[
        ("symbol", "=", ticker), ("timestamp", ">=", pd.Timestamp("2026-05-01", tz="UTC")),
        ("timestamp", "<", pd.Timestamp("2026-12-01", tz="UTC")),
    ])
    last = pd.read_parquet(DAILY / f"{ticker}.parquet", columns=COLUMNS, filters=[
        ("timestamp", ">=", pd.Timestamp("2026-12-01", tz="UTC")),
        ("timestamp", "<", pd.Timestamp("2026-12-22", tz="UTC")),
    ])
    x = pd.concat([first, last], ignore_index=True)
    dates = x.pop("timestamp").dt.tz_convert(ET).dt.date
    if dates.duplicated().any() or x.isna().any().any():
        raise ValueError(f"nonunique or incomplete daily bars for {ticker}")
    return x.set_index(dates).sort_index()


def report():
    cases = pd.read_csv(HERE / "cases.csv", parse_dates=["chart_start", "chart_end", "anchor_date"])
    if cases.case_id.duplicated().any():
        raise ValueError("case IDs must be unique")
    rows = []
    for case in cases.itertuples():
        start, end = case.chart_start.date(), case.chart_end.date()
        x, peer = prices(case.ticker), prices(case.benchmark)
        if end > x.index.max() or end > peer.index.max():
            rows.append({"case": case.case_id, "status": "endpoint not available"})
            continue
        close = x.at[end, "close"]
        entry = next_trading_day(case.anchor_date.date()) if pd.notna(case.anchor_date) else None
        if entry is not None and entry <= end:
            path = x.loc[entry:end]
            anchor_open = x.at[entry, "open"]
        else:
            path, anchor_open = None, None
        rows.append({
            "case": case.case_id,
            "status": "complete",
            "chart_close_return_pct": 100 * (close / x.at[start, "close"] - 1),
            "peer_close_return_pct": 100 * (peer.at[end, "close"] / peer.at[start, "close"] - 1),
            "next_open_from_anchor_pct": 100 * (close / anchor_open - 1) if path is not None else None,
            "favorable_excursion_pct": 100 * (path.high.max() / anchor_open - 1) if path is not None else None,
            "adverse_excursion_pct": 100 * (path.low.min() / anchor_open - 1) if path is not None else None,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(report().round(2).to_string(index=False, na_rep="unknown"))
