"""Cash-dividend ex-dates for option-flow context, from Alpaca corporate actions (read-only).

Why: heavy in-the-money call volume on the last session before an ex-dividend date is mostly dividend
trading, not a directional bet. A call holder exercises early to collect the dividend when the dividend is
worth more than the call's remaining time value, and dividend-capture traders churn exactly those calls
that day (Hao, Kalay & Mayhew 2010, Review of Financial Studies, https://doi.org/10.1093/rfs/hhp058).
Example: UNH 2026-12-04, the session before its 2026-12-07 ex-date ($2.32), showed large deep-ITM call
volume followed by an open-interest collapse.

Source facts (probed 2026-12-08): GET /v1/corporate-actions?types=cash_dividend filters `start`/`end` on
the process (payment) date, not the ex-date, so a window of ex-dates needs a wider request window.
Declared dividends are listed ahead of their ex-date (WMT 2026-12-11 and MRK 2026-12-15 were already
present on 12-08). Rows whose symbol is a CUSIP (contains a digit) are dropped.

Cache: Data/options_flow/cash_dividends.parquet, one row per (symbol, ex_date, special) with the latest
fetch kept and its `fetched_at`. Refresh:

    .venv/bin/python -m signals.options_flow.dividends [--back-days 120 --ahead-days 150]
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from core.calendar.us_market_calendar import next_trading_day

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
PATH = REPO / "Data" / "options_flow" / "cash_dividends.parquet"
COLUMNS = ["symbol", "ex_date", "record_date", "payable_date", "rate", "special", "fetched_at"]
PAGE_LIMIT = 1000


def fetch_cash_dividends(client, start: date, end: date) -> pd.DataFrame:
    """Every cash dividend whose process date falls in [start, end], all symbols, paged."""
    rows: list[dict] = []
    token = None
    while True:
        params = {"types": "cash_dividend", "start": start.isoformat(), "end": end.isoformat(), "limit": PAGE_LIMIT}
        if token:
            params["page_token"] = token
        response = client.get_corporate_actions(**params)
        rows += (response.get("corporate_actions") or {}).get("cash_dividends") or []
        token = response.get("next_page_token")
        if not token:
            break
    frame = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "fetched_at"])
    frame = frame[~frame["symbol"].astype(str).str.contains(r"\d")].copy()
    frame["rate"] = pd.to_numeric(frame["rate"], errors="coerce")
    frame["special"] = frame["special"].fillna(False).astype(bool)
    frame["fetched_at"] = datetime.now(timezone.utc).isoformat()
    return frame.reset_index(drop=True)


def merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Union of fetches; a re-fetched (symbol, ex_date, special) keeps the latest row."""
    both = new if old is None or old.empty else pd.concat([old, new], ignore_index=True)
    both = both.sort_values("fetched_at", kind="stable")
    return both.drop_duplicates(["symbol", "ex_date", "special"], keep="last").sort_values(
        ["ex_date", "symbol"]).reset_index(drop=True)[COLUMNS]


def refresh(client, path: Path = PATH, *, back_days: int = 120, ahead_days: int = 150,
            today: date | None = None) -> pd.DataFrame:
    today = today or date.today()
    new = fetch_cash_dividends(client, today - timedelta(days=back_days), today + timedelta(days=ahead_days))
    old = pd.read_parquet(path) if path.exists() else None
    merged = merge(old, new)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    merged.to_parquet(tmp, index=False)
    tmp.replace(path)
    logger.info("cash dividends: fetched %d, cache %d rows (%s..%s)", len(new), len(merged),
                merged["ex_date"].min() if len(merged) else None, merged["ex_date"].max() if len(merged) else None)
    return merged


def ex_dividend_next_session(dividends: pd.DataFrame, symbols: pd.Series, days: pd.Series) -> pd.Series:
    """Total cash dividend whose ex-date is the next trading session after each row's day; NaN if none.

    The flow date is the last day a buyer still gets the dividend ("last cum-dividend day").
    """
    if dividends is None or dividends.empty:
        return pd.Series(float("nan"), index=symbols.index)
    per_day = dividends.groupby(["symbol", "ex_date"])["rate"].sum()
    nxt = {d: next_trading_day(pd.Timestamp(d).date()).isoformat() for d in pd.unique(days)}
    keys = list(zip(symbols.astype(str), days.map(nxt)))
    return pd.Series([per_day.get(k, float("nan")) for k in keys], index=symbols.index, dtype=float)


def dividend_play(option_type: pd.Series, strike: pd.Series, spot: pd.Series, mark: pd.Series,
                  ex_div_next: pd.Series) -> pd.Series:
    """In-the-money calls whose time value is below tomorrow's dividend: the early-exercise / dividend-trade
    profile, not a directional bet."""
    intrinsic = (spot - strike).clip(lower=0.0)
    time_value = mark - intrinsic
    return ((option_type == "C") & (intrinsic > 0) & ex_div_next.notna() & (time_value < ex_div_next)).fillna(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--back-days", type=int, default=120)
    ap.add_argument("--ahead-days", type=int, default=150)
    ap.add_argument("--path", type=Path, default=PATH)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

    merged = refresh(AlpacaOptionsClient(env_file=str(REPO / ".env"), timeout_sec=30), args.path,
                     back_days=args.back_days, ahead_days=args.ahead_days)
    print(f"{len(merged)} dividends in {args.path}")


if __name__ == "__main__":
    main()
