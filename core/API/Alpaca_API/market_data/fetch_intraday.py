from __future__ import annotations

import datetime as dt
import argparse
import os
from typing import Optional

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from ..core.config import AlpacaConfig
from core.shared_universe.delisted import is_delisted
from Data.load_data import get_ticker_raw_dir
from Data.retrieve_data import normalize_ticker


def keep_regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Intraday bars whose START is within 09:30-16:00 ET inclusive.

    Bars are stamped at their start, so hourly buckets keep 10:00-16:00: the 09:00
    bucket (which holds 09:30-10:00) is dropped and the 16:00 bucket (closing print plus
    after-hours to 17:00) is kept. Long-standing cache definition; models are trained on it.
    """
    if df is None or df.empty or "timestamp" not in df.columns:
        return df
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    ny = ts.dt.tz_convert("America/New_York")
    minutes = ny.dt.hour * 60 + ny.dt.minute
    return df.loc[ts.notna() & (minutes >= 570) & (minutes <= 960)].reset_index(drop=True)


def _parse_time(ts: dt.datetime | str) -> dt.datetime:
    """Ensure timezone-aware UTC datetime."""
    if isinstance(ts, dt.datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=dt.timezone.utc)
        return ts.astimezone(dt.timezone.utc)
    # assume ISO string; handle trailing Z
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(
        dt.timezone.utc
    )


def _to_timeframe(timeframe: str) -> TimeFrame:
    tf_val = timeframe.lower().rstrip("s")
    if tf_val.endswith("min"):
        minutes = int(tf_val.replace("min", "") or "1")
        return TimeFrame(minutes, TimeFrameUnit.Minute)
    if tf_val.endswith("hour"):
        hours = int(tf_val.replace("hour", "") or "1")
        return TimeFrame(hours, TimeFrameUnit.Hour)
    if tf_val.endswith("day"):
        days = int(tf_val.replace("day", "") or "1")
        return TimeFrame(days, TimeFrameUnit.Day)
    if tf_val.endswith("d"):
        days = int(tf_val.replace("d", "") or "1")
        return TimeFrame(days, TimeFrameUnit.Day)
    raise ValueError(
        f"Unsupported timeframe '{timeframe}'. Use e.g. 1Min, 5Min, 15Min, 1Hour, 1Day."
    )


def _timeframe_slug(timeframe: str) -> str:
    tf_val = timeframe.lower().rstrip("s")
    if tf_val.endswith("min"):
        minutes = int(tf_val.replace("min", "") or "1")
        return f"{minutes}min"
    if tf_val.endswith("hour"):
        hours = int(tf_val.replace("hour", "") or "1")
        return f"{hours}hr"
    if tf_val.endswith("day"):
        days = int(tf_val.replace("day", "") or "1")
        return f"{days}d"
    if tf_val.endswith("d"):
        days = int(tf_val.replace("d", "") or "1")
        return f"{days}d"
    return tf_val


def fetch_intraday(
    *,
    ticker: str,
    start: dt.datetime | str,
    end: dt.datetime | str | None = None,
    timeframe: str = "1Min",
    limit: int = 100_000,
    adjustment: str = "raw",
    feed: DataFeed | str = DataFeed.IEX,
    save_path: Optional[str] = None,
    paginate: bool = True,
    max_pages: int | None = None,
    skip_delisted: bool = True,
    regular_hours_only: bool = True,
) -> pd.DataFrame:
    """
    Fetch intraday bars using Alpaca's official SDK (alpaca-py).

    Args:
        ticker: symbol to fetch (e.g., "AAPL", "$SPY").
        start: ISO string or datetime for the beginning (inclusive).
        end: ISO string or datetime for the end (exclusive). If None, defaults to now.
        timeframe: e.g., "1Min", "5Min", "15Min", "1Hour", "1Day".
        limit: maximum bars to request per page.
        adjustment: "raw", "split", or "all".
        feed: Alpaca feed ("IEX" or "SIP").
        save_path: optional path (csv/parquet) to persist results.
        paginate: if True, follow next_page_token until exhausted.
        max_pages: optional page cap to avoid overly large downloads.
        skip_delisted: return empty for symbols in the delisted registry without a
            request. Point-in-time research passes False: Alpaca still serves a dead
            symbol's history, and skipping it silently re-creates survivorship.
        regular_hours_only: apply `keep_regular_hours` to intraday bars (the long-standing
            cache definition). False keeps pre-market and after-hours bars (04:00-20:00 ET
            on SIP); callers that store them must keep them out of regular-session series.
    """
    clean_ticker = normalize_ticker(ticker)
    if skip_delisted and is_delisted(clean_ticker):
        # No request for a symbol that no longer trades; callers already treat an
        # empty frame as "no new bars" and keep their cache.
        return pd.DataFrame()
    cfg = AlpacaConfig.from_env()
    client = StockHistoricalDataClient(
        api_key=cfg.key_id,
        secret_key=cfg.secret_key,
    )

    tf = _to_timeframe(timeframe)
    start_dt = _parse_time(start)
    end_dt = _parse_time(end) if end is not None else dt.datetime.now(dt.timezone.utc)
    if isinstance(feed, DataFeed):
        feed_enum = feed
    else:
        feed_key = str(feed).strip().upper()
        feed_enum = DataFeed.SIP if feed_key == "SIP" else DataFeed.IEX

    def _next_token(resp) -> str | None:
        token = getattr(resp, "next_page_token", None)
        if token:
            return token
        if isinstance(resp, dict):
            return resp.get("next_page_token")
        return None

    dfs: list[pd.DataFrame] = []
    page_token = None
    seen_tokens: set[str] = set()
    pages = 0

    while True:
        request = StockBarsRequest(
            symbol_or_symbols=clean_ticker,
            timeframe=tf,
            start=start_dt,
            end=end_dt,
            limit=limit,
            adjustment=Adjustment(adjustment),
            feed=feed_enum,
            page_token=page_token,
        )

        bars = client.get_stock_bars(request)
        df_page = bars.df
        if df_page is not None and not df_page.empty:
            # For single symbol the index is a MultiIndex; flatten to plain DataFrame.
            df_page = df_page.reset_index()
            if "symbol" in df_page.columns:
                df_page = df_page[df_page["symbol"] == clean_ticker]
            dfs.append(df_page)

        pages += 1
        if not paginate:
            break
        token = _next_token(bars)
        if not token:
            break
        if token in seen_tokens:
            break
        seen_tokens.add(token)
        page_token = token
        if max_pages is not None and pages >= max_pages:
            break

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, axis=0, ignore_index=True)
    if "symbol" in df.columns:
        df = df[df["symbol"] == clean_ticker]
    df = (
        df.sort_values("timestamp")
        .drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .reset_index(drop=True)
    )
    tf_slug = _timeframe_slug(timeframe)
    if regular_hours_only and not tf_slug.endswith("d"):
        df = keep_regular_hours(df)

    if save_path is None:
        slug = clean_ticker.lower()
        raw_dir = get_ticker_raw_dir(clean_ticker)
        raw_dir.mkdir(parents=True, exist_ok=True)
        save_path = str(raw_dir / f"{slug}_intraday_{tf_slug}.parquet")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        if save_path.lower().endswith(".csv"):
            df.to_csv(save_path, index=False)
        else:
            df.to_parquet(save_path, index=False)

    return df


def fetch_intraday_spy(
    *,
    start: dt.datetime | str,
    end: dt.datetime | str | None = None,
    timeframe: str = "1Min",
    limit: int = 10000,
    adjustment: str = "raw",
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    return fetch_intraday(
        ticker="SPY",
        start=start,
        end=end,
        timeframe=timeframe,
        limit=limit,
        adjustment=adjustment,
        save_path=save_path,
    )


def fetch_latest_quote(
    *,
    ticker: str = "SPY",
    feed: DataFeed = DataFeed.IEX,
    as_dataframe: bool = True,
) -> pd.DataFrame | dict:
    """
    Fetch the latest quote for a ticker (bid/ask).
    """
    clean_ticker = normalize_ticker(ticker)
    cfg = AlpacaConfig.from_env()
    client = StockHistoricalDataClient(
        api_key=cfg.key_id,
        secret_key=cfg.secret_key,
    )
    request = StockLatestQuoteRequest(symbol_or_symbols=clean_ticker, feed=feed)
    resp = client.get_stock_latest_quote(request)

    quote = None
    if isinstance(resp, dict):
        quote = resp.get(clean_ticker) or resp.get(clean_ticker.upper())
    else:
        quote = resp

    if quote is None:
        raise ValueError("No quote returned from Alpaca.")

    payload = {
        "symbol": getattr(quote, "symbol", clean_ticker),
        "timestamp": getattr(quote, "timestamp", None),
        "bid_price": getattr(quote, "bid_price", None),
        "ask_price": getattr(quote, "ask_price", None),
        "bid_size": getattr(quote, "bid_size", None),
        "ask_size": getattr(quote, "ask_size", None),
        "bid_exchange": getattr(quote, "bid_exchange", None),
        "ask_exchange": getattr(quote, "ask_exchange", None),
    }
    if not as_dataframe:
        return payload
    return pd.DataFrame([payload])


def fetch_latest_quote_spy(
    *,
    feed: DataFeed = DataFeed.IEX,
    as_dataframe: bool = True,
) -> pd.DataFrame | dict:
    return fetch_latest_quote(ticker="SPY", feed=feed, as_dataframe=as_dataframe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch intraday bars and save to Data/<ticker>/raw."
    )
    parser.add_argument("--ticker", type=str, default="$SPY")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--timeframe", type=str, default="1Hour")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--adjustment", type=str, default="raw")
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument(
        "--also-1m",
        action="store_true",
        help="Also fetch/save 1-minute bars for the same date range.",
    )
    parser.add_argument(
        "--save-1m-path",
        type=str,
        default=None,
        help="Optional path to save 1-minute bars (csv/parquet).",
    )
    args = parser.parse_args()

    now_utc = dt.datetime.now(dt.timezone.utc)
    default_start = now_utc - dt.timedelta(days=200)
    start = args.start or default_start
    end = args.end

    df = fetch_intraday(
        ticker=args.ticker,
        start=start,
        end=end,
        timeframe=args.timeframe,
        limit=args.limit,
        adjustment=args.adjustment,
        save_path=args.save_path,
    )

    print(df.tail())

    if args.also_1m and args.timeframe.lower() not in ("1min", "1m", "1minute"):
        df_1m = fetch_intraday(
            ticker=args.ticker,
            start=start,
            end=end,
            timeframe="1Min",
            limit=args.limit,
            adjustment=args.adjustment,
            save_path=args.save_1m_path,
        )
        print(df_1m.tail())
