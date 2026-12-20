"""Data for the intraday V-reversal test (design: PREREGISTRATION.md in this folder).

1. Pools: per session, the 100 most traded stocks by prior-20-session dollar volume from the official daily store
   (``Data/research/bars_1m_ext_sip_adj/daily``: SIP, adjustment "all", PIT incl. delisted). Funds/ETFs and
   SPY/QQQ/IWM are left out; the name also needs a prior close >= $5 and >= 220 prior sessions.
2. Daily bars (SIP, "all") for every symbol ever fetched, 2020-06-01 .. 2026-09-30, in this run's adjustment snapshot.
3. Regular-hours 1-minute bars (SIP, "all") per session for the union of the pools over that session and the next 20
   (so each pool name has 20 prior sessions of regular-hours volume) plus index/sector ETFs.

Writes (refuses to overwrite pools/daily; minute files that exist are skipped, so the run resumes):
    Data/research/intraday_reversal/pools.parquet         session, symbol, rank, dv
    Data/research/intraday_reversal/daily.parquet
    Data/research/intraday_reversal/minute/{YYYY}/{date}.parquet
    Data/research/intraday_reversal/_days.jsonl

    PYTHONPATH=. .venv/bin/python research/intraday_reversal_2026-12-19/fetch_data.py
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time as time_mod
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.calendar import session_close_time  # noqa: E402
from core.swing_watchlist import scan as S  # noqa: E402
from scripts.research_data.fetch_research_bars_1d import throttle_http  # noqa: E402
from scripts.research_data.fetch_research_bars_1m_ext import (  # noqa: E402
    ET, SECURITIES, _atomic_parquet, _client, _get_bars, pipeline_busy, trading_days)

STORE = REPO / "Data" / "research" / "bars_1m_ext_sip_adj" / "daily"
OUT = REPO / "Data" / "research" / "intraday_reversal"
FIRST_EVENT, LAST_EVENT = date(2021, 7, 1), date(2026, 9, 15)
FIRST_MINUTE = date(2021, 6, 1)          # 20+ sessions before the first event (volume baseline)
DAILY_START, DAILY_END = date(2020, 6, 1), date(2026, 9, 30)   # warm-up .. last 10-session exit; Oct-Nov sealed
POOL_N, ADV, MIN_HISTORY, MIN_PRICE, AHEAD = 100, 20, 220, 5.0, 20
ETFS = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLRE", "XLU"]
COLS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
TEST_TICKER = re.compile(r"^(Z[A-Z]ZZT|ZJZZT|NTEST.*|CBO|CBX|ZTEST)$")   # exchange test securities (ZVZZT made the pool)
log = logging.getLogger("intraday_reversal_fetch")


def build_pools() -> pd.DataFrame:
    sec = pd.read_parquet(SECURITIES, columns=["symbol", "kind"])
    stocks = set(sec.loc[sec["kind"].eq("stock"), "symbol"].astype(str))
    stocks -= set(S.fund_symbols(S.load_universe())) | set(S.BENCHMARKS)
    stocks = {x for x in stocks if not TEST_TICKER.match(x)}
    parts = []
    for p in sorted(STORE.glob("part-*.parquet")):
        d = pd.read_parquet(p, columns=["symbol", "timestamp", "close", "volume"])
        parts.append(d[d["symbol"].isin(stocks)])
    d = pd.concat(parts, ignore_index=True)
    d["session"] = d["timestamp"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    d = d.sort_values(["symbol", "session"]).reset_index(drop=True)
    if d.duplicated(["symbol", "session"]).any():
        raise ValueError("duplicate symbol/session rows in the daily store")
    g = d.groupby("symbol", sort=False)
    d["dv"] =(d["close"] * d["volume"]).groupby(d["symbol"]).transform(lambda s: s.shift(1).rolling(ADV).mean())
    d["prev_close"] = g["close"].shift(1)
    d["n_prior"] = g.cumcount()
    lo, hi = pd.Timestamp(FIRST_MINUTE), pd.Timestamp(LAST_EVENT)
    ok = (d["session"].between(lo, hi) & (d["n_prior"] >= MIN_HISTORY) & (d["prev_close"] >= MIN_PRICE)
          & d["dv"].notna())
    e = d.loc[ok, ["session", "symbol", "dv"]].copy()
    e["rank"] = e.groupby("session")["dv"].rank(ascending=False, method="first")
    return e[e["rank"] <= POOL_N].sort_values(["session", "rank"]).reset_index(drop=True)


def fetch_sets(pools: pd.DataFrame, days: list[date]) -> dict[date, list[str]]:
    by = {s.date(): set(g["symbol"]) for s, g in pools.groupby("session")}
    out = {}
    for i, day in enumerate(days):
        names = set(ETFS)
        for k in range(i, min(len(days), i + AHEAD + 1)):
            names |= by.get(days[k], set())
        out[day] = sorted(names)
    return out


def fetch_daily(client, symbols: list[str], path: Path) -> None:
    from alpaca.data.timeframe import TimeFrame

    start = datetime.combine(DAILY_START, time(0, 0), ET)
    end = datetime.combine(DAILY_END + timedelta(days=1), time(0, 0), ET) - timedelta(seconds=1)
    parts = [_get_bars(client, symbols[i:i + 100], TimeFrame.Day, start, end) for i in range(0, len(symbols), 100)]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df = df[[c for c in COLS if c in df.columns]]
    _atomic_parquet(df, path)
    log.info("daily: %d symbols requested, %d with bars, %d rows", len(symbols), df["symbol"].nunique(), len(df))


def fetch_minutes(client, day: date, symbols: list[str]) -> pd.DataFrame:
    from alpaca.data.timeframe import TimeFrame

    start = datetime.combine(day, time(9, 30), ET)
    end = datetime.combine(day, session_close_time(day), ET)
    parts = [_get_bars(client, symbols[i:i + 1000], TimeFrame.Minute, start, end - timedelta(seconds=1))
             for i in range(0, len(symbols), 1000)]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) else \
        pd.DataFrame(columns=COLS)
    df = df[[c for c in COLS if c in df.columns]]
    if df.duplicated(["symbol", "timestamp"]).any():
        raise ValueError(f"{day}: duplicate symbol/timestamp rows")
    bad = (df["timestamp"] < pd.Timestamp(start)) | (df["timestamp"] >= pd.Timestamp(end))
    if bad.any():
        raise ValueError(f"{day}: {int(bad.sum())} bars outside [{start}, {end})")
    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("core").setLevel(logging.WARNING)
    throttle_http(150, 60, busy=pipeline_busy)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time_mod.time()
    pools_path = OUT / "pools.parquet"
    if pools_path.exists():
        pools = pd.read_parquet(pools_path)
        log.info("pools: reusing %s", pools_path)
    else:
        pools = build_pools()
        _atomic_parquet(pools, pools_path)
        log.info("pools: %d sessions, %d names ever, %.0fs", pools["session"].nunique(), pools["symbol"].nunique(),
                 time_mod.time() - t0)
    days = trading_days(FIRST_MINUTE, LAST_EVENT)
    sets = fetch_sets(pools, days)
    client = _client()
    daily_path = OUT / "daily.parquet"
    if not daily_path.exists():
        fetch_daily(client, sorted(set().union(*sets.values())), daily_path)
    todo = [d for d in days if not (OUT / "minute" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet").exists()]
    log.info("minutes: %d of %d sessions to fetch (oldest first), ~%d names per session", len(todo), len(days),
             int(sum(len(v) for v in sets.values()) / len(sets)))
    t1 = time_mod.time()
    for k, day in enumerate(todo, 1):
        df = fetch_minutes(client, day, sets[day])
        _atomic_parquet(df, OUT / "minute" / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet")
        rec = {"day": day.isoformat(), "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "symbols_requested": len(sets[day]), "symbols_with_bars": int(df["symbol"].nunique()),
               "bars": int(len(df)), "feed": "sip", "adjustment": "all"}
        with (OUT / "_days.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if k % 25 == 0 or k == len(todo):
            log.info("%d/%d sessions (last %s, %d names, %d bars); %.0f sessions/h", k, len(todo), day,
                     df["symbol"].nunique(), len(df), k / max(time_mod.time() - t1, 1) * 3600)


if __name__ == "__main__":
    main()
