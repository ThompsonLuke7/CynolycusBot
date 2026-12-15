"""Replay 2025 sessions through the live opening-discovery feed (PREREGISTRATION.md).

Writes outputs/emissions_2025.csv (one row per emission, with its trade, control
and news flag) and outputs/sessions_2025.csv (per-session counts). CPU only;
sessions run in parallel worker processes.

  .venv/bin/python research/in_play_prereg_2026-12-10/02_replay.py [--workers 4]
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from strategies.intraday_structure.candidate_sources import (  # noqa: E402
    DiscoveryBaseline,
    OpeningMomentumCandidateFeed,
)
from strategies.intraday_structure.config import load_config  # noqa: E402
from strategies.intraday_structure.models import Bar  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE, OUT = HERE / "cache", HERE / "outputs"
TZ = "America/New_York"
POLICY = dataclasses.replace(
    load_config(REPO / "strategies/intraday_structure/config/intraday_structure_v1.json").opening_discovery,
    stream_feed="sip",  # SIP bars in, SIP ADV as the pace denominator
)
SPLIT_JUMP = 0.40  # prior close -> first open jump that marks an unadjusted split (dropped, counted)
NEWS_WINDOW = pd.Timedelta(minutes=60)


class ReplayFeed(OpeningMomentumCandidateFeed):
    """The live feed with baselines injected per session instead of read from the 1d cache."""

    def _load_baselines(self, session):  # noqa: D401 - injected by replay_session
        return None


def load_daily() -> pd.DataFrame:
    d = pd.read_parquet(CACHE / "daily_2025.parquet")
    d["day"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(TZ).dt.date
    d["dv"] = d["close"] * d["volume"]
    return d.drop_duplicates(["symbol", "day"]).sort_values(["symbol", "day"])


def baselines_for(daily: pd.DataFrame, session: dt.date) -> dict[str, DiscoveryBaseline]:
    prior = daily[daily["day"] < session]
    out = {}
    for sym, g in prior.groupby("symbol", sort=False):
        if len(g) >= 20:
            out[sym] = DiscoveryBaseline(sym, float(g["close"].iloc[-1]), float(g["dv"].tail(20).mean()),
                                         prior_close_date=g["day"].iloc[-1])
    return out


def news_for(session: dt.date) -> pd.DataFrame:
    from signals.news.ticker_relevance import classify

    path = CACHE / f"news_{session}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "timestamp"])
    n = pd.read_parquet(path)
    if n.empty:
        return pd.DataFrame(columns=["ticker", "timestamp"])
    n["ok"] = [classify(t, h, require_company_name=True)[0] for t, h in zip(n["ticker"], n["headline"])]
    n["timestamp"] = pd.to_datetime(n["timestamp"], utc=True)
    return n[n["ok"]][["ticker", "timestamp"]]


def replay_session(session: dt.date, base: dict[str, DiscoveryBaseline]) -> tuple[list[dict], dict]:
    m = pd.read_parquet(CACHE / f"m1_{session}.parquet")
    m["ts"] = pd.to_datetime(m["timestamp"], utc=True)
    m = m.sort_values(["ts", "symbol"]).reset_index(drop=True)

    first_open = m.groupby("symbol")["open"].first()
    split = {s for s, o in first_open.items() if s in base and abs(o / base[s].prior_close - 1) > SPLIT_JUMP}
    base = {s: b for s, b in base.items() if s not in split}

    feed = ReplayFeed(POLICY, now=dt.datetime.combine(session, dt.time(12), dt.timezone.utc))
    feed._session_date = session
    feed.baselines = base
    feed._symbols = tuple(sorted(base))

    emits = []
    for r in m.itertuples(index=False):
        bar = Bar(symbol=r.symbol, timestamp=r.ts.to_pydatetime(), open=r.open, high=r.high, low=r.low,
                  close=r.close, volume=r.volume, trade_count=None, vwap=None)
        for cand in feed.observe(bar, observed_at=bar.timestamp + dt.timedelta(minutes=1)):
            emits.append((cand, r.ts))

    m = m[~m["symbol"].isin(split)]
    opens = m.pivot_table(index="ts", columns="symbol", values="open")
    last_close = m.groupby("symbol")["close"].last()
    to_close = last_close / opens - 1.0
    by_sym = {s: g.set_index("ts") for s, g in m.groupby("symbol")}
    news = news_for(session)
    news_by = {t: g["timestamp"].sort_values() for t, g in news.groupby("ticker")}

    rows = []
    for cand, t0 in emits:
        x = by_sym.get(cand.ticker)
        if x is None:
            continue
        x = x[x.index > t0]
        if len(x) < 2:
            continue
        entry_ts = x.index[0]
        sign = 1.0 if cand.direction.name == "LONG" else -1.0
        entry, exit_ = float(x["open"].iloc[0]), float(x["close"].iloc[-1])
        ret = sign * (exit_ / entry - 1.0)
        peers = to_close.loc[entry_ts].drop(cand.ticker, errors="ignore").dropna()
        ctrl = sign * float(peers.mean()) if len(peers) else float("nan")
        mfe = (x["high"].max() / entry - 1.0) if sign > 0 else (1.0 - x["low"].min() / entry)
        mae = (x["low"].min() / entry - 1.0) if sign > 0 else (1.0 - x["high"].max() / entry)
        bar_close = t0 + pd.Timedelta(minutes=1)
        stamps = news_by.get(cand.ticker)
        n_news = 0 if stamps is None else int(((stamps > bar_close - NEWS_WINDOW) & (stamps <= bar_close)).sum())
        md = cand.metadata
        rows.append(dict(
            day=str(session), ticker=cand.ticker, side=cand.direction.name,
            t=t0.tz_convert(TZ).strftime("%H:%M"), entry_t=entry_ts.tz_convert(TZ).strftime("%H:%M"),
            trigger=md["discovery_trigger"], window=md.get("budget_window"), pace=md["volume_pace"],
            move_from_prior_close=md["return_from_prior_close"], ret=ret, ctrl=ctrl, excess=ret - ctrl,
            n_peers=len(peers), mfe=mfe, mae=mae, news60=n_news > 0, n_news60=n_news,
        ))
    stats = dict(day=str(session), n_emitted=len(emits), n_baselines=len(base), n_split_dropped=len(split),
                 n_news_items=len(news), last_emit=emits[-1][1].tz_convert(TZ).strftime("%H:%M") if emits else None)
    return rows, stats


def _work(args) -> tuple[list[dict], dict]:
    session, base = args
    return replay_session(session, base)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N sessions only (smoke)")
    a = ap.parse_args()
    daily = load_daily()
    days = sorted(dt.date.fromisoformat(p.stem[3:]) for p in CACHE.glob("m1_2025-*.parquet"))
    if a.limit:
        days = days[: a.limit]
    jobs = [(d, baselines_for(daily, d)) for d in days]
    rows, stats = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r, s in pool.map(_work, jobs):
            rows += r
            stats.append(s)
            print(s, flush=True)
    suffix = f"_first{a.limit}" if a.limit else ""
    pd.DataFrame(rows).to_csv(OUT / f"emissions_2025{suffix}.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / f"sessions_2025{suffix}.csv", index=False)
    print("done", len(rows), "emissions over", len(stats), "sessions")


if __name__ == "__main__":
    main()
