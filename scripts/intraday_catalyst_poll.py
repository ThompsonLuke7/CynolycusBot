"""Intraday catalyst polling + scoring (live mode).

Runs as a long-lived process from pre-market to the close, on two cadences:
  * fast (``--fast-interval``, 60 s): Alpaca's market-wide news API, one request
    for every symbol, filtered to the trading + shared universes;
  * slow (``--interval``, 300 s): Google News RSS (one query per ticker, ~20 min
    a pass over ~1,100 tickers) + Fed RSS, in a background thread so a slow pass
    never delays the fast one.
Each source's window starts where its previous window ended (less an overlap),
so a pass slower than its interval leaves no gap. The old fixed 15-minute
lookback did: a ~24.5-minute Google cycle dropped ~40% of every cycle's news.
Every batch then:
  1. Collects the fresh records for the window.
  2. Drops anything already in the live ledger (by content_hash).
  3. Runs the catalyst classifier on each new record (~20-100 ms each
     including BGE+FinBERT inference).
  4. Atomically appends to signals/news/data/processed/live_catalyst_records.parquet with
     fields: ticker, timestamp, source, headline, catalyst_family,
     catalyst_subtype, catalyst_score, scored_at.
  5. Optionally emits a Webhook / shared-stream event for live trade
     entries (left as a hook).

The supervised combined server is the canonical owner. Single-shot mode remains
available for diagnostics:
  # daemon (run during market hours):
  python scripts/intraday_catalyst_poll.py --interval 300 --universe-from Data/shared/universe/shared_universe.csv

  # single shot:
  python scripts/intraday_catalyst_poll.py --once --universe-from Data/shared/universe/shared_universe.csv

This is intentionally lightweight and CPU-only for the inference step.
Per-record latency on the test box: ~80 ms (BGE) + ~30 ms (FinBERT) + ~3 ms
(booster) = ~115 ms / record. With ~1000 records per poll, a poll takes
~2 minutes, well under the 5-minute target interval.
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signals.news.catalyst_types import classify_catalyst_types
from signals.news.config import NEWS_RECORDS_PATH
from signals.news.dedup import deduplicate_news
from signals.news.live_scorer import CatalystScorer
from signals.news.schema import empty_news_frame
from signals.news.information_direction import add_information_direction
from signals.news.ticker_relevance import filter_frame
from signals.news.sources import (
    fetch_alpaca_news,
    fetch_clinicaltrials_updates,
    fetch_fed_press_releases,
    fetch_finnhub_company_news,
    fetch_google_news_rss,
    fetch_yfinance_news,
)


LIVE_LEDGER_PATH = Path("signals/news/data/processed/live_catalyst_records.parquet")
DEFAULT_LIVE_UNIVERSE = Path("strategies/multi_ticker_swing/config/trading_universe.json")
#: Alpaca news is market-wide, so it also covers the names intraday structure can
#: promote (its catalyst feed's universe), not only the swing trading universe.
DEFAULT_ALPACA_UNIVERSE = Path("Data/shared/universe/shared_universe.csv")


def load_universe(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        path = DEFAULT_LIVE_UNIVERSE
    if path.suffix.lower() == ".json":
        import json

        payload = json.loads(path.read_text())
        values = payload.keys() if isinstance(payload, dict) else payload
        return sorted({str(t).upper() for t in values if str(t).strip()})
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        raise SystemExit(f"universe file {path} missing 'ticker' column")
    # If the universe has a per-row `is_eligible` flag, honor it
    if "is_eligible" in df.columns:
        df = df[df["is_eligible"].fillna(True).astype(bool)]
    return df["ticker"].astype(str).str.upper().tolist()


def collect_recent_records(
    tickers: list[str],
    *,
    lookback_minutes: int,
    sources: list[str],
    alpaca_tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Pull only fresh records (timestamp within lookback)."""
    end = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - pd.Timedelta(minutes=lookback_minutes)
    return collect_records(tickers, start=start, end=end, sources=sources, alpaca_tickers=alpaca_tickers)


def collect_records(
    tickers: list[str],
    *,
    start: datetime,
    end: datetime,
    sources: list[str],
    alpaca_tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Records from ``sources`` with timestamp >= ``start`` (UTC-aware), deduplicated."""
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")
    frames: list[pd.DataFrame] = []

    if "alpaca_news" in sources:
        frames.append(fetch_alpaca_news(alpaca_tickers if alpaca_tickers is not None else tickers,
                                        start=start, end=end))
    if "google_news" in sources:
        frames.append(fetch_google_news_rss(tickers, start=start_str, end=end_str, max_per_ticker=10))
    if "yfinance" in sources:
        frames.append(fetch_yfinance_news(tickers, start=start_str, end=end_str, max_per_ticker=5))
    if "finnhub" in sources:
        frames.append(fetch_finnhub_company_news(tickers, start=start_str, end=end_str))
    if "fed_rss" in sources:
        frames.append(fetch_fed_press_releases(start=start_str, end=end_str, max_items=50))
    if "clinicaltrials" in sources:
        frames.append(fetch_clinicaltrials_updates(tickers, start=start_str, end=end_str, max_pages=2))

    # Drop empty/all-NA frames before concat: pandas deprecated including them
    # in dtype resolution, and most polls have at least one source come back
    # with zero rows for the lookback window.
    non_empty = [f for f in frames if not f.empty]
    raw = pd.concat(non_empty, ignore_index=True) if non_empty else empty_news_frame()
    if raw.empty:
        return raw
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    # Keep only the lookback window. `start` is already a tz-aware (UTC) datetime,
    # so wrap it without the tz= kwarg (which rejects already-aware inputs).
    cutoff = pd.Timestamp(start)
    raw = raw[raw["timestamp"] >= cutoff].copy()
    return deduplicate_news(raw)


_HASH_CACHE: dict[Path, tuple[tuple[float, int], frozenset[str]]] = {}


def _hashes_of(path: Path) -> frozenset[str]:
    """content_hash column of a parquet, re-read only when the file changes
    (news_records.parquet is ~1.5 GB / 1.5M rows: 6.5 s a read, and the fast
    cadence asks every minute)."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return frozenset()
    key = (stat.st_mtime, stat.st_size)
    cached = _HASH_CACHE.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        hashes = frozenset(pd.read_parquet(path, columns=["content_hash"])["content_hash"].dropna().astype(str))
    except Exception:  # noqa: BLE001 - unreadable mid-write: dedupe against what we had
        return cached[1] if cached is not None else frozenset()
    _HASH_CACHE[path] = (key, hashes)
    return hashes


def existing_content_hashes(path: Path) -> set[str]:
    return set(_hashes_of(NEWS_RECORDS_PATH)) | set(_hashes_of(path))


class SourceWindow:
    """Consecutive collection windows for one cadence: each starts where the last one
    ended, less ``overlap`` (the ledger dedupes by content hash), so a pass that runs
    longer than its interval cannot skip news. The first window reaches back
    ``first_lookback`` to cover what was published while the poller was down."""

    def __init__(self, first_lookback: timedelta, overlap: timedelta = timedelta(minutes=5)) -> None:
        self.first_lookback, self.overlap = first_lookback, overlap
        self._last_end: datetime | None = None

    def next(self, now: datetime) -> tuple[datetime, datetime]:
        start = now - self.first_lookback if self._last_end is None else self._last_end - self.overlap
        self._last_end = now
        return start, now


def poll_once(
    scorer: CatalystScorer,
    tickers: list[str],
    *,
    lookback_minutes: int,
    sources: list[str],
    ledger_path: Path,
    alpaca_tickers: list[str] | None = None,
) -> int:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] polling {len(tickers)} tickers, {lookback_minutes}m lookback...")
    new = collect_recent_records(tickers, lookback_minutes=lookback_minutes, sources=sources,
                                 alpaca_tickers=alpaca_tickers)
    return ingest_records(scorer, new, ledger_path=ledger_path)


def ingest_records(scorer: CatalystScorer, new: pd.DataFrame, *, ledger_path: Path) -> int:
    """Dedupe against the ledger, drop misattributed rows, classify, score, append."""
    if new.empty:
        print("  no new records")
        return 0

    received_at = pd.Timestamp.utcnow()
    seen = (_hashes_of(NEWS_RECORDS_PATH), _hashes_of(ledger_path))
    new = new[[not any(h in s for s in seen) for h in new["content_hash"].astype(str)]].copy()
    if new.empty:
        print("  all polled records already seen")
        return 0

    # Google is queried as `"{ticker}" stock` and every hit is stamped with that
    # ticker, so tickers colliding with finance vocabulary collect articles about
    # something else entirely — RSI picking up Relative-Strength-Index pieces,
    # GAP picking up "Shares Gap Up", FORM picking up "files Form 144", COO
    # picking up officer-sale headlines. Drop those before they are scored.
    new, off_topic = filter_frame(new)
    if len(off_topic):
        print(f"  dropped {len(off_topic)} off-topic record(s) "
              f"(ticker named by query or mis-tagged; article about something else)")
        for _, r in off_topic.head(3).iterrows():
            print(f"    [{r['ticker']}] {str(r['headline'])[:70]} "
                  f"-> {r['ticker_relevance_reason'][:44]}")
    if new.empty:
        print("  all polled records were off-topic")
        return 0

    new = classify_catalyst_types(new)
    # Label-only: price recaps ("Shares Skyrocket", "Stock Price Up 10.5%")
    # restate a move already in the price. Measured over 9,646 ticker-days they
    # are a coin flip at +1d and -1.42% at +5d vs a -0.20% baseline. Nothing is
    # dropped on this label yet — see signals/news/information_direction.py.
    new = add_information_direction(new)
    print(f"  scoring {len(new):,} new records...")
    new["catalyst_score"] = scorer.score(new.to_dict(orient="records"))
    new["scored_at"] = pd.Timestamp.utcnow()
    new["received_at"] = received_at

    cols = [
        "record_id", "ticker", "timestamp", "headline", "source",
        "catalyst_family", "catalyst_subtype", "catalyst_score",
        "information_direction", "received_at", "scored_at", "content_hash",
    ]
    new = new[[c for c in cols if c in new.columns]]

    if ledger_path.exists():
        prior = pd.read_parquet(ledger_path)
        merged = pd.concat([prior, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=["content_hash"], keep="last")
    else:
        merged = new
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ledger_path.with_suffix(ledger_path.suffix + f".{os.getpid()}.tmp")
    merged.to_parquet(tmp_path, index=False)
    tmp_path.replace(ledger_path)
    if ledger_path.resolve() == LIVE_LEDGER_PATH.resolve():
        from scripts.decision_state.watch_events import EVENT_ROOT, publish_news
        try:
            publish_news(new, EVENT_ROOT, seen_at=pd.Timestamp.now(tz="UTC"))
        except (KeyError, OSError, ValueError):
            # Research journal errors do not affect the published catalyst feed.
            print("  warning: swing watch evidence journal was not written")

    top = new.sort_values("catalyst_score", ascending=False).head(5)
    print(f"  appended {len(new)} records (ledger now {len(merged):,})")
    print(f"  top 5 catalysts this tick:")
    for _, r in top.iterrows():
        ts = r["timestamp"].strftime("%H:%M")
        print(f"    {ts} {r['ticker']:<8} {r['catalyst_score']:.3f} [{r['catalyst_subtype']}] {str(r['headline'])[:80]}")
    return len(new)


def main() -> int:
    parser = argparse.ArgumentParser(description="Intraday catalyst poll + score")
    parser.add_argument(
        "--universe-from",
        type=Path,
        default=DEFAULT_LIVE_UNIVERSE,
        help="Live alert universe (default: curated swing trading universe, not the 2.9k research universe).",
    )
    parser.add_argument("--interval", type=int, default=300, help="seconds between slow-source passes")
    parser.add_argument("--fast-interval", type=int, default=60, help="seconds between fast-source pulls")
    parser.add_argument("--lookback-minutes", type=int, default=15, help="--once only: fixed lookback")
    parser.add_argument("--first-lookback-minutes", type=int, default=960,
                        help="fast sources' first window (default reaches the prior session's close)")
    parser.add_argument("--slow-first-lookback-minutes", type=int, default=120)
    parser.add_argument("--once", action="store_true", help="single poll then exit")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=["google_news", "fed_rss"],
        help="Slow intraday sources. Slow serial Yahoo collection is owned by the post-close job.",
    )
    parser.add_argument("--fast-sources", nargs="*", default=["alpaca_news"])
    parser.add_argument("--alpaca-universe-from", type=Path, default=DEFAULT_ALPACA_UNIVERSE,
                        help="Added to --universe-from for Alpaca's market-wide feed.")
    parser.add_argument("--ledger", type=Path, default=LIVE_LEDGER_PATH)
    args = parser.parse_args()

    tickers = load_universe(args.universe_from)
    alpaca_tickers = sorted(set(tickers) | set(load_universe(args.alpaca_universe_from)))
    print(f"universe: {len(tickers)} tickers (from {args.universe_from}); "
          f"alpaca: {len(alpaca_tickers)} (adds {args.alpaca_universe_from})")
    scorer = CatalystScorer()

    if args.once:
        poll_once(scorer, tickers,
                  lookback_minutes=args.lookback_minutes,
                  sources=list(args.sources) + list(args.fast_sources), ledger_path=args.ledger,
                  alpaca_tickers=alpaca_tickers)
        return 0

    slow_frames: queue.Queue = queue.Queue()
    stop = threading.Event()

    def slow_loop() -> None:
        window = SourceWindow(timedelta(minutes=args.slow_first_lookback_minutes))
        while not stop.is_set():
            began = time.monotonic()
            start, end = window.next(datetime.now(timezone.utc).replace(microsecond=0))
            try:
                frame = collect_records(tickers, start=start, end=end, sources=args.sources)
                print(f"[{datetime.now().isoformat(timespec='seconds')}] slow pass {args.sources}: "
                      f"{len(frame)} records since {start:%H:%M}Z in {time.monotonic() - began:.0f}s")
                slow_frames.put(frame)
            except Exception as e:  # noqa: BLE001 - one failed pass must not end the thread
                print(f"  slow poll error: {e}", file=sys.stderr)
            stop.wait(max(1.0, args.interval - (time.monotonic() - began)))

    if args.sources:
        threading.Thread(target=slow_loop, name="slow-news", daemon=True).start()
    fast_window = SourceWindow(timedelta(minutes=args.first_lookback_minutes))
    while True:
        began = time.monotonic()
        frames = []
        if args.fast_sources:
            start, end = fast_window.next(datetime.now(timezone.utc).replace(microsecond=0))
            try:
                frames.append(collect_records(tickers, start=start, end=end, sources=args.fast_sources,
                                              alpaca_tickers=alpaca_tickers))
            except Exception as e:  # noqa: BLE001
                print(f"  fast poll error: {e}", file=sys.stderr)
        while not slow_frames.empty():
            frames.append(slow_frames.get_nowait())
        frames = [f for f in frames if not f.empty]
        if frames:
            try:
                print(f"[{datetime.now().isoformat(timespec='seconds')}] ingesting "
                      f"{sum(len(f) for f in frames)} records")
                ingest_records(scorer, deduplicate_news(pd.concat(frames, ignore_index=True)),
                               ledger_path=args.ledger)
            except Exception as e:  # noqa: BLE001
                print(f"  ingest error: {e}", file=sys.stderr)
        time.sleep(max(1.0, args.fast_interval - (time.monotonic() - began)))


if __name__ == "__main__":
    raise SystemExit(main())
