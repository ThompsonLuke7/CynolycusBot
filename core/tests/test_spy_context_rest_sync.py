"""SPY context bars: REST sync before each decision (parity 2026-11-25, VIXY stale 25/38)."""
from __future__ import annotations

import pandas as pd

from core.API.Alpaca_API.runners.live_runner import sync_context_bars_from_rest


def _bars(starts, closes):
    ts = pd.to_datetime(starts, utc=True)
    return pd.DataFrame({"timestamp": ts, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": [100.0] * len(closes)})


def test_missing_and_partial_buckets_are_replaced_by_complete_rest_bars():
    stream = _bars(["2026-11-25 14:30", "2026-11-25 14:40"], [25.41, 25.50])     # 14:40 partial
    rest = _bars(["2026-11-25 14:30", "2026-11-25 14:40", "2026-11-25 14:50"], [25.41, 25.63, 25.70])
    seen = {}

    def fetch(**kw):
        seen.update(kw)
        return rest

    # decision for the 14:40 bucket: bar end 14:50, so the 14:50 bucket is still forming
    out, info = sync_context_bars_from_rest(stream, ticker="VIXY", feed="iex", interval_minutes=10,
                                            now=pd.Timestamp("2026-11-25 14:50", tz="UTC"), fetch=fetch)
    assert list(out["close"]) == [25.41, 25.63]
    assert out["timestamp"].is_unique and out["timestamp"].is_monotonic_increasing
    assert info == {"symbol": "VIXY", "fetched": 2, "replaced": 2, "added": 0, "changed": 1}
    assert seen["limit"] is None and seen["timeframe"] == "10Min"


def test_bucket_the_stream_never_emitted_is_added():
    stream = _bars(["2026-11-25 14:30"], [700.0])
    rest = _bars(["2026-11-25 14:30", "2026-11-25 14:40"], [700.0, 698.0])
    out, info = sync_context_bars_from_rest(stream, ticker="QQQ", feed="iex",
                                            now=pd.Timestamp("2026-11-25 14:51", tz="UTC"),
                                            fetch=lambda **kw: rest)
    assert list(out["close"]) == [700.0, 698.0] and info["added"] == 1 and info["changed"] == 0
    assert set(out["symbol"]) == {"QQQ"}


def test_empty_fetch_leaves_the_stream_frame():
    stream = _bars(["2026-11-25 14:30"], [29.6])
    out, info = sync_context_bars_from_rest(stream, ticker="UUP", feed="iex",
                                            now=pd.Timestamp("2026-11-25 14:41", tz="UTC"),
                                            fetch=lambda **kw: pd.DataFrame())
    assert out is stream and info["fetched"] == 0
