"""The scan's worker process returns what the in-process builder computes, and falls back to it."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from strategies.multi_ticker_swing.config.pipeline_config import CONTEXT_TICKERS
from strategies.multi_ticker_swing.live import feature_worker as fw
from strategies.multi_ticker_swing.live.feature_builder import LiveSwingFeatureBuilder, daily_ohlcv


def _builder(tickers) -> LiveSwingFeatureBuilder:
    fb = LiveSwingFeatureBuilder()
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2026-10-01", periods=45, tz="America/New_York")
    stamps = [d + pd.Timedelta(hours=9, minutes=30 + 30 * k) for d in days for k in range(13)]
    for t in dict.fromkeys([*tickers, "SPY", *CONTEXT_TICKERS]):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(stamps))))
        rows = [{"timestamp": s.tz_convert("UTC").to_pydatetime(), "open": c, "high": c * 1.002,
                 "low": c * 0.998, "close": c * 1.0005, "volume": 1e5 + 1e3 * i}
                for i, (s, c) in enumerate(zip(stamps, close))]
        fb._daily_hist[t] = daily_ohlcv(pd.DataFrame(rows).set_index("timestamp"))
        for r in rows:
            fb.append_bar(t, r)
    return fb


def test_worker_matches_in_process_and_keeps_daily_history():
    names = ["AAPL", "MSFT", "NVDA"]
    local, remote = _builder(names), _builder(names)
    worker = fw.ScanFeatureWorker(remote)
    try:
        got = worker.compute(names)
        assert worker._pool is not None, "fell back to in-process"
    finally:
        worker.close()
    for t in names:
        pd.testing.assert_series_equal(got[t], local.compute_latest_full(t), check_exact=True)
        pd.testing.assert_frame_equal(remote._daily_hist[t], local._daily_hist[t], check_freq=False)


def test_a_broken_worker_falls_back_to_this_process(monkeypatch):
    class Builder:
        def scan_state(self, names):
            raise OSError("no worker")

        def compute_latest_full(self, t):
            return pd.Series({"x": len(t)})

    monkeypatch.setattr(fw, "ProcessPoolExecutor", lambda **kw: None)
    got = fw.ScanFeatureWorker(Builder()).compute(["A", "BB"])
    assert [got[t]["x"] for t in ("A", "BB")] == [1, 2]
