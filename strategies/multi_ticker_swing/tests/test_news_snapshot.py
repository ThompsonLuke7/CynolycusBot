"""Nightly immutable snapshot of the recent news_catalyst_signal rows (as live saw them)."""
from __future__ import annotations

import pandas as pd

from strategies.multi_ticker_swing.live.refresh_daily_context import snapshot_news_signal


def test_snapshot_keeps_recent_rows_and_is_never_rewritten(tmp_path):
    now = pd.Timestamp.now(tz="UTC").normalize()
    src = tmp_path / "news.parquet"
    pd.DataFrame({"timestamp": [now - pd.Timedelta(days=90), now - pd.Timedelta(days=2)],
                  "ticker": ["OLD", "NEW"], "news_catalyst_count": [3, 7]}).to_parquet(src)
    out = snapshot_news_signal(pd.Timestamp("2026-11-26"), source=src, out_dir=tmp_path / "snaps", days=45)
    snap = pd.read_parquet(out)
    assert list(snap["ticker"]) == ["NEW"] and "snapshot_taken_utc" in snap.columns
    assert out.name.startswith("asof_20261126_taken_")
    mtime = out.stat().st_mtime_ns
    pd.DataFrame({"timestamp": [now], "ticker": ["X"], "news_catalyst_count": [1]}).to_parquet(src)
    again = snapshot_news_signal(pd.Timestamp("2026-11-26"), source=src, out_dir=tmp_path / "snaps", days=45)
    assert again != out or again.stat().st_mtime_ns == mtime     # a new file per run, the old one untouched
    assert pd.read_parquet(out)["ticker"].tolist() == ["NEW"]


def test_missing_source_is_skipped(tmp_path):
    assert snapshot_news_signal(pd.Timestamp("2026-11-26"), source=tmp_path / "none.parquet",
                                out_dir=tmp_path / "snaps") is None
