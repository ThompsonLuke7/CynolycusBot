from __future__ import annotations

import json

import pytest

from scripts.intraday_catalyst_poll import load_universe


pytestmark = pytest.mark.safe


def test_load_universe_supports_curated_json_mapping(tmp_path):
    path = tmp_path / "universe.json"
    path.write_text(json.dumps({"msft": {"tier": 1}, "AAPL": {"tier": 2}}))

    assert load_universe(path) == ["AAPL", "MSFT"]


def test_source_windows_chain_without_gaps():
    """A ~24.5-minute Google pass with a fixed 15-minute lookback dropped news between passes."""
    from datetime import datetime, timedelta, timezone

    from scripts.intraday_catalyst_poll import SourceWindow

    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    window = SourceWindow(timedelta(minutes=120), overlap=timedelta(minutes=5))
    assert window.next(t0) == (t0 - timedelta(minutes=120), t0)
    late = t0 + timedelta(minutes=25)  # a slow pass: 25 minutes later, longer than any fixed lookback
    start, end = window.next(late)
    assert start == t0 - timedelta(minutes=5) and end == late


def test_ingest_dedupes_against_cached_ledger_hashes(tmp_path, monkeypatch):
    import pandas as pd

    import scripts.intraday_catalyst_poll as poll

    ledger = tmp_path / "ledger.parquet"
    pd.DataFrame({"content_hash": ["seen"]}).to_parquet(ledger)
    monkeypatch.setattr(poll, "NEWS_RECORDS_PATH", tmp_path / "missing.parquet")
    new = pd.DataFrame({"content_hash": ["seen", "fresh"], "ticker": ["A", "B"], "headline": ["x", "y"]})
    captured = {}

    def fake_screen(df, **kwargs):
        captured["hashes"] = df["content_hash"].tolist()
        return df.iloc[0:0]

    monkeypatch.setattr(poll, "screen_collection", fake_screen)
    assert poll.ingest_records(object(), new, ledger_path=ledger) == 0
    assert captured["hashes"] == ["fresh"]
