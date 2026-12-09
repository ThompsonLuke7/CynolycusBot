from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from signals.news import sources


def test_transcripts_use_stable_api_full_text_and_after_fetch_observation(monkeypatch):
    calls = []
    full = "Management discussed guidance and answered questions. " * 900
    start = datetime.now(timezone.utc)

    def request(url, timeout):
        p = urlparse(url)
        q = parse_qs(p.query)
        calls.append((p.path, q))
        if p.path.endswith("-dates"):
            return [{"fiscalYear": 2025, "quarter": 4}, {"fiscalYear": 2024, "quarter": 2}]
        return [{"symbol": "AAPL", "date": "2024-08-01", "content": full}]

    monkeypatch.setattr(sources, "_json_url", request)
    rows = sources.fetch_fmp_earnings_transcripts(["AAPL"], api_key="fixture", year=2024, max_per_ticker=1,
                                                  min_interval_s=0)
    assert calls[1] == ("/stable/earning-call-transcript", {"symbol": ["AAPL"], "year": ["2024"],
                                                            "quarter": ["2"], "apikey": ["fixture"]})
    row = rows.iloc[0]
    assert row.body == full.strip()
    assert pd.Timestamp(row.observed_at) >= start
    assert row.available_at == row.observed_at
    assert pd.isna(row.published_at)


def test_explicit_collection_surfaces_missing_credentials_and_entitlement(monkeypatch):
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.setattr(sources, "load_env_file", lambda: None)
    with pytest.raises(ValueError, match="FMP_API_KEY is missing"):
        sources.fetch_fmp_earnings_transcripts(["AAPL"])

    def denied(url, timeout):
        raise HTTPError(url, 403, "Denied", None, None)

    monkeypatch.setattr(sources, "_json_url", denied)
    with pytest.raises(RuntimeError, match="HTTP 403") as error:
        sources.fetch_fmp_earnings_transcripts(["AAPL"], api_key="fixture")
    assert "fixture" not in str(error.value)
