"""The per-ticker news-embedding average counts only articles ABOUT the ticker.

The batched read keeps a few columns and one batch at a time (the whole-file
read held every ~8.5 KB JSON vector in pandas). Since issuer-subject attribution
(signals.news.subject) an article is averaged into a ticker only when its
(record_id, ticker) pair passes the policy in news_records; a file without
record_id is refused instead of averaging unrelated mentions.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import themes.dynamic_theme.stages.step02_embed as step02

pytestmark = pytest.mark.safe

_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon"}


def _write(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    emb, rec = [], []
    for i in range(60):
        ticker = ["aapl", "MSFT", "NVDA", "AMZN"][i % 4]
        about = i % 3 != 0  # every third article only mentions the ticker in passing
        headline = (f"{_NAMES[ticker.upper()]} beats estimates on record revenue" if about
                    else "Fed holds rates steady as markets weigh inflation data")
        text = "Form 4 statement of changes in beneficial ownership" if i % 7 == 0 else headline
        vec = rng.standard_normal(8).tolist()
        emb.append({"record_id": f"r{i}", "ticker": ticker, "text": text, "embedding": json.dumps(vec),
                    "embedding_available": 0.0 if i == 4 else 1.0})
        rec.append({"record_id": f"r{i}", "ticker": ticker.upper(), "source": "finnhub", "headline": headline,
                    "_about": about, "_vec": vec, "_text": text, "_avail": i != 4})
    emb_path, rec_path = tmp_path / "news_embeddings.parquet", tmp_path / "news_records.parquet"
    pd.DataFrame(emb).to_parquet(emb_path, index=False)
    pd.DataFrame(rec)[["record_id", "ticker", "source", "headline"]].to_parquet(rec_path, index=False)
    monkeypatch.setattr(step02, "_NEWS_EMBEDDINGS_PATH", emb_path)
    monkeypatch.setattr(step02, "NEWS_RECORDS_PATH", rec_path)
    return pd.DataFrame(rec)


def test_average_uses_only_issuer_articles(tmp_path, monkeypatch):
    rec = _write(tmp_path, monkeypatch)
    out = step02._load_article_embeddings_by_ticker(["AAPL", "MSFT", "NVDA", "TSLA"])
    assert list(out) == ["AAPL", "MSFT", "NVDA"]
    for ticker, vec in out.items():
        rows = rec[(rec["ticker"] == ticker) & rec["_about"] & rec["_avail"]]
        clean = rows[~rows["_text"].map(step02._is_spam)]
        rows = clean if len(clean) else rows
        expected = np.array(rows["_vec"].tolist(), dtype=np.float32).mean(axis=0)
        expected = expected / np.linalg.norm(expected)
        assert vec.dtype == np.float32
        assert np.array_equal(vec, expected)


def test_file_without_record_id_is_refused(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    df = pd.read_parquet(step02._NEWS_EMBEDDINGS_PATH).drop(columns=["record_id"])
    df.to_parquet(step02._NEWS_EMBEDDINGS_PATH, index=False)
    assert step02._load_article_embeddings_by_ticker(["AAPL", "MSFT"]) == {}
