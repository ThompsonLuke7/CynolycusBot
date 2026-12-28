"""Inventory of the news stores and the attribution outcome of every record.

Reads only identity columns (no text bodies). Writes inventory.json and a
per-record reasons parquet used by sample.py. Raw stores are read-only.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.news.subject import VERSION, subject_reasons  # noqa: E402
from signals.news import ticker_relevance as tr  # noqa: E402

OUT = Path(__file__).resolve().parent
P = REPO / "signals/news/data/processed"
COLS = ["record_id", "ticker", "timestamp", "source", "headline", "url"]


def load(path, origin):
    cols = [c for c in COLS if c in pq.ParquetFile(path).schema_arrow.names]
    df = pd.read_parquet(path, columns=cols)
    # summary only matters for clinicaltrials sponsor proof
    if "summary" in pq.ParquetFile(path).schema_arrow.names:
        s = pd.read_parquet(path, columns=["summary", "source"])
        df["summary"] = s["summary"].where(s["source"].eq("clinicaltrials"))
    df["origin"] = origin
    return df


def main():
    t0 = time.time()
    news = load(P / "news_records.parquet", "news")
    live = load(P / "live_catalyst_records.parquet", "live")
    df = pd.concat([news, live], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)
    t1 = time.time()
    df["subject_reason"] = subject_reasons(df)
    t_subject = time.time() - t1
    t1 = time.time()
    old = [tr.classify(t, h, require_company_name=(s == "alpaca_news"))[0]
           if isinstance(h, str) and isinstance(t, str) else True
           for t, h, s in zip(df["ticker"], df["headline"], df["source"])]
    df["old_relevant"] = old
    t_old = time.time() - t1
    print(f"subject {t_subject:.0f}s, old {t_old:.0f}s", flush=True)
    df["eligible"] = df["subject_reason"].isin(["issuer", "structured"])
    df.drop(columns=["summary"], errors="ignore").to_parquet(OUT / "reasons.parquet", index=False)

    recent = df[df["timestamp"] >= pd.Timestamp("2026-11-22", tz="UTC")]
    def table(frame):
        g = frame.groupby("source")
        return pd.DataFrame({"rows": g.size(), "tickers": g["ticker"].nunique(),
                             "first": g["timestamp"].min().dt.strftime("%Y-%m-%d"),
                             "last": g["timestamp"].max().dt.strftime("%Y-%m-%d"),
                             "eligible_pct": (g["eligible"].mean() * 100).round(1),
                             "old_kept_pct": (g["old_relevant"].mean() * 100).round(1)}).sort_values("rows", ascending=False)
    inv = {"subject_policy": VERSION, "rows": len(df), "seconds_subject": round(t_subject, 1),
           "all": table(df).reset_index().to_dict("records"),
           "last_30d": table(recent).reset_index().to_dict("records"),
           "reasons_all": df["subject_reason"].value_counts().to_dict(),
           "reasons_30d": recent["subject_reason"].value_counts().to_dict()}
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1, default=str))
    pd.set_option("display.width", 200)
    print(table(df).to_string()); print(table(recent).to_string())
    print(df["subject_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
