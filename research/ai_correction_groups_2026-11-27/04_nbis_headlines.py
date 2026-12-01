import pyarrow.dataset as ds, pandas as pd, warnings
warnings.filterwarnings("ignore")
t = ds.dataset("signals/news/data/processed/news_records.parquet").to_table(
    columns=["record_id", "ticker", "headline", "timestamp", "published_at", "available_at"],
    filter=ds.field("ticker").isin(["NBIS", "NVDA", "CRWV", "ORCL"])).to_pandas()
t["ts"] = pd.to_datetime(t["published_at"].fillna(t["timestamp"]), utc=True, errors="coerce").dt.tz_convert("America/New_York")
e = ds.dataset("signals/news/data/processed/news_embeddings.parquet").to_table(
    columns=["record_id", "finbert_negative_score"], filter=ds.field("record_id").isin(t.record_id.dropna().unique().tolist())).to_pandas()
t = t.merge(e, on="record_id", how="left")
for tk, lo, hi in [("NBIS", "2026-10-09", "2026-10-17"), ("NBIS", "2026-09-20", "2026-10-07")]:
    w = t[(t.ticker == tk) & (t.ts >= lo) & (t.ts < hi)].drop_duplicates("headline")
    print(f"\n== {tk} {lo}..{hi}: {len(w)} headlines; most negative:")
    for _, r in w.sort_values("finbert_negative_score", ascending=False).head(10).sort_values("ts").iterrows():
        print(f"  {r.ts:%m-%d %H:%M} neg={r.finbert_negative_score:.2f} {str(r.headline)[:125]}")
