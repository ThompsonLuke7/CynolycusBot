import pyarrow.dataset as ds, pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
p = "signals/news/data/processed/news_records.parquet"
core = ["NVDA", "AMD", "AVGO", "MU", "TSM", "SMCI", "ORCL", "CRWV", "NBIS", "VRT", "CEG", "VST"]
t = ds.dataset(p).to_table(columns=["record_id", "ticker", "headline", "timestamp", "published_at", "available_at"],
                           filter=ds.field("ticker").isin(core + ["QQQ", "SPY"])).to_pandas()
t["ts"] = pd.to_datetime(t["published_at"].fillna(t["timestamp"]), utc=True, errors="coerce").dt.tz_convert("America/New_York")
t = t[(t.ts >= "2026-08-15") & (t.ts < "2026-11-27")].drop_duplicates(["ticker", "headline"])
h = t["headline"].fillna("").str.lower()
topics = {
    "nvda_ceo_scandal": r"(jensen|huang).*(scandal|oust|remov|resign|step down|probe|investigat|intelligence|reinstat|succession)|(scandal|oust|remov|resign|probe|investigat|intelligence|reinstat|succession).*(jensen|huang)|nvidia scandal",
    "dc_regulation": r"data ?cent(er|re).*(moratorium|regulat|ban|permit|restrict|zoning|pause|bill)|(moratorium|regulat|ban|permit|restrict|zoning|pause).*data ?cent(er|re)",
    "midterm": r"midterm|election night|democrats? (win|sweep|take|flip)|blue wave",
    "ai_bubble/capex_fear": r"bubble|capex (fear|cut|concern)|spending fears|overbuil|circular",
}
for k, rx in topics.items():
    m = t[h.str.contains(rx, regex=True)]
    first = m.sort_values("ts").head(3)
    wk = m.groupby(m.ts.dt.to_period("W").astype(str)).size()
    print(f"\n== {k}: {len(m)} headlines; first: ")
    for _, r in first.iterrows():
        print(f"   {r.ts:%Y-%m-%d %H:%M} [{r.ticker}] {str(r.headline)[:120]}")
    print("   per week:", {w[5:10]: int(n) for w, n in wk.items()})
# FinBERT tone per week for the core basket (records joined to embeddings)
e = ds.dataset("signals/news/data/processed/news_embeddings.parquet").to_table(
    columns=["record_id", "finbert_positive_score", "finbert_negative_score", "finbert_available"],
    filter=ds.field("record_id").isin(t["record_id"].dropna().unique().tolist())).to_pandas()
j = t[t.ticker.isin(core)].merge(e, on="record_id", how="inner")
j = j[j.finbert_available.astype(bool)]
j["net"] = j.finbert_positive_score - j.finbert_negative_score
j["neg"] = (j.finbert_negative_score > 0.5).astype(float); j["pos"] = (j.finbert_positive_score > 0.5).astype(float)
w = j.groupby(j.ts.dt.to_period("W").astype(str)).agg(n=("net", "size"), net_tone=("net", "mean"), neg_share=("neg", "mean"), pos_share=("pos", "mean"))
print("\nCore AI basket FinBERT tone by week (pub time):"); print(w.round(3).to_string())
nb = j[j.ticker == "NBIS"]
wn = nb.groupby(nb.ts.dt.to_period("W").astype(str)).agg(n=("net", "size"), net_tone=("net", "mean"), neg_share=("neg", "mean"), pos_share=("pos", "mean"))
print("\nNBIS FinBERT tone by week:"); print(wn.round(3).to_string())
