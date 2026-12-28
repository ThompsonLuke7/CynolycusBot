"""Blind, stratified labeling sample for attribution precision/recall.

Strata = source x (eligible under the policy being tested). Records Codex used
to develop issuer-subject@4 (research/news_attribution_2026-12-21/*.csv) are
excluded so the sample is out-of-sample for that rule. The labeling file shows
ticker, company name, headline and a summary snippet only (no classifier
output). Two halves: dev (may be used to fix rules) and test (scored once).
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.news.ticker_relevance import company_names  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCES = ["google_news_rss", "finnhub", "alpaca_news"]
PER_STRATUM = 35
SEED = 20261222


def main():
    r = pd.read_parquet(HERE / "reasons.parquet")
    r = r[(r["timestamp"] >= pd.Timestamp("2026-11-22", tz="UTC")) & r["source"].isin(SOURCES)]
    used = set()
    for f in (REPO / "research/news_attribution_2026-12-21").glob("*.csv"):
        used |= set(pd.read_csv(f)["record_id"].astype(str))
    r = r[~r["record_id"].astype(str).isin(used)]
    # one row per (ticker, headline) so duplicates across origins don't double-count
    r = r.drop_duplicates(["ticker", "headline"])
    rows = []
    for (src, elig), g in r.groupby(["source", "eligible"]):
        take = g.sample(min(len(g), 2 * PER_STRATUM), random_state=SEED)
        take = take.assign(half=["dev" if i % 2 == 0 else "test" for i in range(len(take))],
                           stratum_size=len(g))
        rows.append(take)
    s = pd.concat(rows, ignore_index=True)
    summ = pd.read_parquet(REPO / "signals/news/data/processed/news_records.parquet",
                           columns=["record_id", "summary"], filters=[("record_id", "in", list(s["record_id"]))])
    s = s.merge(summ.drop_duplicates("record_id"), on="record_id", how="left")
    names = company_names()
    s["company"] = s["ticker"].map(names).fillna("")
    s["snippet"] = s["summary"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str[:220]
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["n"] = range(1, len(s) + 1)
    s.drop(columns=["summary"]).to_parquet(HERE / "sample_key.parquet", index=False)
    for half in ("dev", "test"):
        blind = s.loc[s["half"].eq(half), ["n", "ticker", "company", "source", "headline", "snippet"]]
        blind.to_csv(HERE / f"blind_{half}.csv", index=False)
        print(half, len(blind))
    print(s.groupby(["source", "eligible"])["stratum_size"].first())


if __name__ == "__main__":
    main()
