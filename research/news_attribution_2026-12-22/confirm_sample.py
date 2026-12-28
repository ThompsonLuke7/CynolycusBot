"""Fresh blind confirmation sample for the frozen issuer-subject@6 rules.

Same window and sources as sample.py; strata = source x eligible under the
CURRENT code; excludes every record already labeled (dev, test, and Codex's
2026-12-21 sets). Scored once with score.py confirm.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from signals.news.subject import ELIGIBLE, VERSION, subject_reasons  # noqa: E402
from signals.news.ticker_relevance import company_names  # noqa: E402

PER_STRATUM = 30
ROUNDS = {"confirm": 202612221, "final": 202612222}  # one fresh sample per frozen rule version


def main(name="confirm"):
    seed = ROUNDS[name]
    r = pd.read_parquet(HERE / "reasons.parquet")
    r = r[(r["timestamp"] >= pd.Timestamp("2026-11-22", tz="UTC"))
          & r["source"].isin(["google_news_rss", "finnhub", "alpaca_news"])]
    used = set(pd.read_parquet(HERE / "sample_key.parquet")["record_id"].astype(str))
    for prior in ROUNDS:
        if prior != name and (HERE / f"{prior}_key.parquet").exists():
            used |= set(pd.read_parquet(HERE / f"{prior}_key.parquet")["record_id"].astype(str))
    for f in (REPO / "research/news_attribution_2026-12-21").glob("*.csv"):
        used |= set(pd.read_csv(f)["record_id"].astype(str))
    r = r[~r["record_id"].astype(str).isin(used)].drop_duplicates(["ticker", "headline"]).copy()
    r["reason_current"] = subject_reasons(r)
    r["eligible_current"] = r["reason_current"].isin(ELIGIBLE)
    parts = []
    for (src, elig), g in r.groupby(["source", "eligible_current"]):
        parts.append(g.sample(min(len(g), PER_STRATUM), random_state=seed).assign(stratum_size=len(g)))
    s = pd.concat(parts, ignore_index=True)
    summ = pd.read_parquet(REPO / "signals/news/data/processed/news_records.parquet",
                           columns=["record_id", "summary"], filters=[("record_id", "in", list(s["record_id"]))])
    s = s.merge(summ.drop_duplicates("record_id"), on="record_id", how="left")
    s["company"] = s["ticker"].map(company_names()).fillna("")
    s["snippet"] = s["summary"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str[:220]
    s = s.sample(frac=1, random_state=seed).reset_index(drop=True)
    s["n"] = range(1, len(s) + 1)
    s["half"] = name
    s["policy"] = VERSION
    # score.py stratifies on `eligible`; for this sample that is the frozen policy's verdict
    s["eligible"] = s["eligible_current"]
    s.drop(columns=["summary"]).to_parquet(HERE / f"{name}_key.parquet", index=False)
    s[["n", "ticker", "company", "source", "headline", "snippet"]].to_csv(HERE / f"blind_{name}.csv", index=False)
    print(VERSION, len(s)); print(s.groupby(["source", "eligible"])["stratum_size"].first())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "confirm")
