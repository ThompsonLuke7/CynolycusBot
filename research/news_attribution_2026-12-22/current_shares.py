"""Last-30-day kept shares under the current subject policy (reuses the inventory snapshot).

reasons.parquet is the 2026-12-22 01:31 ET snapshot written by inventory.py (news_records +
live ledger). clinicaltrials has no rows in the window, so the dropped summary column is moot.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from signals.news.subject import ELIGIBLE, VERSION, subject_reason  # noqa: E402

df = pd.read_parquet(HERE / "reasons.parquet", columns=["ticker", "timestamp", "source", "headline", "subject_reason"])
ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
df = df[ts >= ts.max() - pd.Timedelta(days=30)].copy()
assert not df["source"].eq("clinicaltrials").any()
df["now"] = [subject_reason(t, h, s) for t, h, s in zip(df.ticker, df.headline.fillna(""), df.source)]
df["kept"] = df["now"].isin(ELIGIBLE)
by = df.groupby("source").agg(rows=("kept", "size"), kept_pct=("kept", "mean")).sort_values("rows", ascending=False)
by["kept_pct"] = (100 * by["kept_pct"]).round(1)
reasons = (df[df["source"].isin(["google_news_rss", "finnhub", "alpaca_news"])]
           .groupby("source")["now"].value_counts(normalize=True).mul(100).round(1))
out = {"subject_policy": VERSION, "window_start": str(ts.max() - pd.Timedelta(days=30)),
       "rows": int(len(df)), "kept_pct_all": round(100 * df["kept"].mean(), 1),
       "by_source": by.head(12).reset_index().to_dict(orient="records"),
       "reasons_news_sources_pct": {f"{s}|{r}": v for (s, r), v in reasons.items() if v >= 1.0}}
(HERE / "current_shares.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
