"""Context beside the price state: news flow, market regime, credit/banks, rotation board.

News is FORWARD-ONLY evidence: the store is ~all 2026 with no availability stamps before 2026, so it
cannot be tested historically (research/ai_correction_groups_2026-11-27/README.md §03-05). Only
records whose ``available_at`` is at or before the cutoff count, so a late run never sees news that
the decision time could not have seen. Price-recap headlines ("stock down 4%") are price action
restated; tone is reported with and without them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state.state import group_components

REPO = Path(__file__).resolve().parents[2]
NEWS_RECORDS = REPO / "signals/news/data/processed/news_records.parquet"
NEWS_EMBEDDINGS = REPO / "signals/news/data/processed/news_embeddings.parquet"
RECAP_RX = re.compile(
    r"(?:stock|shares?|price)\b.{0,40}\b(?:down|up|fall|falls|fell|rise|rises|rose|drop|drops|dropped|gain|gains|"
    r"slide|slides|slid|jump|jumps|sink|sinks|surge|surges|plunge|plunges|soar|soars|moved|tumble|tumbles|"
    r"climb|climbs|trading (?:lower|higher))\b.{0,30}\d+(?:\.\d+)?\s?%", re.I)
SECTOR_ETFS = ("XLK", "XLF", "XLI", "XLY", "XLRE", "XLB", "XLC", "XLV", "XLP", "XLE", "XLU")


def news_context(tickers, *, published_from: pd.Timestamp, cutoff: pd.Timestamp,
                 records_path: Path = NEWS_RECORDS, embeddings_path: Path = NEWS_EMBEDDINGS) -> dict:
    """Headline count and FinBERT tone for ``tickers``: published in [published_from, cutoff] and
    available by ``cutoff`` (both tz-aware UTC)."""
    import pyarrow.dataset as ds

    cols = ["record_id", "ticker", "headline", "published_at", "timestamp", "available_at"]
    t = ds.dataset(records_path).to_table(columns=cols, filter=ds.field("ticker").isin(list(tickers))).to_pandas()
    pub = pd.to_datetime(t["published_at"].fillna(t["timestamp"]), utc=True, errors="coerce")
    avail = pd.to_datetime(t["available_at"], utc=True, errors="coerce")
    t = t[(pub >= published_from) & (pub <= cutoff) & avail.notna() & (avail <= cutoff)]
    t = t.drop_duplicates(["ticker", "headline"])
    out = {"news_n": int(len(t)), "news_tickers": int(t["ticker"].nunique()) if len(t) else 0}
    if t.empty:
        return out
    e = ds.dataset(embeddings_path).to_table(
        columns=["record_id", "finbert_positive_score", "finbert_negative_score", "finbert_available"],
        filter=ds.field("record_id").isin(t["record_id"].dropna().unique().tolist())).to_pandas()
    j = t.merge(e, on="record_id", how="inner")
    j = j[j["finbert_available"].astype(bool)]
    if j.empty:
        return out
    j["net"] = j["finbert_positive_score"] - j["finbert_negative_score"]
    j["recap"] = j["headline"].fillna("").str.contains(RECAP_RX)
    for tag, d in (("", j), ("_ex_recap", j[~j["recap"]])):
        out[f"news_scored{tag}"] = int(len(d))
        if len(d):
            out[f"news_net_tone{tag}"] = float(d["net"].mean())
            out[f"news_neg_share{tag}"] = float((d["finbert_negative_score"] > 0.5).mean())
            out[f"news_pos_share{tag}"] = float((d["finbert_positive_score"] > 0.5).mean())
    worst = j[~j["recap"]].sort_values("finbert_negative_score", ascending=False).head(5)
    out["news_top_negative"] = json.dumps([f"[{r.ticker}] {str(r.headline)[:140]}" for r in worst.itertuples()])
    return out


def regime_context(decision_time) -> dict:
    try:
        from signals.market_regime.client import read_market_state

        d = read_market_state(decision_time).daily
        if d is None:
            return {"regime": None}
        return {"regime": d.regime, "regime_votes": d.vote_count, "regime_session": str(d.session),
                "regime_stale": bool(d.stale)}
    except Exception as exc:  # noqa: BLE001 - context only; the state row still writes
        return {"regime": None, "regime_error": f"{type(exc).__name__}: {exc}"[:200]}


def _cum(r: pd.Series, n: int) -> float:
    w = r.dropna().iloc[-n:]
    return float((1 + w).prod() - 1) if len(w) == n else float("nan")


def credit_context(ret: pd.DataFrame, asof: pd.Timestamp, n: int = 20) -> dict:
    r = ret.loc[:asof]
    out = {}
    if {"XLF", "SPY"} <= set(r.columns):
        out["xlf_vs_spy_20"] = _cum(r["XLF"], n) - _cum(r["SPY"], n)
    if {"HYG", "IEI"} <= set(r.columns):
        out["hyg_vs_iei_20"] = _cum(r["HYG"], n) - _cum(r["IEI"], n)
    return out


def rotation_board(panel: dict[str, pd.DataFrame], groups: dict[str, list[str]], bench_ret: pd.Series,
                   asofs: pd.DatetimeIndex, *, min_members: int = 8) -> pd.DataFrame:
    """Every group's 20-session relative slope and breadth on each of ``asofs``: where money goes."""
    rows = []
    for name, members in groups.items():
        present = [m for m in members if m in panel["ret"].columns]
        if len(present) < min_members:
            continue
        c = group_components(panel, present, bench_ret, min_members=min_members)
        for s in asofs:
            if s in c.index:
                r = c.loc[s]
                rows.append({"session": s, "group": name, "n": len(present), "rel_slope20": r["rel_slope20"],
                             "rel_vs_sma50": r["rel_vs_sma50"], "breadth20": r["breadth20"], "state": r["state"]})
    for etf in SECTOR_ETFS:
        if etf in panel["ret"].columns:
            for s in asofs:
                r = panel["ret"][etf].loc[:s]
                rows.append({"session": s, "group": f"etf:{etf}", "n": 1,
                             "rel_slope20": _cum(r, 20) - _cum(bench_ret.loc[:s], 20),
                             "rel_vs_sma50": np.nan, "breadth20": np.nan, "state": None})
    return pd.DataFrame(rows)
