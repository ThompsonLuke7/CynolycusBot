"""Per-meeting table for the FOMC study: tone, decision, dots, regime, and SPY/SHY/IEF prices at the fixed clocks.

Inputs:
- Data/research/fomc/events.parquet (01_events.py)
- FRED caches (02_fetch.py)
- SPY SIP minute store
- Schwab daily $SPX/$VIX cache
- SHY/IEF SIP 1-minute bars on event days, fetched here from Alpaca (free) and cached

Tone: tim9510019/FOMC-RoBERTa, an ungated copy of gtfintechlab/FOMC-RoBERTa. Labels verified on hand-written
sentences: 0 dovish, 1 hawkish, 2 neutral. Run on CPU.

Output: Data/research/fomc/meetings.parquet. One row per scheduled statement 2016-01-27..2026-09-16 (sealed
2026-10-28 excluded), plus the tone of every statement since 2010 for the change measure.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.calendar import next_trading_day, prev_trading_day

REPO = Path(__file__).resolve().parents[2]
D = REPO / "Data" / "research" / "fomc"
FRED = D / "raw" / "fred"
MIN = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"
DAILY = REPO / "Data" / "research" / "day_type" / "raw" / "schwab_daily_indices_20261208.parquet"
ETF_CACHE = D / "raw" / "shy_ief_1m_sip_event_days.parquet"
OUT = D / "meetings.parquet"
TONE_CACHE = D / "tone_sentences.parquet"
ET = ZoneInfo("America/New_York")
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2026-09-30")  # sealed 2026-10-28 excluded
CLOCKS = {"p0": "13:59", "p2": "14:01", "p5": "14:04", "p15": "14:14", "p30": "14:29", "pc": "15:59"}


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z])", text)
    return [p.strip() for p in parts if len(p.strip()) > 25]


def tone_table(ev: pd.DataFrame) -> pd.DataFrame:
    if TONE_CACHE.exists():
        return pd.read_parquet(TONE_CACHE)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "tim9510019/FOMC-RoBERTa"
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModelForSequenceClassification.from_pretrained(name).eval()
    rows = []
    for _, r in ev.iterrows():
        ss = sentences(r["text"])
        with torch.no_grad():
            p = mod(**tok(ss, return_tensors="pt", padding=True, truncation=True, max_length=256)).logits.softmax(-1)
        for s, pr in zip(ss, p.numpy()):
            rows.append({"date": r["date"], "sentence": s, "p_dove": pr[0], "p_hawk": pr[1], "p_neut": pr[2],
                         "label": ["dovish", "hawkish", "neutral"][int(pr.argmax())]})
    t = pd.DataFrame(rows)
    t.to_parquet(TONE_CACHE, index=False)
    return t


def minute_bars(days: list[pd.Timestamp]) -> pd.DataFrame:
    months = sorted({d.strftime("%Y-%m") for d in days})
    b = pd.concat([pd.read_parquet(MIN / f"{m}.parquet") for m in months if (MIN / f"{m}.parquet").exists()])
    b["et"] = b["timestamp"].dt.tz_convert(ET)
    b["session"] = b["et"].dt.normalize().dt.tz_localize(None)
    b["hm"] = b["et"].dt.strftime("%H:%M")
    return b[b["session"].isin(days) & (b["hm"] >= "09:30") & (b["hm"] <= "15:59")]


def price_at(g: pd.DataFrame, hm: str) -> float:
    x = g[g["hm"] <= hm]
    return float(x["close"].iloc[-1]) if len(x) else np.nan


def etf_bars(days: list[pd.Timestamp]) -> pd.DataFrame:
    have = pd.read_parquet(ETF_CACHE) if ETF_CACHE.exists() else pd.DataFrame()
    done = set(have["session"]) if len(have) else set()
    todo = [d for d in days if d not in done]
    if todo:
        from alpaca.data.timeframe import TimeFrame
        from scripts.research_data.fetch_research_bars_1m_ext import _client, _get_bars
        cl = _client()
        new = []
        for d in todo:
            s = datetime(d.year, d.month, d.day, 13, 0, tzinfo=ET)
            x = _get_bars(cl, ["SHY", "IEF"], TimeFrame.Minute, s, s + timedelta(hours=3, minutes=5), "raw", "sip")
            x["session"] = d
            new.append(x)
        have = pd.concat([have, *new], ignore_index=True)
        have.to_parquet(ETF_CACHE, index=False)
    have = have.copy()
    have["et"] = pd.to_datetime(have["timestamp"], utc=True).dt.tz_convert(ET)
    have["hm"] = have["et"].dt.strftime("%H:%M")
    return have


def fred(sid: str) -> pd.Series:
    f = pd.read_parquet(next(FRED.glob(f"{sid}_2026*.parquet")))
    f = f[f["value"] != "."]
    return pd.Series(f["value"].astype(float).to_numpy(), index=pd.to_datetime(f["date"]))


def main() -> None:
    ev = pd.read_parquet(D / "events.parquet")
    tone = tone_table(ev)
    g = tone.groupby("date")
    st = pd.DataFrame({"n_sent": g.size(),
                       "hawk": g["label"].apply(lambda s: (s == "hawkish").sum()),
                       "dove": g["label"].apply(lambda s: (s == "dovish").sum())})
    st["tone"] = (st["hawk"] - st["dove"]) / st["n_sent"]
    st["tone_soft"] = g.apply(lambda x: (x["p_hawk"] - x["p_dove"]).mean())
    st["tone_change"] = st["tone"].diff()
    st["tone_soft_change"] = st["tone_soft"].diff()

    m = ev[(ev["date"] >= START) & (ev["date"] <= END)].copy().set_index("date")
    m = m.join(st)
    days = list(m.index)

    # Decision: upper target after vs before (FRED values carry the effective date, often the next day).
    up = fred("DFEDTARU")
    m["decision_bp"] = [round(100 * (up[:d + pd.Timedelta(days=3)].iloc[-1] - up[:d - pd.Timedelta(days=1)].iloc[-1]))
                        for d in days]
    m["decision"] = np.sign(m["decision_bp"]).map({1: "hike", -1: "cut", 0: "hold"})
    prior = up.diff()
    m["cycle"] = ["hiking" if (prior[d - pd.Timedelta(days=180):d - pd.Timedelta(days=1)] > 0).any() else
                  "cutting" if (prior[d - pd.Timedelta(days=180):d - pd.Timedelta(days=1)] < 0).any() else "hold"
                  for d in days]

    cpi = fred("CPIAUCNS")
    yoy = cpi.pct_change(12) * 100
    m["cpi_yoy_lag2"] = [yoy[:(d - pd.DateOffset(months=2)).replace(day=1)].iloc[-1] for d in days]

    # Dots: next-year median vs the previous SEP's projection for the same year.
    dots = pd.read_parquet(FRED / "FEDTARMD_vintages_20261208.parquet")
    dots = dots[dots["value"] != "."].assign(value=lambda x: x["value"].astype(float),
                                             vintage=lambda x: pd.to_datetime(x["vintage"]), year=lambda x: x["year"].astype(int))
    vints = sorted(dots["vintage"].unique())
    dch = {}
    for i, v in enumerate(vints[1:], 1):
        y = v.year + 1
        a = dots[(dots.vintage == v) & (dots.year == y)]["value"]
        b = dots[(dots.vintage == vints[i - 1]) & (dots.year == y)]["value"]
        if len(a) and len(b):
            dch[pd.Timestamp(v)] = round(100 * (a.iloc[0] - b.iloc[0]))
    m["dots_change_bp"] = [dch.get(d, np.nan) for d in days]

    # Regime from the Schwab daily cache (prior session only).
    dl = pd.read_parquet(DAILY)
    dl["date"] = pd.to_datetime(dl["date"])
    spx = dl[dl.symbol == "$SPX"].set_index("date").sort_index()
    vix = dl[dl.symbol == "$VIX"].set_index("date")["close"].sort_index()
    sma200 = spx["close"].rolling(200).mean()
    tr = pd.concat([spx["high"] - spx["low"], (spx["high"] - spx["close"].shift()).abs(),
                    (spx["low"] - spx["close"].shift()).abs()], axis=1).max(axis=1)
    atr_pct = (tr.rolling(20).mean() / spx["close"]) * 100
    pdays = [pd.Timestamp(prev_trading_day(d.date())) for d in days]
    m["vix_prev"] = [vix[:p].iloc[-1] for p in pdays]
    m["spx_above_200"] = [bool(spx["close"][:p].iloc[-1] > sma200[:p].iloc[-1]) for p in pdays]
    m["atr20_pct_prev"] = [atr_pct[:p].iloc[-1] for p in pdays]

    # SPY prices.
    ndays = [pd.Timestamp(next_trading_day(d.date())) for d in days]
    bars = minute_bars(sorted(set(days) | set(pdays) | set(ndays)))
    by = dict(tuple(bars.groupby("session")))
    for k, hm in CLOCKS.items():
        m[k] = [price_at(by[d], hm) if d in by else np.nan for d in days]
    m["prev_close"] = [price_at(by[p], "15:59") if p in by else np.nan for p in pdays]
    m["next_close"] = [price_at(by[n], "15:59") if n in by else np.nan for n in ndays]
    # Timing check: minute of the largest absolute 1-minute return 13:30-15:59.
    tm = []
    for d in days:
        x = by[d][by[d]["hm"] >= "13:30"].set_index("hm")["close"]
        r = x.pct_change().abs()
        tm.append(r.idxmax() if len(r.dropna()) else None)
    m["max_move_minute"] = tm
    m["hi_14_16"] = [by[d][(by[d]["hm"] >= "14:00")]["high"].max() for d in days]
    m["lo_14_16"] = [by[d][(by[d]["hm"] >= "14:00")]["low"].min() for d in days]

    etf = etf_bars(days)
    for sym in ("SHY", "IEF"):
        e = dict(tuple(etf[etf["symbol"] == sym].groupby("session")))
        for k in ("p0", "p5", "p30"):
            m[f"{sym.lower()}_{k}"] = [price_at(e[d], CLOCKS[k]) if d in e else np.nan for d in days]

    m = m.reset_index()
    m.drop(columns=["text", "vote_text"]).to_parquet(OUT, index=False)
    print(f"{len(m)} meetings {m.date.min().date()}..{m.date.max().date()}")
    print("missing:", m[["p0", "p5", "p30", "pc", "prev_close", "next_close", "shy_p0", "shy_p5", "ief_p5"]].isna().sum().to_dict())
    print("decisions:", m["decision"].value_counts().to_dict(), "| cycle:", m["cycle"].value_counts().to_dict())
    print("timing: largest 1-min move at", m["max_move_minute"].value_counts().head(6).to_dict())
    print("tone by decision:", m.groupby("decision")[["tone", "tone_change"]].mean().round(3).to_dict())
    print("dots meetings:", m["dots_change_bp"].notna().sum())


if __name__ == "__main__":
    main()
