"""News vs day type, June-Sept and December 2026 (the news archive is dense only from 2026-06).

Per session, from news known before 09:30 ET (``available_at``):
  overnight window: prior session 16:00 ET -> 09:30 ET; prior-day window: prior session 09:30-16:00 ET.
  counts of distinct headlines: all, macro_theme, index-tagged (SPY/QQQ/DIA/IWM), and keyword groups.
  The archive grew ~4x over the window, so each count is also divided by its trailing 20-session median.
  High-importance economic releases (TradingView importance 1): released before the open, or scheduled in-session.
Correlation (Spearman) with that day's rest-of-day trend ratio and net move from 10:00 and the full-day trend ratio.
With ~85 sessions a correlation must be about 0.22 in size to be distinguishable from zero.
Also lists the biggest overnight stories behind each X3 trend day and chop day.

    PYTHONPATH=. .venv/bin/python -W ignore research/day_type_2026-12-08/03_news.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTD = HERE / "outputs"
ET = "America/New_York"
NEWS = REPO / "signals/news/data/processed/news_records.parquet"
ECON = REPO / "signals/news/data/processed/economic_calendar_tradingview.parquet"
INDEX = {"SPY", "QQQ", "DIA", "IWM"}
KEYWORDS = {
    "fed_rates": r"\bfed\b|powell|fomc|rate cut|rate hike|interest rate|treasury yield|bond yield",
    "inflation": r"\bcpi\b|inflation|\bpce\b|\bppi\b|consumer price",
    "jobs": r"payroll|jobs report|unemployment|jobless|labor market",
    "trade_tariff": r"tariff|trade war|trade deal|sanction|export control",
    "geopolitics": r"\bwar\b|iran|israel|russia|ukraine|taiwan|missile|strike on|attack",
    "ai_chips": r"nvidia|\bai\b|chip|semiconductor|data center",
}


def sessions() -> pd.DataFrame:
    p = pd.read_parquet(REPO / "Data/research/day_type/panel_clock.parquet")
    d = p[p.clock_min == 600][["session", "rest_tr", "rest_move_atr", "day_tr", "day_type"]]
    d = d[((d.session >= "2026-06-01") & (d.session <= "2026-09-30")) | (d.session >= "2026-12-01")]
    all_sess = sorted(p.session.unique())
    prev = {s: all_sess[i - 1] for i, s in enumerate(all_sess) if i}
    d["prev_session"] = d.session.map(prev)
    return d.reset_index(drop=True)


def load_news() -> pd.DataFrame:
    cols = ["headline", "ticker", "catalyst_family", "available_at", "content_hash", "source"]
    t = pq.read_table(NEWS, columns=cols).to_pandas()
    t["avail"] = pd.to_datetime(t["available_at"], utc=True, errors="coerce", format="mixed")
    t = t[(t.avail >= "2026-05-01") & t.headline.notna()]
    t["hkey"] = t.headline.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    return t


def window_stats(t: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[dict, pd.DataFrame]:
    w = t[(t.avail >= start) & (t.avail < end)]
    heads = w.groupby("hkey").agg(headline=("headline", "first"), copies=("headline", "size"),
                                  macro=("catalyst_family", lambda s: (s == "macro_theme").any()),
                                  index=("ticker", lambda s: bool(set(s) & INDEX)))
    r = {"n_all": len(heads), "n_macro": int(heads.macro.sum()), "n_index": int(heads["index"].sum())}
    mi = heads[heads.macro | heads["index"]]
    for k, rx in KEYWORDS.items():
        r[f"kw_{k}"] = int(mi.headline.str.lower().str.contains(rx, regex=True).sum())
    return r, mi.sort_values("copies", ascending=False)


def main() -> None:
    OUTD.mkdir(parents=True, exist_ok=True)
    d = sessions()
    t = load_news()
    econ = pd.read_parquet(ECON)
    econ["ts"] = pd.to_datetime(econ["event_date"], utc=True)
    econ = econ[econ.importance.astype(str) == "1"]
    rows, stories = [], {}
    for r in d.itertuples():
        s, ps = pd.Timestamp(r.session), pd.Timestamp(r.prev_session)
        open_ = (s + pd.Timedelta(hours=9, minutes=30)).tz_localize(ET).tz_convert("UTC")
        close_ = (s + pd.Timedelta(hours=16)).tz_localize(ET).tz_convert("UTC")
        p_open = (ps + pd.Timedelta(hours=9, minutes=30)).tz_localize(ET).tz_convert("UTC")
        p_close = (ps + pd.Timedelta(hours=16)).tz_localize(ET).tz_convert("UTC")
        on, on_heads = window_stats(t, p_close, open_)
        pdy, _ = window_stats(t, p_open, p_close)
        e_pre = econ[(econ.ts >= p_close) & (econ.ts < open_)]
        e_in = econ[(econ.ts >= open_) & (econ.ts < close_)]
        rows.append({"session": r.session, **{f"on_{k}": v for k, v in on.items()},
                     **{f"pd_{k}": v for k, v in pdy.items()},
                     "econ_pre_open": len(e_pre), "econ_in_session": len(e_in),
                     "econ_events": "; ".join(sorted(set(e_pre.event) | set(e_in.event)))[:200]})
        stories[r.session.strftime("%Y-%m-%d")] = on_heads.head(3)["headline"].tolist()
    f = d.merge(pd.DataFrame(rows), on="session")
    count_cols = [c for c in f.columns if c.startswith(("on_", "pd_"))]
    for c in count_cols:
        f[c + "_rel"] = f[c] / f[c].rolling(20, min_periods=10).median().shift(1).replace(0, np.nan)
    feats = count_cols + [c + "_rel" for c in count_cols] + ["econ_pre_open", "econ_in_session"]
    res = []
    for c in feats:
        g = f[[c, "rest_tr", "rest_move_atr", "day_tr"]].dropna()
        if g[c].nunique() < 3:
            continue
        res.append({"feature": c, "n": len(g),
                    **{f"rho_{y}": spearmanr(g[c], g[y]).statistic for y in ("rest_tr", "rest_move_atr", "day_tr")}})
    res = pd.DataFrame(res).sort_values("rho_rest_move_atr", key=abs, ascending=False)
    print(f"sessions with news: {len(f)}  (a |rho| above ~{1.96 / np.sqrt(len(f) - 3):.2f} is distinguishable from zero)")
    print(res.round(3).head(20).to_string(index=False))
    big = res[(res[["rho_rest_tr", "rho_rest_move_atr", "rho_day_tr"]].abs() > 1.96 / np.sqrt(len(f) - 3)).any(axis=1)]
    print(f"\nfeatures past the noise line on any target: {len(big)} of {len(res)} (about {0.05 * 3 * len(res):.0f} expected by chance)")
    print(big.round(3).to_string(index=False))
    print("\nhigh-importance releases and day type:")
    f["has_release"] = (f.econ_pre_open + f.econ_in_session) > 0
    print(f.groupby("has_release")[["rest_move_atr", "rest_tr", "day_tr"]].agg(["count", "mean"]).round(2).to_string())
    print(f.groupby(["has_release", "day_type"]).size().unstack().to_string())
    x4 = pd.read_parquet(REPO / "research/level_confluence_trades_2026-12-07/outputs/x4_spreads_annotated.parquet")
    x4d = x4.groupby("session").agg(pnl=("pnl", "sum"), day_type=("day_type", "first"), tr=("trend_ratio", "first"))
    print("\nX3 trend days and chop days: biggest overnight stories (by copies across tickers/sources)")
    for label, g in (("TREND", x4d[x4d.day_type == "trend"].sort_values("tr", ascending=False).head(8)),
                     ("CHOP", x4d[x4d.day_type == "chop"].sort_values("tr").head(8))):
        for s, row in g.iterrows():
            ev = f.loc[f.session == pd.Timestamp(s), "econ_events"]
            print(f"  {label:5s} {s} trend ratio {row.tr:.2f} spreads ${row.pnl:+.0f} | releases: {ev.iloc[0] if len(ev) and ev.iloc[0] else '-'}")
            for h in stories.get(s, [])[:3]:
                print(f"         - {h[:130]}")
    f.to_parquet(OUTD / "news_features.parquet")
    res.to_csv(OUTD / "news_screen.csv", index=False)
    (OUTD / "news_stories.json").write_text(json.dumps(stories, indent=1))


if __name__ == "__main__":
    main()
