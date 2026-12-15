"""Does Schwab's real-time level-one stream carry full-market (SIP) volume and prices, minute by minute?

Question (user 2026-12-14): use SIP, the full feed, as much as possible; if Schwab is the free way to get fuller live
data, can we stream it? This checks the stream we already record (scripts/stream_recorder/schwab_book_recorder.py,
LEVELONE_EQUITIES for 16 fixed names since 2026-12-03) against Alpaca's historical SIP and IEX 1-minute bars.

Method, per symbol and regular session (bar starts 09:30-15:59 ET):
  * TOTAL_VOLUME is Schwab's cumulative day volume. A minute's stream volume = the last TOTAL_VOLUME received in
    that minute minus the last one before it. Minutes are cut on Schwab's message timestamp (ms), so a print is
    counted when Schwab sent it, which is what a live consumer would see.
  * Minute close / high / low from LAST_PRICE updates (the stream is conflated, so high/low can miss extremes).
  * Compared with Alpaca SIP and IEX 1-minute bars (split-adjusted; no split in these days).
Also the delay between Schwab's message time and our receive time (WSL clock; can be ~1 s off).

Read-only: reads the recordings, 2 Alpaca requests per symbol-day. Writes out/stream_vs_sip.json and .csv.
Usage: PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/01_stream_vs_sip.py
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REC = REPO / "Data" / "stream_recordings" / "schwab"
OUT = Path(__file__).resolve().parent / "out"
DAYS = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]
NAMES = ["SPY", "QQQ", "AAPL", "NVDA", "AMD", "TLT", "GLD", "SLV"]
ET = "America/New_York"


def read_stream(day: str, names: list[str]) -> dict[str, pd.DataFrame]:
    """Per symbol: every update of TOTAL_VOLUME / LAST_PRICE with Schwab's ms timestamp and our receive time."""
    path = REC / day / "LEVELONE_EQUITIES.jsonl.gz"
    if not path.exists():
        path = REC / day / "LEVELONE_EQUITIES.jsonl"
    opener = gzip.open if path.suffix == ".gz" else open
    want = set(names)
    rows = defaultdict(list)
    with opener(path, "rt") as fh:
        for line in fh:
            if not any(f'"key":"{n}"' in line for n in want):
                continue
            msg = json.loads(line)
            ts, recv = msg["timestamp"], msg["recv_ns"] // 1_000_000
            for c in msg["content"]:
                k = c.get("key")
                if k in want and ("TOTAL_VOLUME" in c or "LAST_PRICE" in c):
                    rows[k].append((ts, recv, c.get("TOTAL_VOLUME", np.nan), c.get("LAST_PRICE", np.nan),
                                    c.get("TRADE_TIME_MILLIS", np.nan)))
    out = {}
    for k, r in rows.items():
        f = pd.DataFrame(r, columns=["ts", "recv", "total_volume", "last", "trade_ms"])
        f["t"] = pd.to_datetime(f["ts"], unit="ms", utc=True).dt.tz_convert(ET)
        out[k] = f.sort_values("ts", kind="stable").reset_index(drop=True)
    return out


def stream_minutes(f: pd.DataFrame, day: str) -> pd.DataFrame:
    open_ = pd.Timestamp(f"{day} 09:30", tz=ET)
    grid = pd.date_range(open_, periods=390, freq="1min")
    tv = f.dropna(subset=["total_volume"])
    tv = tv[tv["total_volume"] > 0]
    tv_at = pd.Series(tv["total_volume"].to_numpy(float), index=tv["t"]).groupby(level=0).last()
    # cumulative volume as of each minute end = last value received before the minute's end
    edges = grid.append(pd.DatetimeIndex([grid[-1] + pd.Timedelta(minutes=1)]))
    cum = tv_at.reindex(tv_at.index.union(edges)).ffill().reindex(edges)
    vol = pd.Series(np.diff(cum.to_numpy()), index=grid)
    px = f.dropna(subset=["last"])
    px = px[px["last"] > 0]
    m = pd.Series(px["last"].to_numpy(float), index=px["t"].dt.floor("1min"))
    m = m[(m.index >= grid[0]) & (m.index <= grid[-1])]
    g = m.groupby(level=0)
    return pd.DataFrame({"volume": vol, "close": g.last(), "high": g.max(), "low": g.min(), "updates": g.size()}).reindex(grid)


def alpaca_minutes(sym: str, day: str, feed: str) -> pd.DataFrame:
    from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday

    d = pd.Timestamp(day, tz=ET)
    # end at 20:00 ET: a later end on the current day is "recent SIP data", refused on the free plan
    b = fetch_intraday(ticker=sym, start=d.tz_convert("UTC"), end=(d + pd.Timedelta(hours=20)).tz_convert("UTC"),
                       timeframe="1Min", limit=None, adjustment="split", feed=feed, save_path="")
    b.index = pd.DatetimeIndex(pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert(ET))
    open_ = pd.Timestamp(f"{day} 09:30", tz=ET)
    return b[["open", "high", "low", "close", "volume"]].reindex(pd.date_range(open_, periods=390, freq="1min"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows, delays = [], []
    for day in DAYS:
        streams = read_stream(day, NAMES)
        for sym in NAMES:
            if sym not in streams:
                rows.append({"day": day, "symbol": sym, "note": "not in recording"})
                continue
            f = streams[sym]
            s = stream_minutes(f, day)
            sip, iex = alpaca_minutes(sym, day, "sip"), alpaca_minutes(sym, day, "iex")
            ok = s["volume"].notna() & sip["volume"].notna()
            sv, pv = s.loc[ok, "volume"], sip.loc[ok, "volume"]
            lag = {f"corr_lag{k:+d}": round(float(sv.corr(pv.shift(k))), 3) for k in (-1, 0, 1)}
            pc = s["close"].notna() & sip["close"].notna()
            close_bp = ((s.loc[pc, "close"] / sip.loc[pc, "close"] - 1).abs() * 1e4)
            hi_bp = ((sip.loc[pc, "high"] - s.loc[pc, "high"]) / sip.loc[pc, "close"] * 1e4)
            lo_bp = ((s.loc[pc, "low"] - sip.loc[pc, "low"]) / sip.loc[pc, "close"] * 1e4)
            rth = f[(f["t"] >= pd.Timestamp(f"{day} 09:30", tz=ET)) & (f["t"] < pd.Timestamp(f"{day} 16:00", tz=ET))]
            delays.append((rth["recv"] - rth["ts"]).to_numpy())
            rows.append({
                "day": day, "symbol": sym, "minutes": int(ok.sum()),
                "stream_over_sip": round(float(sv.sum() / pv.sum()), 3),
                "iex_over_sip": round(float(iex["volume"].sum() / sip["volume"].sum()), 3),
                "minute_ratio_median": round(float((sv / pv).median()), 3),
                "minute_ratio_p10": round(float((sv / pv).quantile(0.10)), 3),
                "minute_ratio_p90": round(float((sv / pv).quantile(0.90)), 3), **lag,
                "close_diff_bp_median": round(float(close_bp.median()), 2),
                "close_diff_bp_p95": round(float(close_bp.quantile(0.95)), 2),
                "high_missed_bp_median": round(float(hi_bp.median()), 2),
                "high_missed_bp_p95": round(float(hi_bp.quantile(0.95)), 2),
                "low_missed_bp_p95": round(float(lo_bp.quantile(0.95)), 2),
                "price_updates_per_min_median": float(s["updates"].median()),
                "minutes_without_price_update": int(s["close"].isna().sum()),
            })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "stream_vs_sip.csv", index=False)
    d = np.concatenate(delays) if delays else np.array([])
    summary = {
        "days": DAYS, "names": NAMES,
        "by_symbol": res.groupby("symbol")[["stream_over_sip", "iex_over_sip", "minute_ratio_median", "corr_lag+0",
                                            "close_diff_bp_median", "close_diff_bp_p95", "high_missed_bp_p95"]]
                        .median().round(3).to_dict(orient="index"),
        "receive_minus_schwab_ms": {q: float(np.percentile(d, p)) for q, p in
                                    (("p50", 50), ("p90", 90), ("p99", 99))} if d.size else {},
    }
    (OUT / "stream_vs_sip.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(res.drop(columns=[c for c in res.columns if c.startswith("low_")]).to_string(index=False))
    print(json.dumps(summary["by_symbol"], indent=1))
    print("receive minus Schwab message time (ms):", summary["receive_minus_schwab_ms"])


if __name__ == "__main__":
    main()
