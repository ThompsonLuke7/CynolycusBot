"""Replay recorded LEVELONE_EQUITIES days through the live minute-bar builder and compare its bars with Alpaca SIP.

This is the builder the recorder runs (scripts/stream_recorder/minute_bars.py), fed the messages exactly as recorded
(Schwab timestamp for the minute, our receive time as the clock that finalizes minutes). Checks, per symbol-day,
regular session: which minutes have a bar on each side, volume ratio, minute volume correlation, close difference.

Read-only (recordings + 2 Alpaca requests per symbol-day); writes to a temporary folder and out/replay_builder.json.
Usage: PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/03_replay_builder.py
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.stream_recorder.minute_bars import MinuteBarBuilder, read_bars  # noqa: E402

REC = REPO / "Data" / "stream_recordings" / "schwab"
OUT = Path(__file__).resolve().parent / "out" / "replay_builder.json"
DAYS = ["2026-12-10", "2026-12-11"]
NAMES = ["SPY", "QQQ", "AAPL", "NVDA", "AMD", "TLT", "GLD", "SLV"]
ET = "America/New_York"


def replay(day: str, root: Path) -> pd.DataFrame:
    b = MinuteBarBuilder(root=root, background_compaction=False)
    path = REC / day / "LEVELONE_EQUITIES.jsonl.gz"
    subscribed = False
    with gzip.open(path, "rt") as fh:
        for line in fh:
            msg = json.loads(line)
            now_ms = msg["recv_ns"] // 1_000_000
            if not subscribed:
                b.on_subscribed(now_ms)
                subscribed = True
            b.tick(now_ms)
            b.on_items(msg.get("content") or [], msg["timestamp"])
    b.close(now_ms + 120_000)
    return read_bars(root / day)


def sip(sym: str, day: str) -> pd.DataFrame:
    from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday

    d = pd.Timestamp(day, tz=ET)
    f = fetch_intraday(ticker=sym, start=d.tz_convert("UTC"), end=(d + pd.Timedelta(hours=20)).tz_convert("UTC"),
                       timeframe="1Min", limit=None, adjustment="split", feed="sip", save_path="")
    f.index = pd.DatetimeIndex(pd.to_datetime(f["timestamp"], utc=True))
    return f[["open", "high", "low", "close", "volume"]]


def main() -> None:
    rows = []
    for day in DAYS:
        with tempfile.TemporaryDirectory() as tmp:
            bars = replay(day, Path(tmp))
        lo, hi = pd.Timestamp(f"{day} 09:30", tz=ET), pd.Timestamp(f"{day} 16:00", tz=ET)
        for sym in NAMES:
            s = bars[bars["symbol"] == sym].set_index("minute")
            s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
            s = s[(s.index >= lo) & (s.index < hi)]
            a = sip(sym, day)
            a = a[(a.index >= lo) & (a.index < hi)]
            j = s.join(a, rsuffix="_sip", how="outer")
            both = j["close"].notna() & j["close_sip"].notna()
            rows.append({
                "day": day, "symbol": sym, "builder_bars": int(j["close"].notna().sum()),
                "sip_bars": int(j["close_sip"].notna().sum()), "both": int(both.sum()),
                "volume_ratio": round(float(s["volume"].sum() / a["volume"].sum()), 4),
                "minute_volume_corr": round(float(j.loc[both, "volume"].corr(j.loc[both, "volume_sip"])), 4),
                "close_diff_bp_median": round(float(((j.loc[both, "close"] / j.loc[both, "close_sip"] - 1).abs()
                                                     * 1e4).median()), 2),
                "close_diff_bp_p95": round(float(((j.loc[both, "close"] / j.loc[both, "close_sip"] - 1).abs()
                                                  * 1e4).quantile(0.95)), 2),
                "complete_share": round(float(s["complete"].mean()), 4) if len(s) else None,
            })
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
