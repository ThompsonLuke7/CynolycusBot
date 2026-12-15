"""Nightly check of the Schwab-stream minute bars against Alpaca SIP 1-minute bars, and SIP refill of the stream's gaps.

Why: the recorder's minute bars (scripts/stream_recorder/minute_bars.py) are only worth using live if they keep
matching SIP, the feed the SPY day trader and swing_30m retrains are trained on. The replay of two recorded days
matched at 98.9-99.98% of SIP volume, minute correlation >= 0.997, closes within ~1 bp at the median
(research/live_feed_sip_vs_schwab_2026-12-14); this re-measures it on every recorded day, for every name.

What, per recorded day {root}/{YYYY-MM-DD}/:
  * fetches Alpaca SIP 1-minute bars (raw prices, as the stream) for the day's stream symbols plus the names the
    recorder would subscribe now (so a name missing from the stream shows up), ~70-120 requests a day;
  * per symbol: bars in each source, volume ratio stream/SIP, minute-volume correlation, close difference in bp
    on minutes in both, incomplete (gap) rows -> {root}/_checks/{day}.parquet;
  * a summary with a plain verdict -> {root}/_checks/{day}.json. OK needs: volume within 3% of SIP over all names,
    median close difference <= 2 bp, and no name with >= 1M SIP shares that the stream missed entirely;
  * SIP bars for every minute the stream did not fully cover (gaps.json, rows flagged complete=False) ->
    {root}/{day}/sip_fill.parquet; minute_bars.read_bars(day_dir, fill=True) swaps them in.

Windows: SIP is refused for the newest 15 minutes on our plan, and the nightly pipeline runs at 16:45 ET, so a day is
first checked over the regular session (09:30-16:00 ET, "rth") and re-checked over 04:00-20:00 ET ("full") on a
later night. Days with a full check are skipped; only the last --days days are looked at.

Runs inside nightly_market_data.sh (best effort, holds the data-jobs lock, so this is the only Alpaca worker then).
    .venv/bin/python -u -m scripts.stream_recorder.sip_check [--day 2026-12-15] [--window rth|full]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.stream_recorder.minute_bars import BARS_FILE, GAPS_FILE, LIVE_GLOB, SIP_FILL_FILE, read_bars

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "Data" / "stream_recordings" / "schwab_equity_bars_1m"
CHECKS = "_checks"
URL = "https://data.alpaca.markets/v2/stocks/bars"
ET = ZoneInfo("America/New_York")
SIP_DELAY = timedelta(minutes=20)
WINDOWS = {"rth": ("09:30", "16:00"), "full": ("04:00", "20:00")}
BATCH = 200                       # symbols per request (paging is by underlying minutes, so this barely matters)
PER_MINUTE = 150.0                # of the account's 200
OK_VOL = (0.97, 1.03)             # stream/SIP volume over all names
OK_CLOSE_BP = 2.0                 # median |close difference| on minutes in both
BIG_MISS_SHARES = 1_000_000       # a name with this much SIP volume and no stream bar = a subscription problem
MIN_SIP_VOL = 100_000             # per-name ratios are only judged above this volume
VERSION = "schwab-bars-sip-check@1"

log = logging.getLogger("sip_check")


def window_bounds(day: str, window: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    a, b = WINDOWS[window]
    return pd.Timestamp(f"{day} {a}", tz=ET), pd.Timestamp(f"{day} {b}", tz=ET)


def fetch_sip_1m(session, headers: dict, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp,
                 per_minute: float | None = None) -> tuple[pd.DataFrame, int]:
    """Alpaca SIP 1-minute bars, raw prices, bar start in [start, end). Returns (symbol, minute, OHLCV, trade_count)."""
    from scripts.research_data.fetch_swing_30m_sip import bars_frame

    gap, last, n, frames = 60.0 / (per_minute or PER_MINUTE), 0.0, 0, []
    for i in range(0, len(symbols), BATCH):
        token, backoff = None, 5.0
        while True:
            params = {"symbols": ",".join(symbols[i:i + BATCH]), "timeframe": "1Min", "feed": "sip",
                      "adjustment": "raw", "limit": 10000,
                      "start": start.tz_convert("UTC").isoformat().replace("+00:00", "Z"),
                      "end": (end - pd.Timedelta(seconds=1)).tz_convert("UTC").isoformat().replace("+00:00", "Z")}
            if token:
                params["page_token"] = token
            time.sleep(max(0.0, gap - (time.monotonic() - last)))
            last = time.monotonic()
            r = session.get(URL, headers=headers, params=params, timeout=90)
            n += 1
            if r.status_code == 429 or r.status_code >= 500:
                log.warning("HTTP %s: backing off %.0f s", r.status_code, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 300.0)
                continue
            r.raise_for_status()
            body = r.json()
            frames.append(bars_frame(body.get("bars") or {}))
            token = body.get("next_page_token")
            if not token:
                break
    f = pd.concat(frames, ignore_index=True) if frames else bars_frame({})
    f = f.rename(columns={"timestamp": "minute"}).drop(columns=["vwap"])
    return f.drop_duplicates(["symbol", "minute"], keep="last").reset_index(drop=True), n


def compare(stream: pd.DataFrame, sip: pd.DataFrame) -> pd.DataFrame:
    """Per symbol: bars in each source, volume ratio, minute-volume correlation, close difference (bp), gap rows."""
    s = stream[["symbol", "minute", "close", "volume", "complete"]]
    p = sip[["symbol", "minute", "close", "volume"]]
    m = s.merge(p, on=["symbol", "minute"], how="outer", suffixes=("_s", "_p"), indicator=True)
    m["volume_s"] = m["volume_s"].fillna(0.0)
    m["volume_p"] = m["volume_p"].fillna(0.0)
    both = m[m["_merge"] == "both"].copy()
    both["close_bp"] = (both["close_s"] - both["close_p"]).abs() / both["close_p"] * 1e4

    def corr(g: pd.DataFrame) -> float:
        if len(g) < 30 or g["volume_s"].std() == 0 or g["volume_p"].std() == 0:
            return np.nan
        return float(np.corrcoef(g["volume_s"], g["volume_p"])[0, 1])

    out = pd.DataFrame({
        "stream_bars": m[m["_merge"] != "right_only"].groupby("symbol").size(),
        "sip_bars": m[m["_merge"] != "left_only"].groupby("symbol").size(),
        "both_bars": both.groupby("symbol").size(),
        "stream_volume": m.groupby("symbol")["volume_s"].sum(),
        "sip_volume": m.groupby("symbol")["volume_p"].sum(),
        "minute_corr": m.groupby("symbol")[["volume_s", "volume_p"]].apply(corr),
        "close_bp_median": both.groupby("symbol")["close_bp"].median(),
        "close_bp_p95": both.groupby("symbol")["close_bp"].quantile(0.95),
        "incomplete_rows": s.assign(i=~s["complete"].astype(bool)).groupby("symbol")["i"].sum(),
    })
    for c in ("stream_bars", "sip_bars", "both_bars", "incomplete_rows"):
        out[c] = out[c].fillna(0).astype("int64")
    out["volume_ratio"] = out["stream_volume"] / out["sip_volume"].replace(0, np.nan)
    return out.reset_index().rename(columns={"index": "symbol"})


def summarize(per: pd.DataFrame, day: str, window: str, gaps: list, requests: int) -> dict:
    judged = per[per["sip_volume"] >= MIN_SIP_VOL]
    vol_ratio = float(per["stream_volume"].sum() / per["sip_volume"].sum()) if per["sip_volume"].sum() else None
    close_med = float(per["close_bp_median"].median()) if per["close_bp_median"].notna().any() else None
    missed = per[(per["stream_bars"] == 0) & (per["sip_volume"] >= BIG_MISS_SHARES)]
    problems = []
    if vol_ratio is None or not (OK_VOL[0] <= vol_ratio <= OK_VOL[1]):
        problems.append(f"volume ratio {vol_ratio} outside {OK_VOL}")
    if close_med is None or close_med > OK_CLOSE_BP:
        problems.append(f"median close difference {close_med} bp > {OK_CLOSE_BP}")
    if len(missed):
        problems.append(f"{len(missed)} names with >= {BIG_MISS_SHARES:,} SIP shares missing from the stream")
    off = judged[(judged["volume_ratio"] < 0.9) | (judged["volume_ratio"] > 1.1)]
    return {
        "version": VERSION, "day": day, "window": window, "verdict": "OK" if not problems else "CHECK",
        "problems": problems, "symbols": int(len(per)), "symbols_judged": int(len(judged)),
        "volume_ratio_all": vol_ratio,
        "volume_ratio_median_judged": float(judged["volume_ratio"].median()) if len(judged) else None,
        "share_judged_within_5pct": float(judged["volume_ratio"].between(0.95, 1.05).mean()) if len(judged) else None,
        "minute_corr_median": float(per["minute_corr"].median()) if per["minute_corr"].notna().any() else None,
        "close_bp_median": close_med,
        "close_bp_p95_median": float(per["close_bp_p95"].median()) if per["close_bp_p95"].notna().any() else None,
        "stream_rows": int(per["stream_bars"].sum()), "sip_rows": int(per["sip_bars"].sum()),
        "incomplete_rows": int(per["incomplete_rows"].sum()), "gaps_utc": gaps,
        "missed_names": missed.sort_values("sip_volume", ascending=False)["symbol"].head(20).tolist(),
        "off_by_10pct": (off.assign(d=(off["volume_ratio"] - 1).abs()).sort_values("d", ascending=False)
                         [["symbol", "volume_ratio", "sip_volume"]].head(20).to_dict("records")),
        "sip_requests": requests, "checked_utc": datetime.now(timezone.utc).isoformat(),
    }


def fill_minutes(stream: pd.DataFrame, gaps: list, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DatetimeIndex:
    """Minutes in [lo, hi) that the stream did not fully cover: inside a listed gap, on a row flagged incomplete, or
    with no stream row at all (with ~2,900 names some trade every minute from 04:00 to 20:00, so an empty minute is
    one the recorder was not running for: a crash, or before it started, which no run can list as a gap)."""
    grid = pd.date_range(lo.tz_convert("UTC"), hi.tz_convert("UTC"), freq="1min", inclusive="left")
    in_gap = np.zeros(len(grid), dtype=bool)
    for a, b in gaps:
        in_gap |= (grid >= pd.Timestamp(a)) & (grid < pd.Timestamp(b))
    minutes = pd.DatetimeIndex(pd.to_datetime(stream["minute"], utc=True))
    flagged = pd.DatetimeIndex(minutes[~stream["complete"].astype(bool).to_numpy()].unique())
    empty = grid.difference(minutes.unique())
    return grid[in_gap].union(flagged.intersection(grid)).union(empty)


def load_gaps(day_dir: Path) -> list:
    p = day_dir / GAPS_FILE
    return json.loads(p.read_text())["gaps_utc"] if p.exists() else []


def check_day(day: str, window: str, root: Path, session, headers: dict, universe: list[str]) -> dict:
    day_dir = root / day
    lo, hi = window_bounds(day, window)
    stream = read_bars(day_dir)
    stream = stream[(stream["minute"] >= lo) & (stream["minute"] < hi)]
    symbols = sorted(set(stream["symbol"]) | set(universe))
    sip, n = fetch_sip_1m(session, headers, symbols, lo, hi)
    per = compare(stream, sip)
    gaps = load_gaps(day_dir)
    summary = summarize(per, day, window, gaps, n)
    out = root / CHECKS
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / f".{day}.parquet.tmp", compression="zstd")
    (out / f".{day}.parquet.tmp").replace(out / f"{day}.parquet")
    need = fill_minutes(stream, gaps, lo, hi)
    fill = sip[sip["minute"].isin(need)]
    summary["uncovered_minutes"] = int(len(pd.date_range(lo, hi, freq="1min", inclusive="left")
                                           .tz_convert("UTC").difference(pd.DatetimeIndex(
                                               pd.to_datetime(stream["minute"], utc=True)).unique())))
    if len(fill):
        fill.to_parquet(day_dir / f".{SIP_FILL_FILE}.tmp", compression="zstd")
        (day_dir / f".{SIP_FILL_FILE}.tmp").replace(day_dir / SIP_FILL_FILE)
    summary["sip_fill_rows"] = int(len(fill))
    summary["sip_fill_minutes"] = int(len(need))
    (out / f".{day}.json.tmp").write_text(json.dumps(summary, indent=1, default=str))
    (out / f".{day}.json.tmp").replace(out / f"{day}.json")
    return summary


def due(root: Path, now: datetime, days: int) -> list[tuple[str, str]]:
    """(day, window) pairs to check: recorded days without a full check, newest `days` only."""
    now_et = pd.Timestamp(now).tz_convert(ET)
    todo = []
    for d in sorted(p.name for p in root.iterdir() if p.is_dir() and len(p.name) == 10 and p.name[4] == "-")[-days:]:
        if not ((root / d / BARS_FILE).exists() or any((root / d).glob(LIVE_GLOB))):
            continue
        done = root / CHECKS / f"{d}.json"
        prior = json.loads(done.read_text()).get("window") if done.exists() else None
        if prior == "full":
            continue
        for window in ("full", "rth"):
            if now_et >= window_bounds(d, window)[1] + SIP_DELAY:
                if window != prior:
                    todo.append((d, window))
                break
    return todo


def main(argv: list[str] | None = None) -> int:
    import requests

    from core.API.Alpaca_API.core.config import AlpacaConfig
    from scripts.stream_recorder.schwab_book_recorder import (DEFAULT_EQUITIES, DEFAULT_INDICES, MINUTE_UNIVERSE,
                                                              minute_symbols)

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--day", help="check this day only (YYYY-MM-DD)")
    ap.add_argument("--window", choices=sorted(WINDOWS), help="with --day; default: the widest one available")
    ap.add_argument("--days", type=int, default=10, help="look back over this many recorded days")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.root.exists():
        log.info("no minute-bar recordings under %s yet", args.root)
        return 0
    now = datetime.now(timezone.utc)
    if args.day:
        windows = [args.window] if args.window else [w for w in ("full", "rth")
                                                     if pd.Timestamp(now) >= window_bounds(args.day, w)[1] + SIP_DELAY][:1]
        todo = [(args.day, w) for w in windows]
    else:
        todo = due(args.root, now, args.days)
    if not todo:
        log.info("nothing to check")
        return 0
    # the recorder's default subscription: its own equities (also fed to the bars) + the universe names
    universe = minute_symbols(MINUTE_UNIVERSE, {*DEFAULT_EQUITIES, *DEFAULT_INDICES}) + list(DEFAULT_EQUITIES)
    cfg = AlpacaConfig.from_env()
    headers = {"APCA-API-KEY-ID": cfg.key_id, "APCA-API-SECRET-KEY": cfg.secret_key}
    worst = 0
    with requests.Session() as s:
        for day, window in todo:
            t0 = time.time()
            sm = check_day(day, window, args.root, s, headers, universe)
            log.info("%s %s: %s | volume %.4f of SIP over %d names, median close diff %.2f bp, minute corr %.3f, "
                     "%d incomplete rows, %d SIP fill rows, %d requests, %.0f s%s", day, window, sm["verdict"],
                     sm["volume_ratio_all"] or float("nan"), sm["symbols"], sm["close_bp_median"] or float("nan"),
                     sm["minute_corr_median"] or float("nan"), sm["incomplete_rows"], sm["sip_fill_rows"],
                     sm["sip_requests"], time.time() - t0, (" | " + "; ".join(sm["problems"])) if sm["problems"] else "")
            worst = max(worst, 0 if sm["verdict"] == "OK" else 1)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
