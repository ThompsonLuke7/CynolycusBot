"""Build the research extended-hours block and the 09:30-10:00 opening bars from the 1-minute store.

Reads   Data/research/bars_1m_ext_sip_adj/minute/YYYY/YYYY-MM-DD.parquet   (scripts.research_data.fetch_research_bars_1m_ext)
        Data/research/bars_1m_ext_sip_adj/daily/part-*.parquet             (same fetcher, --daily)
Writes  Data/research/extended_hours_block/
          pre.parquet, post.parquet     per (symbol, session_date) minute totals (stage 1)
          open30.parquet                the 09:30-10:00 bar per (symbol, session_date), for the session bars
          ext_block_v1.parquet          the feature block (stage 2), one row per (symbol, session_date)
          manifest.json                 sources, row counts, coverage by year, null rates

    PYTHONPATH=. .venv/bin/python -m signals.extended_hours.build            # both stages
    PYTHONPATH=. .venv/bin/python -m signals.extended_hours.build --features-only

Sessions whose minute file is missing are absent from pre/post/open30; their block rows would show
pm_has_data False exactly as a session without trades would. So stage 1 records the sessions it
aggregated (sessions_aggregated.json) and stage 2 keeps only rows whose session and prior session are
in that list.
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd

from core.session_bars import label_sessions, regular_session_bars
from signals.extended_hours.features import FEATURE_VERSION, aggregate_session_minutes, extended_hours_features

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "Data" / "research" / "bars_1m_ext_sip_adj"
OUT = REPO / "Data" / "research" / "extended_hours_block"
ET = "America/New_York"
OPEN30_COLS = ["symbol", "session_date", "timestamp", "bar_end", "open", "high", "low", "close", "volume",
               "n_sub", "trade_count", "vwap"]

logger = logging.getLogger("extended_hours.build")


def _one_day(path_s: str) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.read_parquet(path_s, columns=["symbol", "timestamp", "open", "high", "low", "close", "volume",
                                         "trade_count", "vwap"])
    if m.empty:
        e = pd.DataFrame()
        return path_s, e, e, e
    pre, post = aggregate_session_minutes(m)
    lab = label_sessions(m[m["volume"] > 0], bar_minutes=1, by="symbol")
    o30 = regular_session_bars(lab, (time(10),), by="symbol")
    o30 = o30[o30["timestamp"].dt.tz_convert(ET).dt.strftime("%H:%M").eq("09:30")
              & o30["bar_end"].dt.tz_convert(ET).dt.strftime("%H:%M").eq("10:00")]
    return path_s, pre, post, o30[OPEN30_COLS]


def aggregate(src: Path = SRC, out: Path = OUT, workers: int = 6) -> list[date]:
    files = sorted((src / "minute").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no minute files under {src / 'minute'}")
    pres, posts, o30s = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (_, pre, post, o30) in enumerate(ex.map(_one_day, [str(f) for f in files], chunksize=8), 1):
            pres.append(pre), posts.append(post), o30s.append(o30)
            if k % 250 == 0:
                logger.info("aggregated %d/%d sessions", k, len(files))
    out.mkdir(parents=True, exist_ok=True)
    for name, parts in (("pre", pres), ("post", posts), ("open30", o30s)):
        df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        df.to_parquet(out / f"{name}.parquet", index=False)
        logger.info("%s: %d rows", name, len(df))
    covered = [f.stem for f in files]
    # stage 2 reads THIS list, not the directory: the fetcher may add sessions in between, and a
    # session that was never aggregated would read as "no extended-hours trading"
    (out / "sessions_aggregated.json").write_text(json.dumps(covered))
    return [date.fromisoformat(d) for d in covered]


def load_daily(src: Path = SRC) -> pd.DataFrame:
    parts = sorted((src / "daily").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no daily bars under {src / 'daily'}; run the fetcher with --daily")
    d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    d["session_date"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(ET).dt.date
    return d[["symbol", "session_date", "open", "high", "low", "close", "volume"]]


def build_features(src: Path = SRC, out: Path = OUT) -> dict:
    listing = out / "sessions_aggregated.json"
    if not listing.exists():
        raise FileNotFoundError(f"{listing} missing; run stage 1 (aggregate) first")
    covered = sorted(date.fromisoformat(d) for d in json.loads(listing.read_text()))
    if not covered:
        raise FileNotFoundError("no aggregated sessions; nothing to build")
    pre = pd.read_parquet(out / "pre.parquet")
    post = pd.read_parquet(out / "post.parquet")
    daily = load_daily(src)
    feats = extended_hours_features(pre, post, daily)
    # keep only sessions whose minute file (and the previous one, for after-hours) exist; outside that
    # range a missing file would read as "no extended-hours trading"
    cov = set(covered)
    prev_ok = feats["prior_session_date"].map(lambda d: d in cov if isinstance(d, date) else False)
    keep = feats["session_date"].isin(cov) & prev_ok
    feats = feats[keep].reset_index(drop=True)
    feats.to_parquet(out / "ext_block_v1.parquet", index=False)

    feats["year"] = pd.to_datetime(feats["session_date"].astype(str)).dt.year
    by_year = feats.groupby("year").agg(rows=("symbol", "size"), symbols=("symbol", "nunique"),
                                        pm_has_data=("pm_has_data", "mean"), ah_has_data=("ah_has_data", "mean"),
                                        median_pm_bars=("pm_bars", "median"))
    daily_meta = json.loads((src / "daily" / "_manifest.json").read_text())
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_version": FEATURE_VERSION, "rows": int(len(feats)),
        "sessions_covered": [str(covered[0]), str(covered[-1]), len(covered)],
        "daily_source": daily_meta,
        "coverage_by_year": json.loads(by_year.round(4).to_json(orient="index")),
        "null_rate": {c: round(float(v), 4) for c, v in feats.drop(columns=["year"]).isna().mean().items()},
        "rows_dropped_outside_minute_coverage": int((~keep).sum()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-only", action="store_true", help="skip stage 1 (reuse pre/post/open30)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not args.features_only:
        aggregate(workers=args.workers)
    m = build_features()
    logger.info("block: %d rows, sessions %s", m["rows"], m["sessions_covered"])


if __name__ == "__main__":
    main()
