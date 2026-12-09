"""Yahoo bulk earnings calendar: every US report in a date range, one paged query per day.

Source: Yahoo Finance's calendar data service (behind finance.yahoo.com/calendar/earnings),
``POST https://query1.finance.yahoo.com/v1/finance/visualization`` with entityIdType
``sp_earnings``. Unofficial and undocumented; it needs the same cookie (fc.yahoo.com) + crumb
(/v1/test/getcrumb) session yfinance uses. Found in the open-source Wickline app
(github.com/keptaduona/wickline, server.mjs ``yahooCalendar``), reviewed 2026-12-02.

What it adds over ``signals/events/earnings_calendar.py`` (yfinance, one request per ticker):
  * one query per day for the whole US market (~60-300 reports a day) instead of ~2,800 requests;
  * the report TIME and Yahoo's timing code (BMO, AMC, TAS = time as stated, TNS = time not
    supplied), so ``available_date`` (the first session whose open already knows the result) can
    be computed;
  * history back to at least 2004 (yfinance: 40 quarters);
  * a daily snapshot archive (raw/) that is point-in-time from its first run: what Yahoo showed
    as the upcoming date and consensus on each observation day.

Limits (probed 2026-12-02):
  * survivor-shaped: delisted companies are gone (SIVB, FRC, TWTR, ATVI absent), as with yfinance;
  * a historical ``eps_estimate`` is Yahoo's stored final consensus, not an as-of value, and a past
    ``report_ts`` is when the report happened, not when the date became known. Only the raw
    snapshots are point-in-time;
  * a bare-date ``lte`` bound means midnight (it silently drops that day), so every query is a
    half-open UTC day ``[day, day + 1)``;
  * includes OTC ADRs / foreign lines (SWDBY, CAJPY); TNS rows carry a 10:00Z placeholder time.

Storage:
  raw (immutable, one file per completed window):
      signals/news/data/raw/yahoo_earnings/<observed>_<label>_<start>_<end>.parquet
      Yahoo's fields verbatim + query_day + observed_at. Written only when every day of the
      window succeeded, so each file covers exactly the days its name says.
  processed (derived): signals/news/data/processed/yahoo_earnings_events.parquet
      a re-fetched query day replaces that day's rows (a fetch returns the whole day, so a row
      that is no longer there moved or was withdrawn).

CLI:
    python -m signals.events.yahoo_earnings --snapshot          # nightly: today-7 .. today+60 (UTC days)
    python -m signals.events.yahoo_earnings --backfill --start 2004-01-01 [--end 2026-12-01] [--skip-existing]
    python -m signals.events.yahoo_earnings                     # summary of the processed table

Research use. This does NOT touch the shared ``ticker_earnings_calendar.parquet`` or any live feature:
    from signals.events.earnings_calendar import add_earnings_features
    from signals.events.yahoo_earnings import load_yahoo_earnings, to_calendar
    df = add_earnings_features(df, calendar=to_calendar(load_yahoo_earnings()))
"""
from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import is_trading_day, next_trading_day, session_close_time

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
RAW_DIR = REPO / "signals" / "news" / "data" / "raw" / "yahoo_earnings"
EVENTS_PATH = REPO / "signals" / "news" / "data" / "processed" / "yahoo_earnings_events.parquet"

SOURCE = "yahoo_visualization_sp_earnings"
URL = "https://query1.finance.yahoo.com/v1/finance/visualization"
FIELDS = ["ticker", "companyshortname", "startdatetime", "startdatetimetype",
          "epsestimate", "epsactual", "epssurprisepct"]
RAW_COLUMNS = [*FIELDS, "query_day", "observed_at"]
EVENT_COLUMNS = ["ticker", "company", "report_ts", "report_date", "timing", "timing_code",
                 "available_date", "eps_estimate", "reported_eps", "surprise_pct",
                 "query_day", "observed_at", "source"]
PAGE = 250
MAX_ROWS_PER_DAY = 20_000  # a peak day is ~300; far above that means the query is wrong
NY = ZoneInfo("America/New_York")
RTH_OPEN_MIN = 9 * 60 + 30
SNAPSHOT_BACK_DAYS = 7
SNAPSHOT_FWD_DAYS = 60


# ── network ───────────────────────────────────────────────────────────────────

class CalendarClient(Protocol):
    def post(self, body: dict) -> dict: ...


class YahooCalendarClient:
    """Cookie + crumb session for Yahoo's calendar service. ``post`` is the only call that matters."""

    def __init__(self, session=None, *, user_agent: str = "Mozilla/5.0", timeout: float = 20.0,
                 max_retries: int = 4) -> None:
        import requests

        self.http = session or requests.Session()
        self.http.headers["User-Agent"] = user_agent
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.crumb: str | None = None

    def _open_session(self) -> None:
        # fc.yahoo.com answers 404 but sets the session cookie.
        self.http.get("https://fc.yahoo.com", timeout=self.timeout, allow_redirects=False)
        r = self.http.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=self.timeout)
        crumb = r.text.strip()
        if r.status_code != 200 or not crumb or len(crumb) > 40 or any(c in crumb for c in "<{ \n"):
            raise RuntimeError(f"Yahoo crumb unavailable (HTTP {r.status_code})")
        self.crumb = crumb

    def post(self, body: dict) -> dict:
        status = None
        for attempt in range(self.max_retries):
            if self.crumb is None:
                self._open_session()
            r = self.http.post(URL, params={"lang": "en-US", "region": "US", "crumb": self.crumb},
                               json=body, timeout=self.timeout)
            status = r.status_code
            if status in (401, 403):  # stale crumb: open a new session
                self.crumb = None
                continue
            if status == 429 or status >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Yahoo calendar refused {self.max_retries} attempts (last HTTP {status})")


def _day_body(day: date, offset: int) -> dict:
    return {
        "entityIdType": "sp_earnings", "includeFields": FIELDS,
        "sortField": "startdatetime", "sortType": "ASC", "offset": offset, "size": PAGE,
        "query": {"operator": "and", "operands": [
            {"operator": "gte", "operands": ["startdatetime", day.isoformat()]},
            {"operator": "lt", "operands": ["startdatetime", (day + timedelta(days=1)).isoformat()]},
            {"operator": "eq", "operands": ["region", "us"]},
        ]},
    }


def fetch_day(client: CalendarClient, day: date) -> list[dict]:
    """Every US report Yahoo lists for one UTC day. Raises unless the pages add up to its total."""
    rows: list[dict] = []
    total = None
    for offset in range(0, MAX_ROWS_PER_DAY, PAGE):
        finance = client.post(_day_body(day, offset)).get("finance") or {}
        if finance.get("error"):
            raise RuntimeError(f"{day}: Yahoo error {finance['error']}")
        result = (finance.get("result") or [None])[0]
        if result is None:
            raise RuntimeError(f"{day}: Yahoo answered without a result")
        docs = result.get("documents") or []
        if not docs:
            break
        cols = [c["id"] for c in docs[0].get("columns", [])]
        page = [dict(zip(cols, r)) for r in docs[0].get("rows", [])]
        rows.extend(page)
        total = result.get("total", total)
        if len(page) < PAGE:
            break
    else:
        raise RuntimeError(f"{day}: more than {MAX_ROWS_PER_DAY} rows; query is not bounded to one day")
    if total is not None and len(rows) != int(total):
        raise RuntimeError(f"{day}: got {len(rows)} rows, Yahoo reports {total}")
    if rows and (missing := set(FIELDS) - set(rows[0])):
        raise RuntimeError(f"{day}: Yahoo dropped fields {sorted(missing)}")
    return rows


# ── normalize ─────────────────────────────────────────────────────────────────

def _timing(code: str | None, ts_et: pd.Timestamp) -> str:
    """bmo / amc / intraday / unknown. TAS rows are classified from their stated ET time."""
    if code == "BMO":
        return "bmo"
    if code == "AMC":
        return "amc"
    if code == "TAS" and pd.notna(ts_et):
        minutes = ts_et.hour * 60 + ts_et.minute
        close = session_close_time(ts_et.date())
        if minutes < RTH_OPEN_MIN:
            return "bmo"
        if minutes >= close.hour * 60 + close.minute:
            return "amc"
        return "intraday"
    return "unknown"  # TNS (placeholder time) or a code Yahoo adds later


def _available_date(report_day: date, timing: str) -> date:
    """First trading session whose OPEN comes after the report.

    Only a before-the-open report on a trading day is known at that day's open. After-close,
    intraday and unknown-time reports are treated as known from the next session's open.
    """
    if timing == "bmo" and is_trading_day(report_day):
        return report_day
    return next_trading_day(report_day)


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Yahoo rows -> one event per (ticker, report_ts) with ET date, timing and availability."""
    if raw.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    ts = pd.to_datetime(raw["startdatetime"], utc=True, errors="coerce")
    ticker = raw["ticker"].astype("string").str.upper().str.strip()
    bad = ts.isna() | ticker.isna() | (ticker == "")
    if bad.any():
        logger.warning("yahoo earnings: dropping %d of %d rows without a ticker or time", int(bad.sum()), len(raw))
    raw, ts, ticker = raw[~bad], ts[~bad], ticker[~bad]
    et = ts.dt.tz_convert(NY)
    timing = [_timing(c, t) for c, t in zip(raw["startdatetimetype"], et)]
    report_day = et.dt.date
    out = pd.DataFrame({
        "ticker": ticker.astype(str),
        "company": raw["companyshortname"],
        "report_ts": ts,
        "report_date": pd.to_datetime(report_day),
        "timing": timing,
        "timing_code": raw["startdatetimetype"],
        "available_date": pd.to_datetime([_available_date(d, t) for d, t in zip(report_day, timing)]),
        "eps_estimate": pd.to_numeric(raw["epsestimate"], errors="coerce"),
        "reported_eps": pd.to_numeric(raw["epsactual"], errors="coerce"),
        "surprise_pct": pd.to_numeric(raw["epssurprisepct"], errors="coerce"),
        "query_day": pd.to_datetime(raw["query_day"]),
        "observed_at": pd.to_datetime(raw["observed_at"], utc=True),
        "source": SOURCE,
    }, index=raw.index)
    dup = out.duplicated(["ticker", "report_ts"], keep="last")
    if dup.any():
        logger.warning("yahoo earnings: %d duplicate (ticker, report_ts) rows; keeping the last", int(dup.sum()))
    return out[~dup].reset_index(drop=True)[EVENT_COLUMNS]


def merge_events(prior: pd.DataFrame | None, new: pd.DataFrame, fetched_days: Iterable[date]) -> pd.DataFrame:
    """Replace every fetched query day's rows with the new fetch; other days pass through."""
    days = pd.to_datetime(sorted(set(fetched_days)))
    parts = [new]
    if prior is not None and not prior.empty:
        parts.insert(0, prior[~pd.to_datetime(prior["query_day"]).isin(days)])
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    merged = pd.concat(parts, ignore_index=True)
    return merged.sort_values(["report_ts", "ticker"]).reset_index(drop=True)[EVENT_COLUMNS]


def to_calendar(events: pd.DataFrame) -> pd.DataFrame:
    """Events in the shared calendar's history schema, for ``add_earnings_features(calendar=...)``.

    ``date`` is the ET report date, as in the yfinance rows (``add_earnings_features`` counts days
    from it, so an after-close report reads days_since_earnings=0 on its own date).
    ``available_date`` / ``timing`` / ``report_ts`` ride along for leak-free use.
    """
    cols = ["ticker", "date", "eps_estimate", "reported_eps", "surprise_pct", "timing", "available_date", "report_ts"]
    if events.empty:
        return pd.DataFrame(columns=cols)
    cal = events.rename(columns={"report_date": "date"})[cols]
    return (cal.sort_values("report_ts").drop_duplicates(["ticker", "date"], keep="last")
            .sort_values(["ticker", "date"]).reset_index(drop=True))


ASOF_FEATURES = ["days_to_earnings", "days_since_earnings", "is_earnings_today",
                 "is_pre_earnings_3d", "is_post_earnings_3d"]


def known_at(events: pd.DataFrame) -> pd.Series:
    """When each report became public (UTC): its stated time, or the next session's open if unknown."""
    ts = pd.to_datetime(events["report_ts"], utc=True)
    open_next = (pd.to_datetime(events["available_date"]) + pd.Timedelta(hours=9, minutes=30)) \
        .dt.tz_localize(NY).dt.tz_convert("UTC")
    return ts.where(events["timing"].ne("unknown"), open_next)


def supplement_events(events: pd.DataFrame, extra: pd.DataFrame, *, tolerance_days: int = 3,
                      source: str = "supplement") -> pd.DataFrame:
    """Add (ticker, event_date) rows from another calendar where ``events`` has no report within
    ``tolerance_days``. Yahoo's bulk table keeps only the latest report for a few tickers (DDS, ET,
    QRVO on 2026-12-02); the yfinance history fills those. Added rows have no time, so they get
    timing "unknown" (public from the next session's open), which can be late but never early.
    """
    if extra is None or extra.empty:
        return events
    add = pd.DataFrame({"ticker": extra["ticker"].astype(str).str.upper(),
                        "report_date": pd.to_datetime(extra["event_date"]).dt.normalize()}).dropna()
    add = add.drop_duplicates().sort_values("report_date")
    have = events[["ticker", "report_date"]].assign(report_date=lambda d: pd.to_datetime(d["report_date"]))
    near = pd.merge_asof(add, have.rename(columns={"report_date": "have_date"}).sort_values("have_date"),
                         left_on="report_date", right_on="have_date", by="ticker", direction="nearest",
                         tolerance=pd.Timedelta(days=tolerance_days))
    add = near[near["have_date"].isna()].drop(columns="have_date")
    if add.empty:
        return events
    add = add.assign(timing="unknown", timing_code=None, source=source,
                     report_ts=add["report_date"].dt.tz_localize(NY).dt.tz_convert("UTC"),
                     available_date=pd.to_datetime([next_trading_day(d.date()) for d in add["report_date"]]))
    add = add.reindex(columns=events.columns)
    for col in events.columns:           # all-empty columns keep the table's dtype (eps stays float)
        if add[col].isna().all():
            add[col] = add[col].astype(events[col].dtype)
    return pd.concat([events, add], ignore_index=True)


def earnings_features_asof(spine: pd.DataFrame, events: pd.DataFrame, *, ts_col: str = "timestamp",
                           ticker_col: str = "ticker", max_days: int = 90) -> pd.DataFrame:
    """Earnings proximity as of each row's DECISION TIMESTAMP, from report times.

    The previous report is the latest one public strictly before the decision, and the next report
    is the earliest not yet public. So at a 16:00 decision an after-close report that day is still
    pending (days_to 0, days_since = the previous quarter), while a before-open report has happened
    (days_since 0). The date-only definition gave both days_to = days_since = 0, which the model
    could not tell apart. Day counts are New York calendar days, capped at ``max_days`` (NaN
    beyond). ``is_earnings_today`` marks a report dated on the decision's New York date, pending or
    done. Caveat kept from the date-only definition: a far-off ``days_to_earnings`` uses the actual
    report date, which may not have been announced yet at the decision.
    """
    out = pd.DataFrame(index=spine.index)
    for c in ("days_to_earnings", "days_since_earnings"):
        out[c] = np.nan
    for c in ("is_earnings_today", "is_pre_earnings_3d", "is_post_earnings_3d"):
        out[c] = 0.0
    if spine.empty or events.empty:
        return out[ASOF_FEATURES]
    ts = pd.to_datetime(spine[ts_col], utc=True)
    if ts.isna().any():
        raise ValueError(f"{int(ts.isna().sum())} rows have no decision timestamp")
    day = ts.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    ev = pd.DataFrame({"ticker": events["ticker"].astype(str).str.upper().to_numpy(),
                       "known": known_at(events).to_numpy(),
                       "rdate": pd.to_datetime(events["report_date"]).dt.normalize().to_numpy()}).dropna()
    ev = ev.sort_values("known")
    left = pd.DataFrame({"ticker": spine[ticker_col].astype(str).str.upper().to_numpy(),
                         "ts": ts.to_numpy(), "pos": np.arange(len(spine))}).sort_values("ts")
    prev = pd.merge_asof(left, ev.rename(columns={"known": "known_prev", "rdate": "prev_date"}),
                         left_on="ts", right_on="known_prev", by="ticker", direction="backward",
                         allow_exact_matches=False).sort_values("pos")
    nxt = pd.merge_asof(left, ev.rename(columns={"known": "known_next", "rdate": "next_date"}),
                        left_on="ts", right_on="known_next", by="ticker", direction="forward",
                        allow_exact_matches=True).sort_values("pos")
    d = day.to_numpy()
    since = pd.Series((d - prev["prev_date"].to_numpy()) / np.timedelta64(1, "D"), index=spine.index)
    # A pending report dated before the decision day (unknown time, weekend date) reads as due now.
    to = pd.Series((nxt["next_date"].to_numpy() - d) / np.timedelta64(1, "D"), index=spine.index).clip(lower=0)
    today = (nxt["next_date"].to_numpy() == d) | (prev["prev_date"].to_numpy() == d)
    since, to = since.where(since <= max_days), to.where(to <= max_days)
    out["days_to_earnings"], out["days_since_earnings"] = to.astype(float), since.astype(float)
    out["is_earnings_today"] = today.astype(float)
    out["is_pre_earnings_3d"] = ((to >= 0) & (to <= 3)).astype(float)
    out["is_post_earnings_3d"] = ((since >= 0) & (since <= 3)).astype(float)
    return out[ASOF_FEATURES]


def load_yahoo_earnings(path: Path = EVENTS_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.read_parquet(path)


# ── fetch windows ─────────────────────────────────────────────────────────────

def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def run_window(
    client: CalendarClient,
    start: date,
    end: date,
    *,
    label: str,
    raw_dir: Path = RAW_DIR,
    events_path: Path = EVENTS_PATH,
    throttle: float = 0.25,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Fetch every UTC day in [start, end], archive the raw rows, merge them into the event table.

    Nothing is written unless every day succeeded, so a raw file always covers its whole window.
    """
    if end < start:
        raise ValueError(f"window ends before it starts: {start} .. {end}")
    observed = pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert("UTC")
    days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
    frames = []
    for i, day in enumerate(days):
        rows = fetch_day(client, day)
        if rows:
            frame = pd.DataFrame(rows).reindex(columns=FIELDS)
            # Float even when a whole day has no actuals yet, so every raw file has one schema.
            for col in ("epsestimate", "epsactual", "epssurprisepct"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
            frame["query_day"] = pd.Timestamp(day)
            frames.append(frame)
        if throttle and i < len(days) - 1:
            time.sleep(throttle)
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FIELDS + ["query_day"])
    raw["observed_at"] = observed

    raw_path = raw_dir / f"{observed:%Y%m%dT%H%M%SZ}_{label}_{start}_{end}.parquet"
    if raw_path.exists():
        raise FileExistsError(f"raw snapshot already exists (raw files are immutable): {raw_path}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(raw_path, index=False)

    events = normalize(raw)
    merged = merge_events(load_yahoo_earnings(events_path), events, days)
    _write_atomic(merged, events_path)
    logger.info("yahoo earnings %s %s..%s: %d reports (%d with actual) -> %s", label, start, end,
                len(events), int(events["reported_eps"].notna().sum()), raw_path.name)
    return events


def _month_windows(start: date, end: date) -> list[tuple[date, date]]:
    out = []
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        out.append((cur, min(end, nxt - timedelta(days=1))))
        cur = nxt
    return out


def backfill(client: CalendarClient, start: date, end: date, *, skip_existing: bool = False,
             raw_dir: Path = RAW_DIR, events_path: Path = EVENTS_PATH, throttle: float = 0.25) -> int:
    """Month-by-month history fetch. Each month is its own checkpoint (raw file + event merge)."""
    done = 0
    for m_start, m_end in _month_windows(start, end):
        if skip_existing and any(raw_dir.glob(f"*_backfill_{m_start}_{m_end}.parquet")):
            continue
        run_window(client, m_start, m_end, label="backfill", raw_dir=raw_dir, events_path=events_path,
                   throttle=throttle)
        done += 1
    return done


def snapshot(client: CalendarClient, *, today: date | None = None, raw_dir: Path = RAW_DIR,
             events_path: Path = EVENTS_PATH, throttle: float = 0.25) -> pd.DataFrame:
    """Nightly point-in-time capture: the last week (late actuals) and the next 60 days (schedule)."""
    today = today or datetime.now(timezone.utc).date()
    return run_window(client, today - timedelta(days=SNAPSHOT_BACK_DAYS), today + timedelta(days=SNAPSHOT_FWD_DAYS),
                      label="snapshot", raw_dir=raw_dir, events_path=events_path, throttle=throttle)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Yahoo bulk earnings calendar (whole US market, by day)")
    ap.add_argument("--snapshot", action="store_true", help=f"fetch today-{SNAPSHOT_BACK_DAYS}..today+{SNAPSHOT_FWD_DAYS}")
    ap.add_argument("--backfill", action="store_true", help="fetch history month by month")
    ap.add_argument("--start", type=date.fromisoformat, default=date(2004, 1, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=None, help="default: yesterday (UTC)")
    ap.add_argument("--skip-existing", action="store_true", help="backfill: skip months that already have a raw file")
    ap.add_argument("--throttle", type=float, default=0.25, help="seconds between day queries")
    args = ap.parse_args()

    if not (args.snapshot or args.backfill):
        ev = load_yahoo_earnings()
        if ev.empty:
            print(f"yahoo earnings: no table at {EVENTS_PATH}")
            return
        print(f"yahoo earnings: {len(ev)} reports, {ev['ticker'].nunique()} tickers, "
              f"{ev['report_date'].min().date()} .. {ev['report_date'].max().date()}, "
              f"last observed {pd.to_datetime(ev['observed_at']).max()}")
        print(ev["timing"].value_counts().to_string())
        return

    client = YahooCalendarClient()
    if args.backfill:
        end = args.end or (datetime.now(timezone.utc).date() - timedelta(days=1))
        n = backfill(client, args.start, end, skip_existing=args.skip_existing, throttle=args.throttle)
        logger.info("backfill done: %d month windows fetched", n)
    if args.snapshot:
        snapshot(client, throttle=args.throttle)


if __name__ == "__main__":
    main()
