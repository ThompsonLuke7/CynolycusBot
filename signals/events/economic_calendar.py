"""Deterministic high-impact US economic calendar — no API key required.

Generates the dates of the macro events that actually move the broad market, from
their published public schedules, both historically and forward:

  FOMC  — rate decisions (hard-coded published meeting dates, 2015→2027)
  NFP   — monthly jobs report (hard-coded BLS release dates, 2015→2027)
  CPI   — monthly inflation print (hard-coded BLS release dates, 2015→2027)

These are market-wide events (not per-ticker), used by the Meta Ranker for
days_to/since_macro_event features. Re-run weekly to roll the forward window:

    python -m signals.events.economic_calendar --build

The lists end where the published schedules end (Fed: 2027 meetings; BLS: releases through
2027-12). Extend them each year when the Fed and BLS post the next year's schedule; the build
warns, and scripts/alignment_audit.py's econ_calendar check fails, once a list stops covering
the next MAX_GAP_DAYS[event] days.

Output: signals/news/data/processed/economic_calendar.parquet
        schema: date | event | impact | country
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "signals" / "news" / "data" / "processed" / "economic_calendar.parquet"

# Training history starts here (user 2026-12-14: 2015 is far enough back for modern-ish training).
HISTORY_START = "2015-01-01"

# Scheduled FOMC rate-decision dates (second day of meeting, 14:00 ET statement), as published by
# the Federal Reserve. 2015-2021 from the Fed's historical pages (fomchistorical{YEAR}.htm and
# fomccalendars.htm; checked against the statements scraped to Data/research/fomc/events.parquet);
# 2022-2026 final; 2027 is the Fed's announced tentative schedule. Unscheduled actions are left out:
# they were not known in advance, so listing them would let days_to_macro_event see them coming.
# March 2020 has no entry: the scheduled 03-17/18 meeting was replaced by the unscheduled Sunday
# 03-15 action (and 03-03 was unscheduled too).
_FOMC_DATES = [
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16", "2027-07-28", "2027-09-22", "2027-11-03", "2027-12-15",
]


# BLS release dates (08:30 ET), one per reference month. Until 2026-12-14 these were rules (NFP "first
# Friday", CPI "weekday nearest the 12th"), wrong in 27 and 114 of the 144 months of 2015-2026: the jobs
# report moves to the second Friday when the first is too early in the month, to Thursday before a July 4
# holiday, never lands on New Year's Day, and CPI runs from the 10th to the 24th. Released dates: the BLS news-release
# archives (bls.gov/bls/news-release/empsit.htm, cpi.htm), checked one by one against FRED's release
# dates (releases 50 and 10) in research/econ_calendar_fix_2026-12-14. 2027: the BLS release schedules
# (bls.gov/schedule/news_release/empsit.htm, cpi.htm, fetched 2026-12-14). These are the dates the
# reports came out. October 2025 has no report of either kind (BLS: "Not published because of 2025 lapse
# in federal government appropriations"); the September/November 2025 reports of both kinds and the
# January 2026 jobs report came out late, on the dates listed. A date moved by a shutdown was announced only days to weeks ahead, so
# rows between a shutdown's start and the announcement can see the new date early (see the README).
_NFP_DATES = [
    "2015-01-09", "2015-02-06", "2015-03-06", "2015-04-03", "2015-05-08", "2015-06-05",
    "2015-07-02", "2015-08-07", "2015-09-04", "2015-10-02", "2015-11-06", "2015-12-04",
    "2016-01-08", "2016-02-05", "2016-03-04", "2016-04-01", "2016-05-06", "2016-06-03",
    "2016-07-08", "2016-08-05", "2016-09-02", "2016-10-07", "2016-11-04", "2016-12-02",
    "2017-01-06", "2017-02-03", "2017-03-10", "2017-04-07", "2017-05-05", "2017-06-02",
    "2017-07-07", "2017-08-04", "2017-09-01", "2017-10-06", "2017-11-03", "2017-12-08",
    "2018-01-05", "2018-02-02", "2018-03-09", "2018-04-06", "2018-05-04", "2018-06-01",
    "2018-07-06", "2018-08-03", "2018-09-07", "2018-10-05", "2018-11-02", "2018-12-07",
    "2019-01-04", "2019-02-01", "2019-03-08", "2019-04-05", "2019-05-03", "2019-06-07",
    "2019-07-05", "2019-08-02", "2019-09-06", "2019-10-04", "2019-11-01", "2019-12-06",
    "2020-01-10", "2020-02-07", "2020-03-06", "2020-04-03", "2020-05-08", "2020-06-05",
    "2020-07-02", "2020-08-07", "2020-09-04", "2020-10-02", "2020-11-06", "2020-12-04",
    "2021-01-08", "2021-02-05", "2021-03-05", "2021-04-02", "2021-05-07", "2021-06-04",
    "2021-07-02", "2021-08-06", "2021-09-03", "2021-10-08", "2021-11-05", "2021-12-03",
    "2022-01-07", "2022-02-04", "2022-03-04", "2022-04-01", "2022-05-06", "2022-06-03",
    "2022-07-08", "2022-08-05", "2022-09-02", "2022-10-07", "2022-11-04", "2022-12-02",
    "2023-01-06", "2023-02-03", "2023-03-10", "2023-04-07", "2023-05-05", "2023-06-02",
    "2023-07-07", "2023-08-04", "2023-09-01", "2023-10-06", "2023-11-03", "2023-12-08",
    "2024-01-05", "2024-02-02", "2024-03-08", "2024-04-05", "2024-05-03", "2024-06-07",
    "2024-07-05", "2024-08-02", "2024-09-06", "2024-10-04", "2024-11-01", "2024-12-06",
    "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04", "2025-05-02", "2025-06-06",
    "2025-07-03", "2025-08-01", "2025-09-05", "2025-11-20", "2025-12-16",
    "2026-01-09", "2026-02-11", "2026-03-06", "2026-04-03", "2026-05-08", "2026-06-05",
    "2026-07-02", "2026-08-07", "2026-09-04", "2026-10-02", "2026-11-06", "2026-12-04",
    "2027-01-08", "2027-02-05", "2027-03-05", "2027-04-02", "2027-05-07", "2027-06-04",
    "2027-07-02", "2027-08-06", "2027-09-03", "2027-10-08", "2027-11-05", "2027-12-03",
]

_CPI_DATES = [
    "2015-01-16", "2015-02-26", "2015-03-24", "2015-04-17", "2015-05-22", "2015-06-18",
    "2015-07-17", "2015-08-19", "2015-09-16", "2015-10-15", "2015-11-17", "2015-12-15",
    "2016-01-20", "2016-02-19", "2016-03-16", "2016-04-14", "2016-05-17", "2016-06-16",
    "2016-07-15", "2016-08-16", "2016-09-16", "2016-10-18", "2016-11-17", "2016-12-15",
    "2017-01-18", "2017-02-15", "2017-03-15", "2017-04-14", "2017-05-12", "2017-06-14",
    "2017-07-14", "2017-08-11", "2017-09-14", "2017-10-13", "2017-11-15", "2017-12-13",
    "2018-01-12", "2018-02-14", "2018-03-13", "2018-04-11", "2018-05-10", "2018-06-12",
    "2018-07-12", "2018-08-10", "2018-09-13", "2018-10-11", "2018-11-14", "2018-12-12",
    "2019-01-11", "2019-02-13", "2019-03-12", "2019-04-10", "2019-05-10", "2019-06-12",
    "2019-07-11", "2019-08-13", "2019-09-12", "2019-10-10", "2019-11-13", "2019-12-11",
    "2020-01-14", "2020-02-13", "2020-03-11", "2020-04-10", "2020-05-12", "2020-06-10",
    "2020-07-14", "2020-08-12", "2020-09-11", "2020-10-13", "2020-11-12", "2020-12-10",
    "2021-01-13", "2021-02-10", "2021-03-10", "2021-04-13", "2021-05-12", "2021-06-10",
    "2021-07-13", "2021-08-11", "2021-09-14", "2021-10-13", "2021-11-10", "2021-12-10",
    "2022-01-12", "2022-02-10", "2022-03-10", "2022-04-12", "2022-05-11", "2022-06-10",
    "2022-07-13", "2022-08-10", "2022-09-13", "2022-10-13", "2022-11-10", "2022-12-13",
    "2023-01-12", "2023-02-14", "2023-03-14", "2023-04-12", "2023-05-10", "2023-06-13",
    "2023-07-12", "2023-08-10", "2023-09-13", "2023-10-12", "2023-11-14", "2023-12-12",
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10", "2024-05-15", "2024-06-12",
    "2024-07-11", "2024-08-14", "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13", "2025-06-11",
    "2025-07-15", "2025-08-12", "2025-09-11", "2025-10-24", "2025-12-18",
    "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10",
    "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10",
    "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13", "2027-05-12", "2027-06-10",
    "2027-07-14", "2027-08-11", "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10",
]

FOMC_EVENT = "FOMC rate decision"
NFP_EVENT = "Nonfarm payrolls (NFP)"
CPI_EVENT = "CPI inflation"
EVENT_SCHEDULES = {FOMC_EVENT: _FOMC_DATES, NFP_EVENT: _NFP_DATES, CPI_EVENT: _CPI_DATES}

# Longest normal gap between two events of a kind (scheduled FOMC meetings sit up to ~8 weeks apart;
# the monthly reports up to ~6). A schedule that does not reach this far past today has run out.
MAX_GAP_DAYS = {FOMC_EVENT: 60, NFP_EVENT: 45, CPI_EVENT: 45}


def build_economic_calendar(start: str = HISTORY_START, forward_months: int = 12,
                            today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Assemble the deterministic high-impact macro calendar from the published schedules."""
    start_ts = pd.Timestamp(start)
    today = (pd.Timestamp.now() if today is None else pd.Timestamp(today)).normalize()
    end_ts = today + pd.DateOffset(months=forward_months)

    rows: list[dict] = []
    for event, dates in EVENT_SCHEDULES.items():
        last = pd.Timestamp(dates[-1])
        if last < today + pd.Timedelta(days=MAX_GAP_DAYS[event]):
            logger.warning("%s schedule ends %s: add the next published dates to %s", event, last.date(), __file__)
        rows.extend({"date": pd.Timestamp(d), "event": event, "impact": "high"} for d in dates)

    cal = pd.DataFrame(rows)
    cal["country"] = "US"
    cal = cal[(cal["date"] >= start_ts) & (cal["date"] <= end_ts)]
    cal = cal.sort_values(["date", "event"]).reset_index(drop=True)
    return cal[["date", "event", "impact", "country"]]


def load_economic_calendar(path: Path = OUT_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "event", "impact", "country"])
    return pd.read_parquet(path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Build deterministic high-impact US economic calendar")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--forward-months", type=int, default=12)
    args = ap.parse_args()

    if not args.build:
        cal = load_economic_calendar()
        print(f"economic calendar: {len(cal)} events"
              + (f", {cal['date'].min().date()} → {cal['date'].max().date()}" if len(cal) else ""))
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cal = build_economic_calendar(forward_months=args.forward_months)
    cal.to_parquet(OUT_PATH, index=False)
    logger.info("Wrote %s  events=%d  range %s → %s  (FOMC %d, NFP+CPI monthly)",
                OUT_PATH, len(cal), cal["date"].min().date(), cal["date"].max().date(),
                (cal["event"] == "FOMC rate decision").sum())


if __name__ == "__main__":
    main()
