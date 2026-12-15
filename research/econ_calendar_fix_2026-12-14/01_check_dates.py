"""Check the hard-coded NFP/CPI release dates against FRED and against the old rules.

FRED's release dates (release 50 "Employment Situation", release 10 "Consumer Price Index") are an
independent record of when BLS published. FRED also lists data updates that are not the monthly
report (benchmark/seasonal revisions); every FRED date missing from our list is printed so each one
can be named. Every listed date up to FRED's last date must appear in FRED.

    PYTHONPATH=. .venv/bin/python research/econ_calendar_fix_2026-12-14/01_check_dates.py [--fetch]

--fetch re-downloads raw/fred_release_dates_<today>.parquet (needs FRED_API_KEY in .env).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from signals.events.economic_calendar import _CPI_DATES, _NFP_DATES

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "out"
RELEASES = {"NFP": 50, "CPI": 10}


def fetch() -> Path:
    import requests
    from dotenv import dotenv_values

    key = dotenv_values(".env").get("FRED_API_KEY") or os.environ.get("FRED_API_KEY")
    if not key:
        raise SystemExit("FRED_API_KEY missing")
    frames = []
    for name, rid in RELEASES.items():
        r = requests.get("https://api.stlouisfed.org/fred/release/dates", timeout=60, params=dict(
            release_id=rid, api_key=key, file_type="json", realtime_start="2014-01-01",
            realtime_end="9999-12-31", include_release_dates_with_no_data="true", sort_order="asc", limit=10000))
        r.raise_for_status()
        frames.append(pd.DataFrame(r.json()["release_dates"]).assign(event=name))
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"fred_release_dates_{date.today():%Y%m%d}.parquet"
    out.to_parquet(path, index=False)
    return path


def old_rule(event: str, y: int, m: int) -> pd.Timestamp:
    """The rules the calendar used until 2026-12-14."""
    if event == "NFP":
        d = pd.Timestamp(year=y, month=m, day=1)
        return d + pd.Timedelta(days=(4 - d.weekday()) % 7)
    d = pd.Timestamp(year=y, month=m, day=12)
    return d - pd.Timedelta(days=1) if d.weekday() == 5 else d + pd.Timedelta(days=1) if d.weekday() == 6 else d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    path = fetch() if args.fetch else sorted(RAW.glob("fred_release_dates_*.parquet"))[-1]
    fred = pd.read_parquet(path)
    fred["date"] = pd.to_datetime(fred["date"])

    report: dict = {"fred_file": path.name}
    holidays = USFederalHolidayCalendar().holidays("2015-01-01", "2027-12-31")
    for event, listed in (("NFP", _NFP_DATES), ("CPI", _CPI_DATES)):
        ours = pd.to_datetime(pd.Series(listed))
        f = fred[(fred["event"] == event) & (fred["date"] >= "2015-01-01")]["date"]
        fred_end = f.max()
        missing_in_fred = sorted(d.date().isoformat() for d in ours[ours <= fred_end] if d not in set(f))
        fred_extra = sorted(d.date().isoformat() for d in f if d not in set(ours))
        rule_months = [(y, m) for y in range(2015, 2027) for m in range(1, 13)]
        by_month = ours.groupby(ours.dt.to_period("M")).apply(list)
        wrong = sum(1 for y, m in rule_months
                    if by_month.get(pd.Period(f"{y}-{m:02d}"), []) != [old_rule(event, y, m)])
        report[event] = {
            "listed": len(ours), "range": [str(ours.min().date()), str(ours.max().date())],
            "fred_last": str(fred_end.date()),
            "listed_not_in_fred": missing_in_fred,
            "fred_not_listed": fred_extra,
            "weekend_dates": [str(d.date()) for d in ours if d.weekday() >= 5],
            "federal_holiday_dates": [str(d.date()) for d in ours if d in holidays],
            "duplicates": int(ours.duplicated().sum()),
            "old_rule_wrong_months_2015_2026": wrong,
        }
    OUT.mkdir(exist_ok=True)
    (OUT / "check_dates.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    bad = [e for e in RELEASES if report[e]["listed_not_in_fred"] or report[e]["weekend_dates"]
           or report[e]["federal_holiday_dates"] or report[e]["duplicates"]]
    if bad:
        raise SystemExit(f"FAIL: {bad}")
    print("PASS: every listed date up to FRED's last date is a FRED release date; no weekends, holidays or duplicates")


if __name__ == "__main__":
    main()
