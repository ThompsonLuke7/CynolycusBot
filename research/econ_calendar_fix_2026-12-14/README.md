# Economic calendar: published release dates instead of date rules

2026-12-14. Data fix, not a study: no model was trained or scored, so there are no in-sample or out-of-sample
results. Scope: `signals/events/economic_calendar.py`, the parquet it builds
(`signals/news/data/processed/economic_calendar.parquet`), the eight macro-calendar features that read it
(`signals/meta_context/build_meta_ranker_matrix._join_economic_features`, used by live Meta/HTF/30m rows and the
Meta retrain export) and the Meta Ranker retrain bundle.

## What was wrong

The weekly refresh's alignment audit showed the next high-impact event as 2027-01-01, a market holiday. The calendar
placed the jobs report (NFP) on the first Friday of every month and CPI on the weekday nearest the 12th. Checked
against BLS's own release archive for 2015-2026 ([01_check_dates.py](./01_check_dates.py)):

| Event | Months 2015-2026 | Rule date wrong | How far off |
|---|---|---|---|
| Jobs report | 144 | 27 (26 moved + October 2025, which never came out) | a week in 19 of the 26 (BLS often uses the second Friday when the first falls on the 1st-3rd, and never New Year's Day); 1 day in 4 (Thursday before a July 4 holiday); 5-13 days in 3 (shutdown delays) |
| CPI | 144 | 114 (113 moved + November 2025, no release that month) | median 2 days, up to 14; BLS released anywhere from the 10th to the 24th (the 26th in 2015) |

The rules also listed reports that never happened (October 2025: BLS published neither report because of the
appropriations lapse) and missed the late ones (September 2025 jobs on 11-20, November 2025 jobs on 12-16, January
2026 jobs on 02-11, September 2025 CPI on 10-24, November 2025 CPI on 12-18).

## What changed

- `_NFP_DATES` and `_CPI_DATES` hold BLS's release dates: the news-release archives for 2015 to 2026-12, the BLS
  release schedules for 2027 (both fetched 2026-12-14). The FOMC list is unchanged.
- Every listed date up to FRED's last date (2026-12-04 jobs, 2026-12-10 CPI) is a FRED release date for the same
  release (FRED release 50 "Employment Situation", release 10 "Consumer Price Index"): 0 mismatches out of 310. No
  date falls on a weekend or federal holiday, and there are no duplicates. FRED also lists 11 dates that are not the
  monthly report and are left out: 2020-05-11, 2024-01-10 and 2024-08-21 for the jobs release (2024-08-21 is the
  preliminary benchmark revision; the other two were not identified), and one February date a year for CPI
  (2015-2024, before the January report; consistent with the annual seasonal-factor revision, not checked one by one).
- The lists end where the published schedules end (December 2027). The build logs a warning, and the alignment
  audit's `econ_calendar` check now FAILs, once any one kind (FOMC, jobs, CPI) has no date within its normal gap
  (60/45/45 days). Before, the check only asked for "any high-impact event in 45 days", which cannot see the jobs
  dates run out while CPI and FOMC continue. Extend the lists when BLS and the Fed post 2028 (usually by the fall).
- `economic_calendar.parquet` rebuilt: 412 events, 2015-01-09 .. 2027-12-10 (was 414, 2015-01-02 .. 2027-12-13). The
  pre-fix file is kept at `raw/economic_calendar_before_fix_20261214.parquet`.

## What it changes

[02_feature_impact.py](./02_feature_impact.py) runs the production feature function on every session
2016-01-04 .. 2026-12-11 with the old and the new calendar (`out/feature_impact.json`):

- 62% of sessions have at least one of the eight features changed (44-78% by year).
- `days_to_macro_event` / `days_to_high_impact_macro` change on 32% of sessions, by 5.7 days on average when they
  do; `days_since_*` on 49%; the today / next-3-days counts on 9% / 15%.
- **Live:** nothing caches the calendar. The next `update_meta_matrix` run (nightly readiness, 22:15 ET) computes
  12-14 onward with the new dates, no restart needed. For 12-14: next event 2027-01-08 jobs (was 2027-01-01), last
  event 12-10 CPI (was 12-11). Matrix rows already written keep their old values.
- **Retrain kit:** only the Meta bundle carries these columns (momentum/HTF 1h, swing_30m, SPY and spy_levels have
  none). It was re-exported as `meta-ranker-retrain@5`; see Results. The @4 bundle is archived at
  `Data/retrain_kit/_archive/meta_ranker_v4_20261214`.
- **Deployed models** were trained on older calendars, so live inputs move further from their training rows on the
  days where the dates differ. Their training profile for `days_to_macro_event` (0.1-99.9% range 9-30 days) was
  already unlike any real calendar (the 2026-11-24 dedupe-collapse finding), so the retrain is the fix there.

## Look-ahead: the shutdown releases

The lists hold the dates the reports came out. A release moved by a shutdown was rescheduled only after the shutdown
began, so on sessions before BLS announced the new date the features can see a schedule nobody knew yet. Upper
bound: the sessions whose next event is a moved release (announcement dates not checked, so the leaking share is
unknown, at most these sessions):

| Moved release | Sessions where it is the next event |
|---|---|
| CPI Sep-2025, out 2025-10-24 | 2025-09-18 .. 10-24 (27) |
| Jobs Sep-2025, out 2025-11-20 | 2025-10-30 .. 11-20 (16) |
| Jobs Nov-2025, out 2025-12-16 | 2025-12-11 .. 12-16 (4) |
| CPI Nov-2025, out 2025-12-18 | 2025-12-17 .. 12-18 (2) |
| Jobs Jan-2026, out 2026-02-11 | 2026-01-29 .. 02-11 (10) |
| CPI Jan-2026, out 2026-02-13 (counted to be safe; not checked whether it moved) | 2026-02-12 .. 02-13 (2) |

That is at most 61 of 2,752 sessions. Using the originally scheduled dates instead would list reports that never
came out (October 2025), which is wrong on the other side. The FOMC list's rule (leave out what was not scheduled
in advance) has no clean equivalent for a delayed release, so this is recorded rather than removed.

## Results

- **Date check:** 310 of 310 listed dates up to FRED's last date are FRED release dates; no weekend, holiday or
  duplicate (`out/check_dates.json`).
- **Meta bundle @5 vs @4** (`out/compare_meta_bundle.json`): same 2,569,500 rows in the same order, 38 features.
  Nothing outside the eight macro columns changed. Share of rows changed: `days_since_*` 49.6%, `days_to_*` 31.8%,
  next-3-day counts 14.2%, today counts 9.0%.
- **New blanks:** 6,000 rows each (2025-09-18..09-23 for `days_to_macro_event`, 2025-10-20..10-23 for
  `days_since_macro_event`). There really was no FOMC, jobs or CPI release between 2025-09-17 and 2025-10-24
  (37 days), past the features' 30-day cap (`MAX_MACRO_EVENT_DISTANCE_DAYS`); live computes the same. The September
  sessions are inside the look-ahead window above (the shutdown began 2025-10-01).
- **Audit:** `econ_calendar` PASS for 2026-12-14, next high-impact event 2027-01-08.
- **Tests:** `signals/events/tests/test_economic_calendar.py` (new: New Year's dates, no weekend/holiday/duplicate,
  one report a month except the lapse, build window, expiry warning) and the new per-kind check in
  `scripts/tests/test_alignment_audit.py`.

Not done: the live Meta matrix's past rows keep the old values (live only scores the newest rows); the deployed
models are unchanged until the retrain; the Colab kit with Meta @5 still has to be uploaded.

## Reproduce

    PYTHONPATH=. .venv/bin/python research/econ_calendar_fix_2026-12-14/01_check_dates.py [--fetch]
    cp signals/news/data/processed/economic_calendar.parquet research/econ_calendar_fix_2026-12-14/raw/economic_calendar_before_fix_20261214.parquet
    PYTHONPATH=. .venv/bin/python -m signals.events.economic_calendar --build
    PYTHONPATH=. .venv/bin/python research/econ_calendar_fix_2026-12-14/02_feature_impact.py
    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit --units meta_ranker --reexport --note "..."
    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/compare_matrices.py \
        Data/retrain_kit/_archive/meta_ranker_v4_20261214 Data/retrain_kit/cynolycus_retrain/bundles/meta_ranker \
        --glob 'meta_*.parquet' --key timestamp entity \
        --allowed days_to_macro days_since_macro days_to_high_impact days_since_high_impact macro_ \
        --out research/econ_calendar_fix_2026-12-14/out/compare_meta_bundle.json

Tests: `signals/events/tests/test_economic_calendar.py`, `scripts/tests/test_alignment_audit.py`.

## Sources

- U.S. Bureau of Labor Statistics, "Employment Situation" news release archive,
  https://www.bls.gov/bls/news-release/empsit.htm (accessed 2026-12-14; release dates from the PDF file names).
- U.S. Bureau of Labor Statistics, "Consumer Price Index" news release archive,
  https://www.bls.gov/bls/news-release/cpi.htm (accessed 2026-12-14; release dates from the PDF file names; source
  of the "Not published because of 2025 lapse in federal government appropriations" note).
- U.S. Bureau of Labor Statistics, release schedules for the Employment Situation and the Consumer Price Index,
  https://www.bls.gov/schedule/news_release/empsit.htm and https://www.bls.gov/schedule/news_release/cpi.htm
  (accessed 2026-12-14; 2027 dates).
- Data/API: Federal Reserve Bank of St. Louis, FRED API `fred/release/dates`, releases 50 (Employment Situation) and
  10 (Consumer Price Index), https://fred.stlouisfed.org/docs/api/fred/release_dates.html (fetched 2026-12-14;
  `raw/fred_release_dates_20261214.parquet`).
- Data/API: Alpaca Market Data API, SIP SPY daily bars 2016-01-04 .. 2026-12-11
  (`Data/research/regime_bars/alpaca_sip_split/SPY.parquet`), for the session list only.
