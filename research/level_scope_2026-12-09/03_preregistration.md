# Pre-registration: SPY TA and options levels on the 2023–2026 history, and how many expiries the options levels need

**FROZEN 2026-12-09 00:50 ET, before any touch outcome on these sessions was computed.** Later changes are dated
amendments below, never edits of this text. Code: `02_history_levels.py` (levels, no outcomes) and `04_tests.py`
(outcomes; run once).

## Sessions
- All trading days 2023-03-01..2026-05-29 with the bought OPRA ladder (`research/options_levels_2026-12-08`).
- Excluded, and listed in the output:
  - the 43 ES order-book holdout sessions (`research/es_absorption_2026-12-08/buy_days.txt`), kept unseen;
  - sessions with fewer than 380 SPY 1-minute bars (early closes);
  - sessions without ATR14.
- Label: historical, in-sample for the levels themselves but not used before by any level test.

## Levels (each known at the bar end where it is used)
- **TA:**
  - prior session high, low and close;
  - premarket high and low (SIP 04:00–09:29);
  - opening-range high and low (09:30–09:59, usable from 10:00).
- **OPT,** per scope: call wall, put wall, nearest magnet, next magnet above, next magnet below. These come from the
  5-minute rebuild (`02_history_levels.py`). The levels at mark m are used for bars ending after m, up to the next
  mark. A strike is a level only while it holds a role.
- **Scopes:** D0 (same-day expiry), D01, D012 (the live runner), D5 (next 5 weekdays), WEEK (through Friday, the
  page default). D5 and Monday/Tuesday WEEK exist only for sessions with the days-3–4 pull.

## Events and outcome (identical to the exploratory noise-filter study's chosen rule)
- **Visit rule:** 1-minute closes, band 0.05 × ATR14. An event starts at the first close inside the band, from the
  side of the last close outside it. It ends when a close reaches ±0.10 × ATR14 from the level. Events start
  10:00–15:30.
- **Outcome:** held = the first 1-minute close 0.10 × ATR14 beyond the level on the approach side; broke = 0.10 ×
  ATR14 through it. Still open at the close = dropped (count reported).
- **Fake levels:** 3 copies of the whole day's level set (TA + every OPT scope), each shifted by one offset
  ±U(0.15, 0.50) × ATR14 (seed 20261208 per day).
- **Excess hold** = real hold rate − fake hold rate, pooled over events, with a 95% interval from resampling
  sessions (2,000, seed 7).
- **Dwell:** for OPT levels active at 10:00, the share of 10:00–15:59 closes within the band, vs the level mirrored
  around the 10:00 close. Mirrors within 2 bands of a real level are skipped. Day-level mean difference with the
  same bootstrap.

## Primary hypotheses (Holm over the four, family-wise 5%)
- **H1 TA:** excess hold > 0.
- **H2 OPT (D012):** excess hold > 0.
- **H3 Confluence:** TA events whose level is within 0.10 × ATR14 of an active D012 OPT level have excess hold > 0.
  For fakes, the same condition is applied within each shifted copy.
- **H4 Dwell (D012):** real > mirror.
- **Verdicts:**
  - Works: Holm-adjusted p < 0.05 with the interval above 0.
  - Doesn't work: the interval excludes the smallest effect worth trading, +3 pp for H1–H3 and +1 pp for H4.
  - Can't tell yet: neither.
  - The MDE is reported for each.

## Scope comparison (secondary; the user's question "how many days out do we need?")
- For each scope:
  - visit excess hold and dwell;
  - the paired difference vs D012 (session-resampled);
  - agreement with D012: the share of marks with the same call wall, put wall and nearest magnet;
  - the gamma share of each expiry (`share_0..share_4`), by weekday and by year.
- **Decision rules, fixed now:**
  - **Fewer expiries are enough** if D0 (or D01) has excess and dwell within 2 pp of D012 and the paired
    difference interval includes 0. Then the smaller scope is preferred (less data, same behaviour).
  - **More expiries help** only if D5 or WEEK beats D012 with a paired interval above 0.
  - If neither scope behaves differently from fakes, the scope choice is decided by agreement and cost, not by
    outcome.

## Descriptive only
By year (2023, 2024, 2025, 2026H1), by weekday, and by gamma sign (total GEX at the mark, D012).

## Amendments

- **2026-12-10 00:45 ET (data handling; before any outcome was computed).** The level build stopped on 2023-07-03.
  After the half-day close, five venues sent zero open interest at 13:46 and 14:10 ET, so venues "disagreed". Open
  interest now comes only from messages received before 09:35 ET, the first mark. This is OPRA's 06:30 ET
  publication, stamped 09:31 ET in the backfill before 2023-03-28. A scan of every session showed the values used
  are unchanged. The only later messages are post-close zeros on 2023-07-03 and 2023-11-24, and both are excluded
  as early closes. The build now records a failing session instead of stopping; none failed.
- **2026-12-09 ~00:55 ET (code check, before the run).** The early-close rule counts real SIP bars, not the gap-filled minute
  grid. For options levels, "a mirror within 2 bands of a real level" was implemented as a TA level or a level of the
  same scope.
- **After the run (exploratory, labelled as such in the README).** D0 robustness by year, weekday and role, and a
  five-scope correction. None of it changes a pre-registered verdict.
