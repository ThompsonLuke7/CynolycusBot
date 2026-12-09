# Retrain mishap checklist (2026-12-01): every past training failure and its guard in this run

Written for the project owner before the one-shot overnight retrain (all modules, one notebook). Each row
is a mistake that actually happened in an earlier training or study, what it did, and what stops it
here. "Enforced" means code fails or refuses; "checked" means a check was run on the real data; "reported"
means the number appears in the results for you to read.

## Leakage and look-ahead

| # | Past mishap | What it did | Guard in this retrain | Status |
|---|---|---|---|---|
| 1 | SPY option features joined by the SAME day (`spyopt_*`) | +0.45 correlation with that day's move, in every test number | Options dropped from every module (our own chain snapshots cover 84 sessions) | Enforced (feature exclusion) |
| 2 | 30m gap feature used the session's FINAL close | Revealed the day's direction on 18% of rows; #3 feature by gain | Matrix rebuilt with the fixed code on repaired bars, written to a new folder; the exporter re-runs the exact check (every feature vs the rest-of-session move, threshold 0.25) and refuses to export on any hit | Enforced + checked at export |
| 3 | `TOS_STDEVALL` (pandas-ta) | Fits its regression line over the WHOLE series: future data in every row | Excluded by name from SPY | Enforced |
| 4 | `day_id` and other ever-increasing counters | Let a tree learn the date | Leak screen drops any feature with abs(rank correlation with row order) >= 0.98; cumulative levels (AD, OBV, PVT, NVI, PVI, swing-leg count) excluded by name; VIXY price level and its products excluded (VIXY decays, so its level is a clock; flagged on the real SPY bundle) | Enforced; SPY screen run on real data: 0 leaks |
| 5 | Meta breadth gate used `trend_persistence`, a FORWARD label, as a feature | A retracted "edge" | Meta's feature list is explicit (base-score ranks, prior-day calendar/regime, liquidity); no forward column can enter; leak screen vs the forward return | Enforced |
| 6 | Meta trained on the base models' IN-SAMPLE scores | Stacking leak | Meta joins only this run's out-of-fold momentum/HTF scores and stops if they are missing or cover < 50% of its rows | Enforced |
| 7 | Within-day ranking of a single ticker (SPY) | Compared each bar with that day's future path (random walk: within-day IC -0.43) | SPY label (b) is trained and scored pooled, never ranked within the day | Enforced |
| 8 | Leak screen in every unit | - | Each unit screens its features against the move still to come before training and stops on a hit | Enforced |
| 9 | Context values repeated on every intraday row | Lets a tree memorize good and bad dates | Context table joined as of the previous session's 20:00 ET row, as a with/without arm with a fixed keep rule | Enforced + reported |

## Selection, folds and controls

| # | Past mishap | What it did | Guard | Status |
|---|---|---|---|---|
| 10 | HTF out-of-fold scores existed only for rows inside future-confirmed swing zones (48.8%) | Every HTF evaluation described rows live never sees | HTF trains on the all-rows pivot label; every test-fold row is scored | Enforced |
| 11 | Competition picked models by validation log loss (rankers excluded) and a seed on the TEST period | Wrong winners, inflated tests | Parameters, seeds and labels fixed in each unit's config before the run (hashed); trading thresholds chosen only from EARLIER folds; selection window and holdout reported separately | Enforced |
| 12 | Walk-forward embargo bug (`run_bakeoff`) | Training rows overlapped the test label window | Embargo in sessions >= the label horizon: SPY 2 (40-min label), 30m 4 (26-bar hold), momentum/HTF/Meta 21 (20-session label); unit-tested | Enforced |
| 13 | Top-k excess with no noise control | A model trained on permuted labels showed +2.5 to +8 points of fake top-k excess (a volatility tilt) | Every variant trains a twin on labels shuffled within each decision time (SPY: within each session); its skill AND its trading replay are reported beside the model's | Reported |
| 14 | ATR-unit labels picked low-volatility names | Label rewarded low volatility, not edge | Momentum/HTF/Meta labels are ranked within the same-time volatility decile | Enforced |
| 15 | Pivot-label AUC looked like skill | A random walk scores 0.91 on the same label (SPY 0.78) | SPY label (a) is judged on its trading replay, not its AUC | Reported |
| 16 | Results only at the end of a period | -14% drawdown was really -43 to -56% | Slot replays mark every open position at every session close (`marked_share` reported); all decision offsets/cadences replayed | Enforced + reported |
| 17 | Sealed test windows | Used for selection in the past | SPY and 30m: no rows from 2026-10-01; momentum/HTF/Meta: no rows from 2026-05-15 (the Stage 3 test, sealed until ~2027-06); any label whose window reaches the sealed window is blanked; a run refuses a bundle with rows past its `data_end` | Enforced (unit-tested) |

## Data alignment and quality

| # | Past mishap | What it did | Guard | Status |
|---|---|---|---|---|
| 18 | Option P&L built on stale trade prints (retracted study) | Fiction from illiquid quotes | No option data in any model | Enforced |
| 19 | 1h/4h caches started at 10:00 and the 4H last bar included 16:00-17:00 after-hours | Features missed the open; research and live bars differed | New session bars (session-bars@2): 09:30 open included, after-hours and the closing auction excluded; checked (SPY 11-06 first open 734.82) | Checked |
| 20 | The old SPY 10-minute matrix had a 1-minute 16:00 closing-print bar | Distorted indicators | Minute grid keeps only complete bars inside the session | Enforced |
| 21 | SPY decisions scored the forming bar 1 minute in; context bars one bucket stale | Live features differed from training | Research grid: complete bars only, features from IEX (the live feed); live wiring is a separate, parity-checked step after a result | Checked (research); live pending |
| 22 | Survivorship | Results from today's survivors | Momentum/HTF/Meta: point-in-time universe including delisted names, lives kept apart, delisted windows exit at the last close; 30m: today's 212 tickers only, flagged as optimistic in its unit | Enforced / flagged |
| 23 | Alpaca dead-symbol traps (zero-volume padding, negative adjusted prices) | Fake bars | Zero-volume bars dropped, securities with non-positive adjusted prices excluded (Stage 3 rules reused) | Enforced |
| 24 | IEX-to-SIP volume switch in the daily cache | Absolute volume floors broke | SPY uses IEX for features and SIP for fills; momentum universe by lagged dollar-volume RANK | Enforced |
| 25 | `fetch_intraday` total-bar cap truncated long histories | Silent gaps | Research fetchers use `limit=None`; month/day files validated for duplicates and window | Enforced |
| 26 | Calendar errors | Juneteenth applied before 2022; 2018-12-05 / 2025-01-09 treated as open | Calendar fixed and matched to Alpaca for 2016-2027; the 6 skipped sessions refetched | Checked |
| 27 | Partial (frozen) intraday bars in the live cache | Training rows from unfinished hours | Research bars come from completed SIP history, not the live cache | Enforced |
| 28 | Upstream source drift (econ calendar dedupe, earnings snapshots, frozen treasury) | Stale Meta inputs | Fixed 11-24; Meta joins them strictly as of the prior day; news and forward guidance excluded (history starts 2023-01, so missingness would mark the calendar) | Enforced |
| 29 | Theme features | Hurt Meta (-0.0167) and carry hindsight | Removed from every module | Enforced |
| 30 | Copy-on-write (pandas-ta import) made arrays read-only | Crashes / silent copies | Label code copies before in-place writes | Enforced |

## Process

| # | Past mishap | What it did | Guard | Status |
|---|---|---|---|---|
| 31 | Colab idle disconnects lost whole runs | Hours lost | Every finished fold saved to Drive at once; rerunning resumes | Enforced |
| 32 | Resuming from checkpoints made with other settings | Mixed recipes in one result | Checkpoints are stamped with the config hash and smoke settings; a mismatch is refused | Enforced (unit-tested) |
| 33 | Retrains with the wrong parameters | Unknown provenance | Config hash in every bundle and result; import refuses a mismatch | Enforced |
| 35 | A column-name collision in a merge (found 2026-12-01 in this build) | The 1h forward-label helper's own pivot column collided with the 4H pivot label; pandas suffixed both and a later `.loc` created a fresh all-empty label, so HTF would have trained on nothing | Fixed at the source; the matrix stage refuses an all-empty pivot label; the export refuses any year whose label rate is outside a plausible band | Enforced |
| 34 | Live/research feature parity (momentum dark live, 30m 169/190 features matching) | Live traded a different model | Parity is a deployment gate after the results (decision-state archive), not part of training | Pending (after results) |
| 36 | Earnings features that ignore report TIME (found 2026-12-02) | Meta's 16:00 rows gave an after-close report day the same values as a before-open one (days_to = days_since = 0, post flag on), about 2,100-2,650 pending reports a year marked as already out; the shared calendar also dates 19-22 ET reports a day late | Meta @2 joins earnings as of the decision from Yahoo report times (`earnings_mode="asof"`, untimed yfinance fill counts from the next open); unit-tested, Meta bundle re-exported 2026-12-03, crash check and leak screen pass. Live Meta must pass `earnings_mode="asof"` when the @2 model is wired (update_meta_matrix.py) | Enforced in training; live pending |
| 37 | 4h bars that depend on where the data starts (found 2026-12-08) | `resample("4h")` anchors bins at midnight of the first day, on the UTC timeline. The live SPY buffer starts ~128 sessions back: on 2026-12-08 that was summer time, so the live 4h bars run 07:00-11:00-15:00 ET. A buffer that starts in winter time gives 08:00/12:00 bars in winter and 09:00/13:00 in summer. The research grid (`minute_grid.py`, from 2020-07-27) has one fixed grid. So for part of each year live and training 4h bars can disagree by an hour. 30m/1h/1d bins are unaffected (an hour shift keeps them aligned) | Not fixed. Before wiring spy.py@3 live: pin the 4h origin (the same fixed origin in research and live), or session-anchor 4h bars | Open |
| 38 | VHM_610 is scaled by the whole window (found 2026-12-08) | pandas-ta's VHM divides by `statistics.pstdev(volume, 610)`, which is the standard deviation of the WHOLE series (610 lands in the mean argument), not a 610-bar one. Training scales by 2020-2026 volume, live by its 128-session buffer, so the same bar gets different values. Within training it is one constant per series, so trees are unaffected; it is a live/training parity break. Not in spy.py@3's exclusion list | Before wiring spy.py@3 live: exclude `VHM_*`, or score live with the training scale. The kit was not changed (built for one run) | Open |

## Not fixed tonight (known limits)

- 30m universe is not point-in-time (its raw bars exist only for today's list).
- Live wiring of every new model (SPY every minute, momentum/HTF on session-bars@2) comes after the
  results, with parity checks.
- The context table's research build ends 2026-09-24; a nightly live build is needed only for a module
  that keeps it.
