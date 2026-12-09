# Decision clock for the higher-timeframe models: 1h vs 2h vs 4h vs 1d (pre-registered 2026-11-30/12-01)

**Question (user, 2026-11-30):**
- Should the higher-timeframe models (momentum, HTF swing, and Meta through its inputs) decide every
  1h, 2h, 4h or once a day?
- Do we need a model per timeframe? The higher-timeframe context is already in the features.

**User decision 2026-12-01 (before any result):** "use 9:30 am to 4 split using 1hr". The higher-timeframe
models train on the **1h clock**: 09:30-10:00, then hourly to 16:00 (`session-bars@2`; the first decision is
at 10:00). Hourly history is stored on the clock hour, so exact 09:30-10:30 hours would need a 30-minute
history of the whole universe. Arm C's 2h/4h/1d numbers are scorings of that same 1h model at coarser
times; they are reported for information and do not gate the 1h choice.

**Written before any result.** None of the inputs below exist yet: the 1-minute store is backfilling and
the session bars and features are not built. Nothing here may be changed after the first result,
except to fix a bug, which is then reported in the results file.

## Data (all research-only; live code reads none of it)

| Input | Source | Status 12-01 |
|---|---|---|
| Regular-session bars at the 1h / 2h / 4h / 1d clocks, **with the 09:30-10:00 open, without the 16:00-17:00 after-hours bucket** (user decision 2026-11-30: "use 9:30 as the open"). The last bar ends on the last continuous print before 16:00. The closing auction lands in the 16:00 minute together with after-hours trades, so it is excluded, and the official close stays in the daily bars | `scripts/research_data/build_session_bars.py` from `bars_1h_sip_adj` + the 09:30 bar of the 1-minute store; split times in `core.session_bars.CLOCKS` (nested: 1h ⊃ 2h ⊃ 4h ⊃ 1d) | builder written and tested; waits for the backfill |
| 1-minute pre-market, 09:30-10:00 and after-hours bars, PIT universe, 2016+ | `scripts/research_data/fetch_research_bars_1m_ext.py` | backfilling, newest first |
| Extended-hours feature block (pre-market gap/range/volume/levels, prior after-hours) | `signals/extended_hours/build.py` | written and tested; used only in arm E |
| PIT universe and lives | `Data/research/pit_universe/securities.parquet` | exists |

Clock split times (a 16:00 close; early closes drop splits at or after 13:00):

| Clock | Bars | Decision times (bar ends) |
|---|---|---|
| 1h | 09:30-10:00, 10-11, 11-12, 12-13, 13-14, 14-15, 15-16 | 10:00, 11:00, 12:00, 13:00, 14:00, 15:00, 16:00 |
| 2h | 09:30-12:00, 12-14, 14-16 | 12:00, 14:00, 16:00 |
| 4h | 09:30-14:00, 14-16 (today's split, plus the open, minus after-hours) | 14:00, 16:00 |
| 1d | 09:30-16:00 | 16:00 |

A decision at 16:00 can only be executed at the next open (options and most of the routing are
regular-hours only). The feed delay (16 min on the free SIP plan) is added to every decision time.

## Arms

### Arm C (primary): the decision clock, one model per module

- **Features:** one multi-scale recipe, the same at every clock. At decision time *t* it reads only bars
  complete at *t*:
  - returns over the last 1h, 4h, 1 session, 5 and 20 sessions;
  - range and ATR on the 1h bars and on daily bars;
  - volume vs its own time-of-day norm;
  - the existing daily context block (`daily_atr_pct`, `daily_dist_*`).
  The higher-timeframe context therefore stays in the features at every clock, as the user noted.
- **Label (fixed across clocks):**
  - momentum: L2_20, measured from the decision price at *t* to the same clock time 20 sessions later;
  - HTF: its all-rows pivot label (the Stage 2 `PIV` arm, swing-low zone from **4H** pivots), from *t*.
- **Training:** one model per module on the **1h-clock rows** (walk-forward folds as Stage 3,
  embargo ≥ 20 sessions), plus the shuffled-label twin.
  - The 2h, 4h and 1d decision times are subsets of the 1h rows, so the same model is scored at every
    clock by sub-sampling.
  - No model per timeframe, and no confound from different training sets.
  - Secondary check: one model per clock trained on that clock's own rows. If it beats the 1h-trained
    model at its own clock, report that, because the shared model would then be unfair to that clock.
- **Policy, identical for every clock:**
  - at most K names (momentum K = 10; HTF K = 10);
  - at each decision time, empty slots are filled with the top-ranked names not already held;
  - fixed hold of 20 sessions, exiting at the same clock time;
  - no re-entry of a name while it is held;
  - Stage 3 cost model; entry at the decision-time price plus the feed delay.

  Overtrading at a fast clock is a policy problem. With slots and a fixed hold, trade counts stay
  comparable and the clock only changes *when* a slot is filled.
- **Measures per clock (validation only):**
  - net portfolio return per day, marked daily;
  - IC and top-K excess at the label horizon;
  - turnover and trade count;
  - mean entry time relative to the 4h clock's entry on the same name and episode;
  - all of it beside the shuffled twin.
- **Decision rule:**
  - Adopt the coarsest clock unless a finer clock beats it on net return per day, with a 4-week
    block-bootstrap 95% CI excluding 0 **and** the same sign in at least 2 of every 3 validation years.
  - Report the minimum detectable effect. From `01_momentum_signal_decay.py`, the 4-hour share of
    momentum's edge is about 6 bp per entry, so for momentum arm C is expected to be underpowered. A
    null there reads "not measurable", not "no effect".

### Arm B (guard): feature bar size at the 4h clock

- At the 4h clock only, compare the multi-scale recipe with today's 4H recipe
  (`feature_matrix_4h`, now built on the new 4h session bars).
- **Why:** if the multi-scale recipe is clearly worse at 4h, arm C's ranking of clocks does not transfer
  to the production recipe. Report it, and rerun arm C with the 4H recipe evaluated hourly on rolling
  4-hour windows.

### Arm P (HTF, rule-based, cheapest): pivot confirmation bar size

- Swing pivots detected on 1h / 2h / 4h / 1d session bars, `pivot_right_bars = 3`. Confirmation
  therefore takes 3 h, 6 h, 12 h or 3 sessions after the low.
- **Trade:** HTF's pivot-swing entry at confirmation, with the module's own stop, target and hold.
- **Control:** the same entries at permuted times within each name-month.
- **Measures:** net return per trade, hit rate, entry latency from the true low, trades per name-year.
- **Decision rule:** adopt a finer pivot bar only if net return per trade beats the 4h pivots with a CI
  excluding 0 and the permuted control shows no such gain. This is the "decide on 1H, trade the 4H swing"
  idea from `README.md` section 3.

### Arm E (optional, after C): add the extended-hours block

- Arm C's best clock, with and without the extended-hours block.
- Same rules. Report the gain and its MDE.

## Windows and sealing

- Validation only: walk-forward folds ending before `FINAL_TEST_START` minus the 20-session embargo.
  This is the momentum/HTF sealed test, which stays sealed until about 2027-06.
- October-November 2026 is not used for any selection.
- No hyperparameter search in this study. It uses the Stage 3 hyperparameters, so clocks differ only by
  clock.

## What would change the plan

- **Arm P picks a finer pivot bar:** the HTF retrain uses it, in its label confirmation and its live
  decision clock.
- **Arm C picks a finer clock for a module:** the live 4H engine for that module moves to that schedule,
  with the same policy slots, and is parity-checked on the new session bars first.
- **Neither:** the 4h clock stays, now with the 09:30 open and without the after-hours bucket.

## Build order

1. Backfill finishes → `python -m signals.extended_hours.build` → `python -m scripts.research_data.build_session_bars`.
2. Arm P, locally (rule-based, minutes).
3. Arm C/B feature matrix at the 1h clock. It is about 3× the 4h matrix's rows, so it is exported for
   Colab and run as a unit of the retrain notebook (per-fold checkpoints to Drive).
4. Replay locally; results go to `research/timeframe_2026-11-30/03_decision_clock_results.md`.
