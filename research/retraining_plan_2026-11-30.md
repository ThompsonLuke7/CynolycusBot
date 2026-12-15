# Retraining plan: which models, why, and how to run each (2026-11-30)

Written for the project owner and future agents. Status is as of 2026-11-30. Module statuses come from
the year-two checklist's module fix register; the SPY findings come from
`research/spy_regime_replay_2026-11-29/`.

## Summary

| Module | Retrain? | Why | What changes | Where it runs | Blocked on |
|---|---|---|---|---|---|
| SPY day trader | **Yes** | Option-feature leak; no honest validation of the live models; label mismatch | Data (option join, drop `day_id`); label choice; walk-forward OOF | Local (about 20 min CPU) or Colab | Your label choice; option data source |
| 30m swing | **Yes** (deferred by you) | Gap-feature look-ahead (#3 feature by gain in both rankers) | Data (causal gap feature, already fixed in code) | Colab | Your go-ahead |
| HTF swing | **Yes** | OOF covered only rows later confirmed as swings (selected on the future); Stage 3 judged it on another module's label | Label defined on every row; judged on its own pivot trade | Colab | 4H bar decisions (below) |
| Momentum | **Already retrained** (Stage 3 pick L2_20__pit, in shadow) | Rebuild only if the 4H bar definitions change | Bars (09:30 open bar, 16:00 bucket); optional PIT sector features | Colab | Your 4H bar decisions |
| Meta ranker | **Yes, last** | Its inputs are the momentum and HTF scores (HTF's are off-population); theme features hurt; matrix history predates the partial-bar repair | Inputs (new momentum/HTF OOF); drop theme features | Colab | Momentum and HTF first |
| Dealer ranker | No | Rule-based, no trained model | – | – | – |
| Intraday structure | No | Rule-based detectors | Forward test of opening bear-day shorts keeps running | – | – |

**Different labels or better data for all of them?** Not for all.

- **New labels:**
  - SPY: the pivot bar → something measured after entry (your choice, below).
  - HTF: a pivot label defined on every row, not only on confirmed swings.
  - Momentum already moved from the MFE-threshold label to the vol-neutral L2_20 in Stage 3.
- **Better or fixed data:**
  - SPY: the option join, and drop `day_id`.
  - 30m: the gap feature.
  - The 4H bars, if you approve the bar-definition fixes. These feed momentum, HTF and Meta.
- **Inputs only:** Meta, because it stacks the momentum and HTF scores.
- **No retrain:** the dealer ranker and intraday structure.

## Order

1. **Decisions only you can make** (nothing below can start without them):
   - ~~4H bars~~ **decided 2026-11-30 (user): "use 9:30 as the open".**
     - The regular-session bars now include 09:30-10:00 and drop the 16:00-17:00 after-hours bucket.
     - The 14:00 split is kept: 09:30-14:00 and 14:00-16:00.
     - The closing auction (16:00:00) is not in the intraday bars; the official close is in the daily bars.
     - Pre-market and after-hours go to a separate, timed block.
     - Built by `scripts/research_data/build_session_bars.py` (clocks in `core.session_bars.CLOCKS`). The
       decision clock (1h/2h/4h/1d) is pre-registered in
       `research/timeframe_2026-11-30/02_decision_clock_preregistration.md`.
   - ~~SPY label~~ **decided 2026-12-01 (user): train (b) and keep (a).**
     - (b) is the net move of the trade the live policy takes: next-bar open to 4 bars later (the live
       median hold, 40 min) or the session's last close, minus 2 bp.
     - (a) is the swing-pivot label, with its trigger chosen by profit on earlier folds.
     - Both are judged the same way (`strategies/model_training/retrain/spy.py`).
   - ~~SPY option data~~ **decided 2026-12-01: dropped.**
     - The options we collect ourselves are too short to train on: the Dealer Ranker's intraday SPY chain
       snapshots cover 84 sessions (2026-06-12..11-30, 25 of them in the sealed Oct-Nov window), and the
       nightly IV surface starts 2026-09-11.
     - The old daily file was same-day (leaky) and is no longer on disk.
     - The snapshots keep accumulating for a forward-only test once about 2 years exist.
2. **Independent, any time:** the 30m swing (Colab), and SPY (local).
3. **4H chain, in this order:** rebuild the bars and features → momentum Stage 2/3 matrix → HTF on all
   rows → Meta.

## Data to collect before (or alongside) the retrains (added 2026-11-30)

- **Extended hours** (`research/extended_hours_2026-11-30/README.md`):
  - Alpaca SIP serves pre-market and after-hours bars back to 2016. BOATS serves overnight bars from
    about 2025.
  - Our caches strip all of it (`fetch_intraday.keep_regular_hours`), including the 09:30-10:00 half
    hour.
  - On SPY/QQQ, extended-hours features improved the rest-of-day *range* forecast by 2.9-3.8%
    (walk-forward, CI clear of 0). They did not help direction.
  - Overnight (BOATS / 23/5) bars: **not collected** (user 2026-11-30: pre- and after-market are enough).
  - **Collecting since 2026-12-01:**
    - 1-minute SIP bars for 04:00-10:00 and the 4 h after the close, for every PIT stock plus the
      ETFs, 2016 onward (`scripts/research_data/fetch_research_bars_1m_ext.py`, newest first, throttled).
    - Plus official daily bars in the same adjustment snapshot, and raw (as-traded) daily bars.
  - **Feature block:** `signals/extended_hours/features.py` (`extended-hours-block@1`):
    - pre-market flag, bars, volume, relative volume, gap, high/low gap, range vs ATR, close position,
      VWAP deviation, drift since 08:00;
    - break of the prior high/low;
    - prior after-hours return/volume/range;
    - levels.
    Every row is stamped `available_at` = 09:46 ET (09:30 plus the 16-minute SIP delay).
  - **Built by** `python -m signals.extended_hours.build`, which also writes the 09:30-10:00 bar.
- **Bar size** (`research/timeframe_2026-11-30/README.md`):
  - Never tested for any model.
  - Momentum's edge builds over days, so a 1H decision clock is not worth building for it.
  - The open question is HTF pivots detected on 1H instead of 4H (confirmation in about 3 h instead of
    12 h).
  - Pre-register that arm with the HTF rebuild.

## Context block arm X, for every module (added 2026-11-30)

**Why:** you asked for the new market, sector and stock context to go into every module's retrain, not only
30m. 30m was first only because it is the one retrain with no open blocker. SPY waits on your label and
option-source choices; momentum, HTF and Meta wait on the 4H bar rebuild.

**What it is:** one shared table, `context-block@1` (`signals/group_state/feature_block.py`). It is built
once, and each module joins it to its own decision rows.

| Scale | Features (`ctx_*`) | Source |
|---|---|---|
| Stock | trend vs SPY (distance from the 50-session average, 20- and 60-session slope), above its 20-session average, down-minus-up capture, lower high, number of flags; trend vs its own sector ETF | group-state@1 components for one name |
| Sector | the name's PIT sector: trend vs SPY, breadth, capture asymmetry, share of names with lower highs, number of flags; sector code and assignment margin | confident, liquid members, frozen per month (Family A rule) |
| Market | share of liquid names above their 20-session average; share of sectors with ≥ 2 and ≥ 3 flags; 7-vote regime count | PIT universe; `regime_vote.py` |

**Time rule:** a row for session t uses bars through t and is stamped as available at 20:00 ET on t. Any
decision during session t therefore sees session t-1, as the nightly live path would. The join refuses
rows more than 5 days old rather than carrying them forward.

**Which scales go to which module:**

| Module | Stock | Sector | Market | Note |
|---|---|---|---|---|
| SPY day trader | – | – | yes | One ticker. Today it has only the VIX block. |
| 30m swing | yes | yes | yes | Today it has a crude SPY 16-bar proxy, and `sector_id` is static. |
| Momentum and HTF (Stage 2 matrix) | yes | yes | breadth, sector shares, votes | The regime-table components are already in. The arm's PIT sector replaces the XLK fallback. |
| Meta | yes | yes | votes, breadth, sector shares | Drop the theme features as planned. |

**Theme features: removed (decision 2026-12-01).** No hindsight-free backfill exists for the
LLM theme recipe: only today's company descriptions are on disk, and Claude's labels and theme
relationships know what happened after 2022. Only the 0.2 co-movement part can be rebuilt as of
each date. The live HTF model has no theme inputs (108 features); keep it that way. The live
06-20 Meta bundles read 10 (2.7% / 1.0% of gain, `membership_score` #5 in quality). Meta's
`export_for_colab.py` already drops the 13-column block by default, so they leave at Meta's
retrain. Feeding blanks to the live bundles before then was never validated, so they keep the
weekly values until the retrain. Group momentum gets a clean test through the pre-registered
group state (point-in-time correlation groups), not through the LLM taxonomy.

**Why it is an arm and not part of every base model:**
- Context features have hurt before: themes cost Meta −0.0167 rank correlation.
- A daily market feature takes only about 1,500 distinct values over the window. Pasted onto millions of
  intraday rows, it lets a tree memorise good and bad dates.
- The group state failed as a 1-4 week forecast on its own (`research/group_state_2026-11-30/`). It may
  still help a module's own label in combination; only the arm can show that.

**Decision rule, fixed before any run:**
- Train arm X = base + block, with the same folds, embargo and seeds as the base.
- Keep it for a module only if, on validation:
  - its own metric beats the base, with the week-block bootstrap CI clear of 0;
  - it beats its permuted-label twin;
  - it gains in at least two-thirds of the validation years.
- The sealed test and October-November 2026 are not used.

**Before live use:** the research build reads the PIT research bars, which end 2026-09-24. A module that
adopts the block needs a nightly build from the live bar cache, plus a parity check of the two builds over
overlapping months. That is not built yet.

**Validation of the table:** `research/context_block_2026-11-30/README.md`. Built 2026-12-01 (2019-06 to
2026-09, 8.9M stock rows).
- **Coverage:** 97% of 30m rows and 99.6% of Meta rows get a block row. The 30m misses are ETFs; the stock
  table covers stocks only.
- **Regime votes** start in mid-2021, leaving 28% of Stage 2 rows without them.
- **Leak screen passes:** every joined value is 8-20 times smaller than a deliberately leaky same-session
  control.
- **Next:** each exporter joins the block as arm X when its matrix is rebuilt (30m first).

## Protocol for every retrain

These rules come from earlier misses, so each one is required:

- **Walk-forward out-of-fold scores**, with an embargo at least as long as the label horizon, over
  every row the model will score live. Never just swing-zone rows (HTF's miss).
- **Judge each module on its own label, side and trade:**
  - SPY and the 30m swing on both sides;
  - HTF on its pivot trade (not on L2_20).
- **Rankers get a trained-on-permuted-labels control.** A model that learned nothing still shows +2.5
  to +8 points of top-k excess through a volatility tilt.
- **Leak screen before training:** each feature's correlation with the rest-of-period return at fixed
  clocks. Same-day joins and "final close" lookups are how both leaks got in.
- **Parity:** the live feature path must reproduce the training row (decision-state archive).
- **Validation before test:**
  - the momentum/HTF final test stays sealed until about 2027-06;
  - October-November 2026 is not used for selection;
  - record the manifest in the frozen evaluator.
- **Regime and policy** are tested after training, on the module's own replay (as in
  `spy_regime_replay_2026-11-29/02_regime_replay.py`). They are never folded into the label.

## One notebook for every retrain (design 2026-11-30, built 2026-12-01)

**Built:** `strategies/model_training/retrain/`:
- `common.py`: folds, per-fold Drive checkpoints, twin, leak screen, nested HP search, packing.
- `spy.py`: SPY on the 1-minute decision grid (below).
- `xsec.py` (2026-12-01): ONE recipe for every multi-ticker ranker (momentum, HTF, 30m, Meta), a CONFIG
  per module. Pooled binary:logistic (the Stage 3 recipe), twin = labels shuffled within each decision
  time, report in ranking mode (IC within each decision time), and a top-K slot replay marked to market
  at every session close, replayed at each decision cadence (the same model at 1h / 2h / 4h / daily).
- `units.py`: every trainable module, with what it waits for.
- `runner.py`
- `kit.py`, which builds `Data/retrain_kit/cynolycus_retrain/`: code + bundles + `retrain_all.ipynb`.
  Upload the folder to MyDrive.
- `import_results.py`: extracts a downloaded tar into `Data/research/retrain_results/<unit>/<stamp>/`
  and refuses a config-hash mismatch.

**User decisions 2026-12-01:**
- "i want the notebook to be for training all of the modules": every trained module is a unit and the
  notebook enables all of them; a unit without data prints why and is skipped. The 30m deferral is
  lifted.
- "move the spy data to 1min execution": SPY decides at every minute (below).
- "use 9:30 am to 4 split using 1hr": momentum and HTF train on the 1h clock (09:30-10:00, then hourly;
  `core.session_bars` CLOCK_VERSION session-bars@2). Their 2h / 4h / daily numbers are the same model
  replayed at fewer decision times, for information.

**SPY 1-minute decision grid** (`strategies/spy_intraday/Features/minute_grid.py`, `spy-minute-grid@1`):
- The SAME 10-minute recipe built at 10 offsets (bars starting 09:30+k, k = 0..9), so a complete
  10-minute bar ends at every minute from 09:40 to the close. One model trains on all offsets.
- Features from IEX 1-minute bars (what live streams; the old matrix's bars are reproduced exactly at
  offset 0), outcome prices from SIP (`scripts/research_data/fetch_minute_history.py`; IEX history
  starts 2020-07-27). Only complete bars inside the session (the old matrix had a 1-minute 16:00
  closing-print bar in every timeframe).
- Dropped: options, bid/ask, option-wall features (source files gone); `TOS_STDEVALL` (pandas-ta fits
  it over the whole series: future data); cumulative levels (AD, OBV, PVT, NVI, PVI, swing leg count),
  whose value depends on where history starts, so live and training would disagree.
- Replay: a trade can open at any minute and is then managed every 10 minutes from its entry with the
  live rule; replayed at every minute and at today's every-10-minutes (offset 0) with the same model.
- Rows: 1,594 sessions (2020-07-27..2026-11-30) x 381 decisions; the export drops 2026-10-01 onward.
- Live wiring is a separate step after a result: the live runner must score the bar ending at the current
  minute (10x today's feature computations) and stream VIXY minutes.
  - 2026-12-08: today's live agent keeps its tree frame in `IncrementalTreeFrame`
    (`core/API/Alpaca_API/inference/live_inference.py`). Higher timeframes are recomputed only when their
    bar closes; the 10-minute block is recomputed over a 20-session tail; only new rows are scored.
    The design carries over to the grid. Its higher timeframes are clock-aligned and identical for
    every phase, so one cache can serve all 10 phases. Per minute, only the phase whose bar just
    closed needs its 10-minute tail recomputed. Still to add for the grid: a phase offset for the
    10-minute bars, the grid's settings (no date features on higher timeframes, liquidity block) and
    IEX input. A full rebuild took 40-50 s per decision, so a per-minute grid could not run without
    this. `scripts/spy_tree_frame_parity.py` is the replay check to repeat against the grid recipe.
  - 2026-12-09: SPY unit is now `spy-daytrader-retrain@4` (feature audit,
    `research/spy_feature_audit_2026-12-08`): ICS_26 (a future close), VHM_610 (whole-series scale)
    and 19 features that need more than the live buffer's 128 sessions are excluded, leaving 1,446
    features. The kit's SPY bundle has been re-exported. When wiring live, also pass the grid's
    `minute_grid.HTF_ORIGIN` as the tree frame's `htf_origin`; today's default is the old models'
    `TREE_HTF_ORIGIN`, and 4h bars cut from the other origin are an hour off.
  - 2026-12-15: SPY unit is `spy-daytrader-retrain@7` on SIP features (user 12-14: "update spy day trader
    ... to the full sip feed"): `minute_grid --feature-feed sip` = `spy-minute-grid@2`
    (`Data/processed/spy/minute_grid_sip`, SIP 1-minute SPY/VIXY 2016-01..2026-11), rows from 2017-01-03 (grid warm 2016-05-27; the context block starts 2017-01-03).
    Live wiring therefore needs SIP-equivalent minute bars, not the IEX stream: the book recorder's Schwab
    level-one bars (`Data/stream_recordings/schwab_equity_bars_1m`, checked against SIP nightly), switched in
    the same release as the model (checklist #50). research/live_feed_sip_vs_schwab_2026-12-14.

**Unit status (2026-12-02, kit complete for ONE overnight run; user: "run this training once through"):**

| Unit | Matrix | Rows x features | Sealed from | Folds |
|---|---|---|---|---|
| spy_daytrader | `minute_grid.py` (IEX features, SIP fills, 10 offsets) | 588,802 x 1,474 | 2026-10-01 | half-yearly 2022-2026Q3 |
| swing_30m | `rebuild_swing_30m.py --universe live` (@2, 2026-12-03) -> research copy; fixed location block; local rest-of-session screen per ticker chunk | @1: 3,100,151 x 152 (211 tickers); @2: the live list, 1,152 tickers (rows: see the bundle manifest); not PIT | 2026-10-01 | half-yearly 2022-2026Q3 |
| momentum_htf_1h | `build_1h_clock.py` (PIT, 1,500 names/hour, 4H as-of + hourly block) | 24,627,000 x 91 (5,110 securities) | 2026-05-15 (Stage 3 test) | yearly 2019-07..2026-05 |
| meta_ranker | 16:00 rows of the 1h matrix + prior-day calendar/regime; stacks THIS run's momentum/HTF OOF | 2,569,500 x 40 | 2026-05-15 | yearly 2020-07..2026-05 |

Every unit also trains arm X (the shared context table). Kit: `Data/retrain_kit/cynolycus_retrain/` (9.3 GB);
needs a GPU + High-RAM Colab runtime (the notebook stops if RAM < 40 GB); estimated ~5 h. Crash checks
(real data, 1 fold, 3 trees; code path only) passed for all four units. Mishap review:
`research/retrain_mishap_checklist_2026-12-01.md` (35 rows).

**Goal:**
- One Colab notebook runs each module's retrain in dependency order.
- It writes the same report for every model (stats plus charts of predictions against the true labels).
- It packs every result for download back into the repo.

**Structure:** a launcher, not a rewrite. Each module stays a *unit* that wraps its existing trainer
(`stage2_train_colab.py`, `swing_train_colab.py`, `meta_ranker_train_colab.py`, the SPY recipe), so
there is one copy of each training recipe.

| Step | What it does |
|---|---|
| 0. Config | One versioned config per unit, holding the *exact* parameters: label, features, folds, embargo, model family, hyperparameters, seeds. It is written into every artifact's manifest and checked at import against what live loads. This catches wrong-parameter retrains. |
| 1. Load bundle | From `MyDrive/cynolycus_retrain/<unit>/`; fail fast if the manifest hash does not match the config. |
| 2. Leak screen | Each feature's correlation with the rest-of-period return at fixed clocks. Stop on any feature above a set threshold (the SPY option leak would have stopped here). |
| 3. Walk-forward OOF | Expanding window, embargo ≥ label horizon, every row live will score. Each fold is checkpointed to Drive and resumes on reconnect ([[feedback-colab-bundle-autosave]]). |
| 4. Shuffled-label twin | The same recipe on labels shuffled within each bar or day. A model must beat its twin. |
| 5. Hyperparameter search (optional, off by default) | Nested inside the training folds only. Small space (depth, learning rate, trees via early stopping on the inner validation fold, min_child_weight, subsample, colsample), about 20 trials per unit. Every trial is logged, and the selection rule is fixed in the config before the run. Report best vs default *and* vs the twin, because tuning that does not beat the twin is fitting noise. Never select on the test window (the SPY competition seed was picked on its test period). |
| 6. Report | `strategies/model_training/training_report.build_report(..., n_examples=2)` after **every** training: AUC/IC per year with CIs, precision and lift at the live trigger rate, calibration, score distributions, the twin's numbers, and example charts written into the unit's output folder. The charts (`plots/example_<kind>_<i>.png`) show candles, true labels and model signals, for 2 random out-of-sample windows (an unselected sample) and 2 each of most hits / most false signals / most missed labels. Ranking modules mark signals and labels within each cross-section. Demo: `research/spy_regime_replay_2026-11-29/out/training_report/`. |
| 7. Final fit and package | One `results_<unit>.tar` per unit: model, calibrator, config, OOF scores, report. A combined `index.json` lists every unit's status and headline numbers. |
| 8. Import (local) | The existing import scripts, then a parity check and the module's own policy replay (as `02_regime_replay.py`) on validation, before anything goes live. |

**Order inside the notebook:**
1. SPY and the 30m swing (independent).
2. Momentum (only if the 4H bars change).
3. HTF: the all-rows pivot label, plus the 1H vs 4H pivot arm.
4. Meta last, because it reads the momentum and HTF OOF scores.

The notebook skips any unit whose bundle is not on Drive yet, so it can run as soon as the first bundles
exist.

**What to expect:** the clean retrains will probably score *lower* in validation than the old reports.
- Old numbers were inflated by the 30m gap leak, the SPY option leak, HTF's future-selected rows and
  test-period seed picks.
- That drop is the gap that later showed up live; it moves to where it can be seen.

**Testing the decision clock** (30 min ... 1 day; the "4H vs 1H" question). The full pre-registration is
`research/timeframe_2026-11-30/02_decision_clock_preregistration.md`, with arms C (clock), B (feature bar
size), P (HTF pivot confirmation bar) and E (extended-hours block):
- Keep the label horizon and the feature set fixed; the higher-timeframe context stays in the features.
- Train one model on the finest clock's rows (e.g. hourly). Coarser clocks (2h, 4h, daily) are subsets of
  those rows, so the same model is scored at each clock by sub-sampling. No model per timeframe is
  needed, and the comparison is not confounded by different training sets.
- Replay each clock through the module's own policy with the same rules: one position per name, minimum
  hold, re-entry cooldown, same horizon, same costs.
  - Overtrading at a fast clock is a *policy* problem: the model scores every bar, the policy decides
    when to act. With the same rules the trade counts stay comparable.
  - What changes is how *early* the policy can act.
- Momentum: its decay curve shows little to gain (`research/timeframe_2026-11-30/`).
- HTF: the test that matters is pivots confirmed on 1H vs 4H.

## Per module

### SPY day trader (`strategies/spy_intraday`)

**Live today**
- Long entries: `Data/models/ga_xgboost/10min/competition_20260619/long_swing_label` (an XGBoost ranker;
  enters at percentile ≥ 0.85).
- Short entries: `Data/models/ga_xgboost/10min/single/swing_support_single` (a multiclass classifier;
  enters at probability ≥ 0.50).
- Exits: the meta exit model in `Data/models/meta_xgboost/10min/exit`.

**Why retrain**
1. **Leak.** All 67 `spyopt_*` option features carry one value per day, pasted onto every 10-minute bar,
   including 09:30.
   - `spyopt_oiw_call_dual_gamma` correlates **+0.45** with that day's open→close move.
   - Taken from the previous day, it correlates only −0.13.
   - `scripts/build_spy_daytrader_context_export.py::_load_options_daily` joins every numeric column of
     the daily options file by calendar date, with no check of when each column was measured.
   - The live rankers lean on these features for about 5% of their importance, so the leak is not the
     source of their skill. It still contaminates training and every reported test number.
2. **No honest validation of the live models.**
   - The competition seed was chosen on the test period.
   - `swing_support_single`'s "oof" columns equal its in-sample predictions, and its `.npy` OOF array is
     empty.
3. **The label does not pay.** The walk-forward refit finds swing points well (AUC 0.74-0.78 every year),
   but at the live trigger only 41% of long entries (36% of shorts) land on a real swing.
   - Those hits earn about +20 bp; misses lose about −15 bp; break-even needs about 43%.
   - The live-style policy makes −1.34 bp per trade on SPY after 2 bp (2022-04..2026-03).
   - The direction edge after entry is 0-2 bp at any hold.
4. **`day_id`**, an ever-increasing session counter, is a model input
   ([[project-spy-forming-bar-cache]]). Drop it.

**What changes (decided 2026-12-01)**
- The option features: **dropped.** Our own snapshots are too short (84 sessions).
- Calendar counters: dropped by the leak screen's fixed rule. Ten were found, all cumulative
  (A/D, NVI, swing-leg count). `day_id` is not in this export.
- The label: **(b), with (a) kept for comparison.** Both run in the retrain notebook's `spy_daytrader` unit.
  - (b) is trained pooled ("is this trade profitable after costs"), because within-day ranking is a
    look-ahead artifact.
  - (a)'s AUC is mechanical: a random walk scores 0.91 on the same label, against SPY's 0.78
    (`research/spy_regime_replay_2026-11-29/05_pivot_label_random_walk.py`). So (a) is judged on its
    replay only.
- Plus arm X: the market context block.
- Data extended past 2026-04-01 is still open: the matrix ends there.

**How to run now:** the retrain notebook (`Data/retrain_kit/cynolycus_retrain/retrain_all.ipynb`, unit
`spy_daytrader`). Steps 1-2 below are the older manual route.

**How to run (manual route)**
1. Rebuild the base 10-minute dataset through the latest session, then the context export:
   `.venv/bin/python scripts/build_spy_daytrader_context_export.py`.
   Fix `_load_options_daily` first (previous-day join), or remove the options source.
2. Train, either:
   - locally, following `research/spy_regime_replay_2026-11-29/01_walkforward_oof.py` (walk-forward,
     about 20 min on 6 CPUs; its parity check reproduced the live long model at Spearman 0.988); or
   - on Colab with `strategies/spy_intraday/Models/colab/spy_daytrader_train_colab.py`
     (set `SPY_TARGET`, and export the bundle first).
3. Judge it with `02_regime_replay.py` on 2022-2025, with 2026 as holdout. Model option costs from real
   quotes before any live size.
4. Wire it in as a new `competition_ranker` model dir plus calibrator, behind the existing
   `meta_entry_prob_source` switch.

### 30m swing (`strategies/multi_ticker_swing`), exits-only until retrained

**Universe widened (user, 2026-12-03).** @1 trained on the v3 list (212 tickers) while live scores
`trading_universe.json` tiers 1-2 (923 of 1,110), so ~940 listed names were never in training. Unit @2
(`strategies/model_training/retrain/swing30.py`) trains on `trading_universe.json` + v3 = 1,152 names
(`rebuild_swing_30m --universe live`, output `Data/research/swing_30m_wide_20261203`). sector/market_cap_bucket stay
"Unknown" as in v3, so the encodings are unchanged; the export streams ticker chunks; Colab needs a high-RAM runtime.
Still today's names (not PIT): a PIT universe would need 30m bars built from the 1m SIP store, while live trades on
IEX bars.

**Why retrain**
- `signals/location_features.add_daily_high_low_gap_features` picked gaps against the session's
  *final* close. 18% of research rows revealed the day's direction 100% of the time.
- `distance_to_gap_below/above` is the #3 feature by gain in both live rankers
  (`models/oof_ranker_20260618`).
- The code is fixed (causal, live output unchanged); the model is not.

**How to run**
1. Rebuild the training matrix with the fixed feature code.
2. `.venv/bin/python -m multi_ticker_swing.models.export_for_colab`.
3. Colab: `strategies/multi_ticker_swing/data/training_export/swing_train_colab.py`. Checkpoint each unit
   to Drive ([[feedback-colab-bundle-autosave]]).
4. `.venv/bin/python -m multi_ticker_swing.models.import_from_colab path/to/swing_model_bundle.tgz`.
5. Judge it walk-forward on its own long and short trades, with a permuted-label control. Then run a
   regime replay like SPY's.

### HTF swing (`strategies/multi_ticker_swing_htf`)

**Why retrain**
- Its OOF (`models/oof_preds.parquet`) holds only the 48.8% of rows inside swing zones built from pivots
  confirmed 3 bars later. Every HTF score evaluated so far describes a population live never sees.
- Stage 3 judged it on L2_20, momentum's label, not its own.

**What changes**
- A pivot label defined on every row (the Stage 2 matrix already has the `PIV` arm: the HTF swing-low
  zone on all rows, plus `PIV__perm`).
- Judged on its own pivot-swing trade.

**How to run**
- After the 4H bar decisions: rebuild the Stage 2 matrix with
  `strategies/momentum_expansion/ablation/export_stage2.py`.
- Train the PIV arm with `ablation/colab/stage2_train_colab.py`, which resumes per fold from Drive.
- Alternatively, use HTF's own exporter
  (`.venv/bin/python -m multi_ticker_swing_htf.models.export_for_colab`) with
  `models/colab/htf_swing_train_colab.py`, after first removing the swing-zone row filter.
- `run_feature_screen.assert_oof_unfiltered` fails fast if the OOF covers under 90% of rows.

### Momentum (`strategies/momentum_expansion`)

**Status**
- Stage 3 picked L2_20__pit (neutral IC +0.0093, regime-dependent, net negative at top-k).
- `ablation/colab/stage3_final_colab.py` is ready, and shadow scoring is wired into the nightly job.
- The final test is sealed until about 2027-06.

**Retrain only if** you approve the 4H bar fixes (the 09:30 open bar, the 16:00 bucket). Then:
1. Rebuild the bars and features.
2. Rebuild the labels and matrix (`ablation/stage2_labels.py`, `ablation/export_stage2.py`;
   `TRAIN_END` is a hardcoded constant).
3. Rerun `stage3_final_colab.py`.

**Optional:** add the PIT sector history (`research/sector_history_2026-11-27/`). The current `sector_id`
is constant and `rs_sector_*` is mostly "vs XLK" ([[project-momentum-sector-feature-empty]]).

### Meta ranker (`signals/meta_context/meta_ranker`)

**Why retrain (last)**
- Its matrix left-joins the momentum and HTF OOF scores, and HTF's are off-population.
- Theme features measurably hurt it (−0.0167).
- Its matrix history was not rebuilt after the 11-23 partial-bar repair.
- It has no OOF scores, so no Meta regime replay has been possible.

**How to run**
1. After momentum and HTF: rebuild the matrix (`signals/meta_context/build_meta_ranker_matrix.py`).
2. `.venv/bin/python signals/meta_context/meta_ranker/export_for_colab.py`.
3. Colab: `meta_ranker_train_colab.py` (the quality and upside labels; the live default is the `s_combo`
   rank average).
4. Keep walk-forward OOF scores. They are what the Meta regime replay needs.

## What is not a retrain

- **Dealer ranker / Amethyst:** rule-based (levels, gates); no trained model. Stays on per your 10-07
  decision.
- **Intraday structure:** rule-based detectors. Its open item is the forward test of opening-window
  bear-day shorts (pre-registered 11-23).
