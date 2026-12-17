# Pre-registration: can a model with context pick SPY level touches worth fading, and is it the level?

**FROZEN 2026-12-14 02:13 ET, before any model was trained.** Later changes are dated amendments below. Code:
`05_event_table.py` (data), `strategies/model_training/retrain/levels.py` (unit `spy_levels` of the Colab retrain
kit). Training runs in Colab; local runs are code checks only (smoke flags recorded in `results.json`).

## Why
The frozen level test (`03_preregistration.md`) and the context splits (`07_context_splits.py`) found no level effect
on average or in any single context. The user's view is that levels work *with context*, which is an interaction a
model can look for. The design must still separate three answers:
- (a) the model picks good level touches **because they are levels**;
- (b) it picks good touches of **any line**, so the edge is context (mean reversion), not levels;
- (c) it picks nothing.

## Data
- Rows: every resolved visit event in `Data/research/level_scope/event_table.parquet`. That is 764 SPY sessions,
  2023-03-01..2026-05-29, with the 43 ES holdout sessions and 8 early closes excluded.
  - Real lines: TA (prior high/low/close, premarket high/low, opening range) and options levels (same-day and 0–2
    DTE).
  - Fake lines: 3 shifted copies of each day's whole set.
  - The 1.4% of events still open at the close are dropped.
- Prior use, and how far it limits the holdout:
  - The frozen test used these sessions for average hold rates.
  - The context splits used them by 2023–24 / 2025–26 halves.
  - The 2026 holdout below has been seen only in those aggregates, never for a model or a conditional rule. It is
    not a clean out-of-sample period, and the result will say so.
- **Label:** `held`, 1 if a close reaches 0.10 ATR back on the approach side before one reaches 0.10 ATR through the
  level.
- **Trade:** fade the touch, in at the next minute's open, out at the open after the barrier close
  (`pnl_exec_atr` × ATR) minus $0.02 per share.

## Features (all known at the event bar's close)
- **Base arm:**
  - Entry geometry: `side`, `entry_off`, `rw_hold`. These are mechanical; their link to the outcome is
    geometry and is allowed in the leak screen.
  - Time: `minute`, `dow`.
  - Approach: `mv5`, `mv15`, `mv30`, `rv30`, `vol5_rel`.
  - Day so far: `range_so_far`, `pos_in_range`, `trend_into`, `vwap_side`, `gap_toward`, `lvl_from_open`,
    `atr_pct`.
  - Visit history: `visit_no`, `mins_since_prev`.
  - Confluence counts: `n_near_ta`, `n_near_opt`.
  - Line descriptors: `kind` one-hot (PDH, PDL, PDC, PMH, PML, ORH, ORL, OPT); `d0_cw`, `d0_pw`, `d0_mag`,
    `d012_cw`, `d012_pw`, `d012_mag`; `oi_call`, `oi_put`, `oi_d0`, `oi_rank`.
  - Options context: `gex_sign`, `flip_side`, `cw_dist`, `pw_dist`.
  - Fake rows carry the descriptors of the line they copy. Location features are computed at the fake line's own
    price.
- **Arm X:** base plus the shared market context block `context-block@2` (`ctx_mkt_breadth20`,
  `ctx_mkt_sectors_weak`, `ctx_mkt_sectors_breakdown`, `ctx_mkt_regime_votes`). It is joined at the event time with
  `join_market_block`, so a decision in session t sees t−1.
- Never features: day, copy, real flag, track id, layer, level prices, bar index, exit, outcome columns, raw ATR.

## Models and folds
- XGBoost `binary:logistic`, fixed parameters with no search: depth 4, learning rate 0.03, 400 trees, min child
  weight 50, subsample 0.8, colsample 0.8. Fixed seeds.
- Three models per arm and fold:
  - **R:** trained on real-line events, scored on real test events.
  - **F:** the same recipe trained and scored on fake-line events.
  - **T:** R's twin with labels shuffled within each session.
- **Folds:** expanding window. Test quarters start 2024-01, 2024-04, ..., 2025-10 (8 development folds), then the
  holdout 2026-01-01..2026-06-01 (1 fold). Embargo 2 sessions; events end the same day.
- **Trade rule:** take an event when the predicted hold probability is at or above that model's 80th percentile of
  its out-of-fold predictions on all *earlier* folds. Fold 1 has no earlier folds, so it only counts for skill. The
  same rule applies to R, F and T.

## Primary measures (development folds; the holdout reported separately, once)
- **P1, skill:** pooled out-of-fold AUC of R minus T, with a session bootstrap.
- **P2, tradeable:** mean net $/share of the events R selects (session bootstrap, 2,000 resamples).
- **P3, level-specific:** P2 minus the same for F's selected fake events, resampling sessions jointly.
- **Arm choice:** by development P2 only. The holdout is read for the chosen arm only.

## Verdicts (fixed now)
- **Works, levels plus context:** P2 lower bound > 0 and P3 lower bound > 0 on development, and holdout P2 > 0.
- **Works as context only:** P2 lower bound > 0 but P3's interval includes 0. The edge is fading touches of any line
  in the right context. The next step would be a level-free mean-reversion model, not a level model.
- **Doesn't work:** P2 upper bound < +$0.03/share. That is the smallest edge worth automating, about $0.30/share/day
  at ~10 touches a day.
- **Can't tell yet:** anything else, with the number of sessions needed.
- **Size check (before running):**
  - About 12,800 real events in development folds 2–8 give about 2,500 selected trades.
  - With a per-trade spread of about $0.60 and session clustering, the standard error is about $0.016, so the MDE80
    is about $0.045/share.
  - A true edge between $0.03 and $0.045 would most likely read "Can't tell yet".

## Controls and guards
- The shuffled-label twin T guards against the selection-tilt artefact found in earlier top-k studies, where a
  permuted-label model showed fake excess through a volatility tilt.
- The leak screen runs on every feature against `held` at |Spearman| ≥ 0.30, with `entry_off` and `rw_hold`
  allowed as mechanical. Any other flagged feature stops the unit.
- The rows end 2026-05-29. Nothing from the sealed Oct–Nov 2026 window exists in the data.
- The threshold never uses the test fold or a later fold. There is no within-day ranking.

## Amendments
- **2026-12-15, before any training run (no spy_levels result exists).** Arm X uses `context-block@3` instead of
  `@2` (unit `spy-levels@2`). Same four columns, same join. @3 takes sector membership from what the company does
  (SEC SIC as of each filing) instead of a monthly price-correlation pick, which left the two sector-count columns
  blank on 136 sessions under @2 (research/sector_identity_2026-12-15). Within this unit's 2023-03..2026-05 rows the
  breadth and vote columns are unchanged; only `ctx_mkt_sectors_weak` / `_breakdown` values move. Nothing else changes.
