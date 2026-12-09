# SPY daytrader: honest historical replay and regime rules (2026-11-29)

**Question (user, 2026-11-27/29):** the short-timeframe modules trade bigger moves when volatility is
high. Do regime-based side, size, hold or stop rules make the SPY daytrader better?

**Status:** research only. Nothing here changes live trading.

## 1. Why a replay had to be built, and two data problems found on the way

- **The live entry models have no honest history.**
  - Live long is `competition_20260619` (an XGBoost ranker). Its seed was chosen on the 2025-06..2026-04
    test period.
  - Live short is `swing_support_single`, a full-fit run.
    - Its `p_swing_oof_train.npy` is all NaN.
    - The "oof" columns of its `p_swing_probs.parquet` are identical to its in-sample full-fit
      predictions (equal on 100% of rows).
  - Only 2026-04-02..06-18 (54 sessions) had honest frozen-model scores
    (`backtests/20260619_spy_competition/prediction_frame.parquet`).
- **Leak in the SPY training matrix** (`Data/processed/spy/training_export/spy_daytrader_context_matrix.parquet`).
  - The option features `spyopt_oiw_{call,put}_dual_gamma` and `spyopt_net_oiw_dual_gamma[_per_oi]`
    correlate 0.38-0.54 with the SPY return from 10:00 or 12:00 to the close. Some `spyopt_*theta`
    features reach 0.15-0.20.
  - Intraday direction is otherwise near-unpredictable (E5), so these features carry end-of-day
    information. The manifest says the options file was joined by *same trading day*.
  - The live competition rankers give these features about 5% of their importance; the dual-gamma and
    theta columns get 0.3-0.5%. So the leak is a defect to fix, not the source of the model's skill.
  - The June review found the option features empty in live trading.
  - A broad screen of all 1,645 features found no other clear leak. The 4h/30m features align to the
    previous completed bar (`shift_bars=1`); their 0.10-0.12 correlations are about what chance gives
    across 4,935 tests.
  - **Fix before any SPY retrain:** drop or re-time the `spyopt_*` greeks (use a pre-open snapshot).

## 2. Walk-forward scores (`01_walkforward_oof.py`)

- **Method:** the live long recipe was refit walk-forward.
  - XGBRanker rank:ndcg, grouped by day, relevance graded by MFE, lr 0.035, depth 5, subsample and
    colsample 0.85, 181 trees, seed 43.
  - Expanding window, half-year test folds 2022H1..2026Q1, 2-session embargo.
  - Labels resolve within 20 bars.
  - All `spyopt`, dealer and bid/ask features are excluded (1,576 of 1,645 kept).
- **Short side:** the same recipe on `short_swing_label` (seed 45, 272 trees) is a **stand-in** for the
  live short model. The live short's multiclass label pipeline was not rebuilt.
- **Parity:** the full-feature recipe, refit on the original 70% train split, reproduces the saved winners.
  - Test-period Spearman: 0.988 long, 0.987 short.
  - Top-15% overlap: 86% and 82%.
- **Out-of-sample skill at finding swing points:** AUC 0.75-0.78 long and 0.74-0.78 short in every year
  2022-2026.

## 3. Replay of the live policy (`02_regime_replay.py`, pre-registered)

- **The policy as reproduced:**
  - Independent long and short sides.
  - Enter when the trailing-60-session percentile clears 0.85 (long) or 0.906 (short). These match live
    trigger rates of 14.9% and 9.4% of bars.
  - Soft exit after at least 2 bars held, once the score has been below the threshold for 2 bars.
  - Positions carry overnight.
  - Fills at the next 10-minute open.
  - Underlying SPY returns, minus 2 bp round trip.
- **Not reproduced:** the meta urgent exit and the 1-minute confirmation.
- **Option P&L is not modelled:** there are no honest intraday option marks.

**Walk-forward, 2022-03-30..2026-04-01 (1,004 sessions, 29% BEAR):**

| Rule | Trades | bp/trade | Win | Sharpe | Sharpe − P0 [95% CI] | Halves | Control pct | Verdict |
|---|---|---|---|---|---|---|---|---|
| P0 live-like | 3,770 | −1.34 | 52.3% | −1.11 | – | – | – | – |
| No longs in BEAR | 3,150 | −1.56 | 51.7% | −1.34 | −0.22 [−0.93, +0.55] | −/− | 16th | no |
| Trend side (BEAR shorts only, else longs only) | 2,047 | −1.35 | 54.2% | −0.82 | +0.29 [−0.59, +1.11] | +/+ | 16th | no |
| Half size in BEAR | 3,770 | −1.12 | 52.3% | −1.24 | −0.12 [−0.44, +0.19] | −/− | 6th | no |
| 15% vol target | 3,770 | −1.27 | 52.3% | −1.32 | −0.20 [−0.46, +0.05] | −/− | 0th | no |
| Half size in high session vol | 3,770 | −1.25 | 52.3% | −1.24 | −0.12 [−0.43, +0.17] | +/− | 6th | no |
| BEAR shorts held to the close | 3,552 | −1.28 | 52.6% | −0.99 | +0.13 [−0.51, +0.77] | +/+ | 25th | no |
| Stop 0.5 x daily ATR | 3,879 | −1.36 | 51.9% | −1.16 | −0.05 [−0.36, +0.30] | +/− | – | no |
| Flatten at the close | 3,956 | −1.87 | 49.8% | −2.10 | −0.99 [−2.14, +0.09] | −/− | – | no (worse) |

- **The live policy loses even before option costs.**
  - −1.34 bp per trade on SPY after 2 bp; −5,063 bp cumulative on one unit.
  - Longs −0.64 bp, shorts −2.38 bp.
  - Gross of costs: longs about +1.4 bp, shorts about −0.4 bp.
- **No regime rule is supported.**
  - The trend-side rule's gain (+0.29) is just dropping most shorts. Shifted-regime controls do it
    better in 84% of draws.
  - Flattening at the close is clearly worse: overnight drift helps the longs.
- **By regime (P0):**
  - Longs −0.80 bp not-BEAR, −0.22 bp BEAR.
  - Shorts −1.93 bp not-BEAR, **−3.52 bp BEAR**. The short side is worst exactly when the tape is
    bearish: bearish states are followed by rebounds (E1, E18).
- **"Volatility makes the trades bigger": yes.**
  - In the top third of session volatility the average absolute trade is 31 bp vs 23 bp (longs), and
    24 vs 20 bp (shorts).
  - Those trades also lose less: longs −0.27 vs −0.83 bp, shorts −1.27 vs −2.78 bp.
  - That is why cutting size in high volatility hurt. The vol target was worse than every shifted
    control.
  - Bigger moves are not more edge, though: still negative after costs.
- **Diagnostic (descriptive): direction edge by holding time.** Gross bp after the first bar of each
  trigger, entered at the next open, minus the every-bar baseline:
  - long +0.15, +0.47, +1.06, +1.75, +1.30, +2.17 at 1, 3, 6, 12, 24 and 39 bars;
  - short +0.30, +0.26, −0.12, +1.22, +0.04, +0.93.
  - The model finds swing points (AUC 0.76), but the direction edge after entry is 0-2 bp. A single
    option round trip costs far more.
- **The actual live models, 2026-04-02..06-18 (54 sessions, 4% BEAR, descriptive only):**
  - P0 +0.90 bp per trade, Sharpe +1.20.
  - Longs +3.14 bp (134 trades), shorts −2.52 bp (88).
  - High-session-vol longs +9.4 bp (48 trades).
  - Too few sessions to judge. The pattern matches: the long side is the only one with any edge, and
    shorts lose.

## 3b. Follow-ups (2026-11-30)

**Leak verification**
- **All 67 `spyopt_*` features are constant within every day** (753 days with option data). The value
  is one daily number pasted onto every 10-minute bar from 09:30.
- `spyopt_oiw_call_dual_gamma` correlates +0.45 with *that day's* open→close move.
  - The previous day's value, which is genuinely known at the open, correlates −0.13 with today's move.
  - `spyopt_net_oiw_dual_gamma` gives −0.42 vs +0.18.
- **Mechanism:** `_load_options_daily` joins every numeric column of the daily options file by calendar
  date, with no check of when it was measured. Columns computed at the close (Greeks at the closing
  price) therefore reach the 09:30 bar.
- The source JSONL is no longer on disk, so its snapshot time cannot be read directly. The same-day vs
  previous-day test settles it.
- `spyopt_spot_open_0930` matches the session open to 0.005%, so that column is timed correctly.

**Do the option features help once timed correctly?** No (`03_options_lagged_refit.py`, pre-registered).
- The same walk-forward refit with the 67 features taken from the previous day:
  - AUC changes by at most 0.004 in any year;
  - the 2023-2026 replay gets worse: −1.79 vs −1.27 bp per trade, Sharpe −1.65 vs −1.21.
- **The June claim that the competition model's AUC gain (0.65 → 0.77) came from the option and dealer
  features is wrong.** The leak-free refit with *no* option features scores 0.74-0.78.
- This tests the daily OI-weighted Greek aggregates only. Live dealer levels (call walls from Schwab
  chains) are a different source. Call walls showed a real *rejection* effect in research/gamma_levels
  (41 sessions). They are not in this matrix before 2026-06.

**Why finding swing points does not make money (P0, walk-forward)**

| | Long trades | Short trades |
|---|---|---|
| Swing point at the decision bar ±1 bar | 41% (base rate 7.4%) | 36% (7.3%) |
| Those trades | +20.3 bp, 86% win | +17.0 bp, 81% win |
| The rest | −15.2 bp, 35% win | −13.2 bp, 28% win |
| Hit rate needed to break even | about 43% | about 44% |

- The model is about 5× better than chance at landing on a swing point. That is the 0.76 AUC.
- But a miss costs almost as much as a hit earns, and the hit rate at the live trigger sits just under
  break-even.
- Filling at the signal bar's close instead of the next open changes nothing (±0.2 bp).
- **The label rewards ranking every bar by "is this a swing point", not the money trade-off at the
  trigger.** That is the case for a post-entry label, or for choosing the threshold on profit.

**Final stats (the SPY day trader as it stands)**

| | Value |
|---|---|
| Swing-point AUC, out of sample 2022-2026 | 0.74-0.78 every year (long and short) |
| Replay 2022-04..2026-03, SPY shares, 2 bp RT | 3,770 trades (3.8/day), −1.34 bp/trade, 52.3% win, Sharpe −1.11, max DD −5,438 bp on one unit, median hold 40 min |
| Longs / shorts | −0.64 bp (2,238) / −2.38 bp (1,532) |
| Actual live models, honest window 04-02..06-18 | 222 trades, +0.90 bp, Sharpe +1.20 (longs +3.1, shorts −2.5); 54 sessions only |
| Live paper ledger 09-02..11-24 (options) | 104 trades, −$1,142, 21% win. Most of it ran with the forming-bar bug (fixed 11-23), so it does not test the trained model |

## 4. What this means

- **The SPY daytrader's problem is not regime.** Its entries hold 0-2 bp of directional edge on SPY.
  - That is about the cost of trading shares, and a small fraction of the cost of options.
  - No regime, volatility, hold or stop rule turns it positive.
- **The short side loses in every cell, worst on bearish days.** If the module keeps trading, the
  data-supported change is fewer shorts. That is a side decision, not a regime rule.
- **MDE:** the Sharpe-difference CIs span about ±0.8. Rule effects smaller than that are not measurable on
  4 years of 10-minute trades.
- **Next testable variants:**
  1. A label that targets the move *after* entry (forward return or MFE after the next open) instead of
     the hindsight pivot bar.
  2. Fix the `spyopt` same-day join, then retrain walk-forward.
  3. If the module stays live: long-only, with option costs modelled from real quotes before any size
     decision.

## 5. The pivot label's skill is the shape of the path (2026-12-01, `05_pivot_label_random_walk.py`)

Pre-registered rule: if a random walk's AUC is within 0.05 of SPY's, the skill is mostly mechanical.

- **Setup:** an SPY-like random walk (10-minute bars from 1-minute Gaussian steps at SPY's median volatility,
  39 bars a session), labelled with the **same code** (`add_fractal_pivots` + `add_atr_pivot_swing_labels`).
  The same small causal feature set (recent returns, distance from rolling highs/lows, candle position) and
  the same classifier are used for both; the last 30% of sessions are the test set.

| Data | Base rate | AUC | Hit rate of the top 15% |
|---|---|---|---|
| SPY 2020-12..2026-04 | 7.4% | 0.78 | 20% |
| Random walk, run 1 / run 2 | 7.8% / 7.7% | 0.91 / 0.91 | 35% / 34% |

- **Verdict:** the label is predicted *better* on a path with no edge than on SPY. A bar that price has just
  fallen into tends to become a fractal low on any path, so "finds swing lows" says nothing about the move
  after entry. The −1.34 bp/trade replay is what that looks like.
- **Rule from here:** judge the pivot label (a) only on its trading replay, never on AUC.
- **A second artifact of the same kind:** ranking bars *within a day* compares each bar with that day's whole
  path, which includes the future. A causal "price vs today's open" feature has within-day IC −0.43 on a
  random walk (−0.48 on SPY) but pooled IC +0.02 (+0.035 on SPY). A smoke run of label (b) as a within-day
  ranker showed a "mean daily IC" of 0.25 for that reason. So the retrain trains (b) pooled ("is this
  trade profitable after costs") and reports pooled metrics only
  (`strategies/model_training/retrain/spy.py`, `spy-daytrader-retrain@2`).
- **Not tested:** whether the live recipe's day groups also bias (a)'s ranking. Its replay will show it.

## Reproduce

```
OMP_NUM_THREADS=6 PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/01_walkforward_oof.py   # ~20 min
PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/02_regime_replay.py                       # ~2.5 min
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/05_pivot_label_random_walk.py  # ~10 min
```
Seeds: 43 and 45 for the models, 20261129 for the replay controls. Scores land in
`Data/research/spy_regime_replay/oof_scores.parquet`.
