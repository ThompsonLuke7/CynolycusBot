# Pre-retrain audit: what each model is for, what it is fed, and what to fix first (2026-12-14)

Written for the project owner, as the last check before the one-shot retrain
(`Data/retrain_kit/cynolycus_retrain/`, plan `research/retraining_plan_2026-11-30.md`). Every number below was
measured on the kit bundles as they stand on 2026-12-14 (scripts 01-04 in this folder; Meta read after the
`meta-ranker-retrain@5` re-export of 16:59 ET). Nothing in the kit was changed by this audit.

## Bottom line

- **The plan is sound in structure.** Labels are stable year to year, the walk-forward folds, shuffled-label
  twins, leak screens and sealed windows are in place, and the momentum/HTF and Meta inputs are clean.
- **Three things should be fixed before the run** (details in "Before the run"). **All three were applied on
  2026-12-14**; see section 7, "Applied 2026-12-14":
  1. **30m swing: the gap features are broken.** `gap_pct` / `gap_to_atr` / `overnight_ret` measure each bar's
     open against the previous bar's close (always ~0), not the overnight gap. On the opening bar they are blank,
     and the label builder drops any row with a blank, so **no 10:00 ET decision is in the 30m training data**.
     `gap_fill_rate_20d/60d` is 0 by construction and `sector_id` is constant.
  2. **SPY: 254 of its 1,446 columns carry almost nothing.** 13 are constant, 142 hold one value on at least 99%
     of rows (139 of them candlestick patterns), and 99 are exact copies of another column. The old pipeline cut
     SPY to 300 features or fewer with the GA step; the retrain feeds all 1,446.
  3. **No early stopping anywhere.** Tree counts are fixed and inherited: SPY's 181/272 come from the old live
     models (a different label, objective and feature set); momentum/HTF use 400 trees where Stage 3's early
     stopping chose 108-143 at the same learning rate.
- **The Iran question:** no retrained model reads news. The SPY model would see the market's *reaction* (a sharp
  10-minute drop, a VIXY spike) inside its daily trend context, not the headline. Our news archive cannot train a
  model yet: 1.60M of its 1.62M records are from 2026, and SPY/QQQ-tagged news starts in 2026.
- **Condensing:** momentum and HTF already share one matrix and one run. Meta's quality label is momentum's
  label on a subset of momentum's rows, so Meta has to beat momentum's own score there or it should go. That
  check needs no kit change.

## 1. The models, top down

The notebook trains 5 units. They become 7 production models plus 1 research model. The main difference is not
only the time frame: the models also differ in **universe** (SPY alone vs many stocks), **question** (when to
trade one instrument vs which names to hold) and **side** (both sides vs long only).

| Model | Hypothesis (where the edge would come from) | Use case | How the model is meant to capture it |
|---|---|---|---|
| **SPY day trader** (long, short) | SPY's next ~40 minutes are partly predictable from its multi-timeframe technical state (10m to daily trend, VWAP and prior-day levels, volatility, VIXY), mainly around intraday turning points. | Intraday SPY long/short (or 0DTE options on it); decide at any minute, hold ~40 min, 2 bp cost. | One XGBoost per side scores every minute. Enter when the score is in the top 15% (long) / 9% (short) of its trailing 60-session distribution. Two labels are compared: (a) "this bar is a swing low/high" and (b) "this 40-minute trade nets > 0 after cost". The model must beat a twin trained on labels shuffled within each day, which isolates timing *within* the day. |
| **30m swing** (long, short) | Among ~1,150 liquid stocks, names setting up a swing on 30m bars (pullback to support in an uptrend, or the mirror for shorts) move further over the next 2 sessions than the rest. | Multi-name swing trades on both sides; 5 slots per side; 26-bar (2-session) hold; 10 bp. | A pooled classifier scores every name at every bar; the top 5 unheld names fill free slots. |
| **Momentum** (L2_20) | Stocks in strong, orderly trends relative to the market keep outperforming for about a month, *after removing the volatility effect* (so it is not just buying the most volatile names). | Long-only, 10 slots, 20-session hold; decides hourly. | Label = top 20% of 20-session SPY-excess return *within the name's volatility decile*. The model ranks names within each hour. |
| **HTF swing** (PIV) | In the same universe, names forming a 4H swing low (a dip inside a trend) bounce over the next 5-15 sessions. It is the buy-the-dip counterpart of momentum's buy-strength. | Long-only, 10 slots, 10-session hold. | Label = inside a 4H swing-low zone, defined on every row (the old model only ever saw rows later confirmed as swings). |
| **Meta** (quality L2_20 + upside L1_20) | Which of momentum and HTF to trust, and how much beta and volatility to take, depends on the market state: credit, breadth, rates, liquidity, the macro calendar and earnings. | Daily at 16:00, 10 slots, 20 sessions; live uses the average of the two scores. | Stacks this run's out-of-fold momentum/HTF ranks with 32 market-level inputs and 6 per-stock inputs. Both labels are top-20% labels re-centred every day, so market-level inputs can only help through interactions (e.g. "in credit stress, prefer low beta"). By construction they cannot predict the day's base rate. |
| *spy_levels* (research) | Context can pick level touches worth fading, and real lines beat randomly shifted fake lines. | Nothing deploys from it. | Pre-registered R/F/twin design (`research/level_scope_2026-12-09/08_ml_preregistration.md`). |

**Against the mission in `AGENTS.md`:** this retrain covers the price-structure and market-context side. News,
options/dealer positioning, fundamentals and order flow are *not* model inputs, because none of them has
multi-year point-in-time history; a blank column for most of the training years would act as a date marker.
Those sources stay in rule-based modules (Dealer Ranker, intraday structure) and forward shadow logs until they
have enough history.

**What each run must beat:**

| Model | Earlier measurement |
|---|---|
| SPY | The direction edge after entry was 0-2 bp at any hold, and the live-style policy made −1.34 bp/trade on 2022-04..2026-03 (`research/spy_regime_replay_2026-11-29`). |
| Momentum | Stage 3's validation IC was +0.0093 (`research/execution_quality/28_stage3_validation.md`). |
| HTF | Has never been judged on its own trade. |

These numbers are the bar to clear, not a forecast.

## 2. Do we need all of them?

| Pair | Same label? | Same rows? | Verdict |
|---|---|---|---|
| Momentum vs HTF | No (strength vs dip) | Yes, one matrix | Already condensed: one matrix, one run, two labels. Keep both labels; they are opposite hypotheses. |
| Meta (L2_20) vs momentum | **Yes** (`y_L2_20`) | Meta's rows are momentum's 16:00 rows | Meta is "momentum plus HTF plus market state". **After the run, compare Meta's out-of-fold IC with momentum's own out-of-fold score on the same 16:00 rows.** If Meta does not beat it, drop Meta and keep momentum. This reads the result tars locally; no notebook change. |
| 30m vs the 1h matrix | No (2-session swing) | No (today's list, not point-in-time) | **Optional / later:** a 2-session label on the point-in-time 1h matrix would replace the separate 30m pipeline (and its bugs and survivorship) with a third head on one matrix. It lacks some of 30m's intraday location features, so it is a test, not a swap. |
| SPY long vs short | Mirror labels | Same rows | Keep both: the two sides behave differently (shorts lost in the regime replay). |

Per run, the notebook trains 20 variants: SPY 4 (two labels × two sides), 30m 2, momentum/HTF 2, Meta 2, each
with and without the shared context block (arm X). Every variant also trains a shuffled-label twin in every fold.

## 3. What the models are fed: measured on the bundles

### 3.1 Data quality

Sample: SPY phases 0-1 from 2020-12-18 (111,184 rows); momentum/HTF 600k rows over 2017-2026; 30m 480k rows over
2021-2026; Meta 300k rows over 2019-2026. "Duplicate" means a rank correlation of at least 0.99 with another
column in the same unit.

| Unit | Features | Blank columns | Constant or ≥99% one value | Exact duplicates | Hygiene rule keeps | Label rate by year |
|---|---|---|---|---|---|---|
| SPY | 1,446 | 1 over 50% (`vwap_slope__4h`: no prior 4H bar in the session) | 13 + 142 (139 candle patterns) | 99 | **1,192** | pivot 7.5% each side; (b) long 45-48% / short 41-43% positive after cost; flat by year |
| 30m | 152 | `gap_fill_rate_20d` 52% | `sector_id`, `gap_fill_rate_20d/60d` (all 0); `market_cap_bucket` 98% | 13 | **136** | long ~16%, short ~16%; flat |
| Momentum/HTF | 91 | none over 5% | none | 1 (`dollar_vol_surge_20` = `rvol_20`) | **90** | L2_20 20.0%; PIV 23-26%; flat |
| Meta | 35 (+3 stack) | none over 5% | none | 7 (e.g. `days_to_macro_event` = `days_to_high_impact_macro`; `credit_risk_z` = `risk_appetite_hyg_iei_z`) | **28** | 20%; flat |
| Arm X (21) | | 0.1-9% (sector fields; ETFs and young names) | | | | |

None of the units shows an era gap: no feature's blank share moves by more than 20 points between the first and
last year. That reflects the 12-14 history backfill.

**Why the SPY count matters.** The SPY model learns day-level context from about 1,400 training sessions while
choosing among 1,446 columns:
- 270 are candlestick patterns, and half of those fire on fewer than 1% of bars.
- Most oscillators appear five times, once per time frame.
- At |ρ| ≥ 0.95, the 1,446 columns collapse to about 1,168 groups.

XGBoost ignores useless columns better than most models, but with a weak signal each extra column is another
chance to fit noise. That is the garbage-in risk the old GA step (≤ 300 features) addressed.

### 3.2 Bugs found (30m)

- **`gap_pct`, `gap_to_atr` and `overnight_ret`** (`strategies/multi_ticker_swing/features/build_features.py`,
  lines 387-400):
  - The "previous close" lookup uses the *current* session's key, so each value is the bar's open against the
    previous bar's close. The median is 0.07% after 10:30; the 99th percentile is 1.0%.
  - On the 09:30 bar the value is blank.
  - `build_labels.py` (line 510) drops every row with a blank feature, so the 09:30-10:00 bar never enters
    training. Verified: `training_matrix.parquet` starts each session at the 10:00 bar, so the first decision
    is at 10:30 ET.
  - The same function feeds live 30m features, so live and training agree with each other, but both are wrong.
- **`gap_fill_rate_20d/60d`** (`signals/location_features.py`, lines 229-238): a "gap" is counted only when the
  day never traded back into the prior day's range, and "filled" asks whether it did. That is false by
  definition, so the rate is always 0.
- **`sector_id`** is constant ("Unknown" for the whole universe) and **`market_cap_bucket`** has one value on
  98% of rows. Arm X carries a real point-in-time sector.
- **Not a bug:** I first suspected a one-bar delay between the 30m features and the entry. It is not one. The
  exporter joins outcomes on the bar's start time before re-stamping the row to the bar's end, so information
  through 10:30 pairs with entry at the 10:30 open.

### 3.3 Example rows (2025-06-13, the morning after Israel struck Iran)

Real training rows from the bundles (`03_example_rows.py`; full rows in `outputs/example_row_*.csv`):

| Model, row | Selected inputs (value) | Label / outcome |
|---|---|---|
| **SPY**, 10-min bar ending 10:00 ET | SPY last 20 min −0.35%; last 16 bars −0.86%; 0.19% below VWAP; volume z +1.3; **VIXY 10-min z +2.82**, VIXY +5.4% over 40 min; daily: 4.3% above its 50-day EMA, close z(50d) +1.31; regime votes 1 of 7; breadth 65% | pivot long 0, short 0; 40-min trade 598.17 → 598.32 (+2.5 bp gross) |
| **Momentum/HTF**, NVDA 16:00 | liquidity rank 0.999; 20-session return +5.3% (+4.0% vs SPY); 3.0 ATR above its 50 EMA; ADX 32; 4-week return +21.5%; beta 1.77; cross-section 20-day rank 0.77; today's hour bar −0.13 ATR | L2_20 = 1 (next 20 sessions +18.9%); PIV = 0 |
| **Meta**, NVDA 16:00 | daily ATR 2.8%; 5 days to the next high-impact macro release; 2s10s +0.46; risk appetite z −0.61; credit z +0.14; liquidity stress z −0.89; breadth z +1.15; sector dispersion z −1.83 (all as of the prior day) | L2_20 = 1, L1_20 = 1 |
| **30m**, NVDA decision 11:00 | last bar −1.2%; RSI 30.7; below VWAP; volume 2.4× normal; SPY −1.1% over 4 bars; **USO +7.0%, GLD +1.5% over 4 bars**; `gap_fill_rate_60d` 0 and `sector_id` 0 (the dead columns) | long 0, short 0; 26-bar long return +2.2% |

## 4. The Iran example: can the SPY model combine a war headline with its daily features?

**What it sees:** not the headline. Its only outside input is VIXY. It has no oil, gold, bond, QQQ, overnight-gap
or premarket columns. On the row above, the morning after the strike looks to the model like "a sharp volatility
shock (VIXY 2.8σ on 10 minutes) inside a daily uptrend, in a benign regime". It combines the market's reaction
with its daily context, and then does whatever similar shocks did in training. It cannot tell a war from a hot
CPI print or a large sell program. The 30m model sees a little more: USO +7% and GLD +1.5% that morning are a war
signature it can use.

**Would a headline input help?** I checked how SPY actually traded on five verified war/strike days (Alpaca SIP
daily bars, `02_war_headline_days.py`):

| Session | Event | Gap | Open → close | Day | Next 5 sessions | Day range vs 20-day average |
|---|---|---|---|---|---|---|
| 2020-01-03 | US strike kills Soleimani (overnight) | −1.14% | +0.40% | −0.75% | +1.00% | 1.94× |
| 2022-02-24 | Russia invades Ukraine (overnight) | −2.62% | +4.13% | +1.40% | +1.80% | 1.96× |
| 2024-10-01 | Iran fires ~180-200 missiles at Israel (in session) | −0.06% | −0.83% | −0.90% | +0.80% | 1.21× |
| 2025-06-13 | Israel strikes Iran (overnight) | −0.87% | −0.25% | −1.12% | +0.82% | 1.28× |
| 2025-06-23 | First session after US strikes on Iran; Iran fires at Al Udeid (in session) | +0.13% | +0.86% | +0.99% | +2.95% | 1.36× |

- **Overnight news** was already in the gap before a day trader could act. After the open, SPY rose in 2 of 3
  cases.
- **News during the session** went one way once and the other way once.
- **Volatility** was above normal every time (1.2-2.0×), and SPY was higher 5 sessions later every time.

Five events is an illustration, not a test. Still, "war means sell" is mostly true of the gap and not of the
tradable part of the day, and a model cannot learn a rule from a handful of rows among 588,000.

**The tool that fits:** a rule-based **market-shock risk overlay**, not a model input:
- When a headline (keyword and source, from the 60-second Alpaca news poller) coincides with a confirmed reaction
  (an SPY 1-minute move above k × ATR and a VIXY spike), pause new entries, cut size or widen stops for N minutes.
- This matches the regime finding that market state predicts *risk*, not direction (E1-E18).
- Also start logging those events now, so there is a forward test set.

**Optional / outside this retrain:** the extended-hours block (`signals/extended_hours`, built 2026-11-30) carries
the overnight gap and the premarket range. It improved SPY/QQQ range forecasts by 2.9-3.8% and did not help
direction. It is the natural SPY arm for overnight news, but it is in no unit today.

## 5. Data sources

| Source | What it provides | History in training | Used by | Notes |
|---|---|---|---|---|
| Alpaca IEX 1-min bars (SPY, VIXY) | SPY features (the live feed) | 2020-07-27 → (rows from 2020-12-18) | SPY | IEX is what live streams |
| Alpaca SIP 1-min bars (SPY) | Fills and exits for labels/replay | 2016 → | SPY, spy_levels | |
| Alpaca SIP 1h/1d point-in-time bars, 7,586 securities incl. delisted | Momentum/HTF/Meta features, labels, daily marks | 2017 → | Momentum, HTF, Meta | Survivorship-free universe (top 1,500 by lagged $ volume) |
| Alpaca 30m bars (live cache, IEX) | 30m features and labels | 2021-02 → | 30m | Today's list, not point-in-time (optimistic); absolute `dollar_volume` drifts 2.5× over the window |
| QQQ / IWM / TLT / USO / GLD bars | Cross-asset returns and relative strength | as above | 30m (all), momentum (QQQ) | SPY day trader has none of them |
| Context block `context-block@2` (built from the point-in-time bars) | Stock/sector/market trend, breadth, flags, 7-vote regime | 2017 → | Arm X of every unit | Point-in-time sector by correlation; as of the prior session |
| Training regime panel (SIP + Yahoo 2015 warm-up) | Risk appetite, liquidity stress, credit (HYG/IEI), breadth, dispersion, SPY realized vol | 2016 → | Meta | Live panel's 3 volume z's mix IEX/SIP (checklist #44) |
| FRED Treasury rates | 2s10s, 3m10y, inversion, 10-year 5-day change | 2015 → | Meta | Yield levels excluded (they name the year) |
| Economic calendar (Fed FOMC list; BLS release dates) | Days to/since macro events, counts | 2015 → | Meta | Re-exported today as @5 (BLS dates) |
| Yahoo bulk earnings (report times) | ±3-day earnings flags | 2004 → | Meta | Survivor-shaped; day counts dropped as a leak (12-10) |
| Databento OPRA SPY options ladder | Options levels, walls, GEX | 2023-03 → | spy_levels only | Too short for the SPY day trader's 2020-2026 window |
| Schwab chains, IV surface | Dealer positioning | 2026-06 / 2026-09 → | none (Dealer Ranker is rule-based) | Forward collection |
| News (Google News RSS, Finnhub, yfinance, SEC, clinical trials, Alpaca) + FinBERT | Catalyst scores, tone | 1.60M of 1.62M records are 2026; SPY/QQQ 2026 only | none | Cannot train yet |
| Extended hours (SIP 1-min pre/post) | Premarket gap, range, VWAP, levels | 2016 → (collecting) | none yet | Optional SPY arm (above) |
| Fundamentals, futures, ES book, order flow | | 2026-12 → or failed as pickers | none | Forward recording |

## 6. Machine learning choices

**XGBoost for everything: yes.** The data is tabular, mixed-scale and noisy, with weak signal. Gradient-boosted
trees handle missing values, monotone transforms and interactions without scaling. The project's own comparisons
(family backtest: classifiers beat rankers in 92%/96% of matched policies; SPY competition) favoured it.

**Output type:**

| Output | Where it fits | Retrain choice |
|---|---|---|
| Binary probability | A clear event ("top 20% this month", "net > 0 after cost") | All cross-sectional units and SPY (b). Picking uses only the order of scores, so calibration matters only for sizing. |
| Multiclass (short / none / long) | One model for both sides | Replaced by two binary models (long, short): simpler, and each side gets its own trees and threshold. |
| Ranker (`rank:ndcg`) | Comparing names *at the same moment* | Kept only for SPY (a), as live. Ranking bars within one SPY day compares each bar with that day's later path, which is a look-ahead artifact (`research/spy_regime_replay_2026-11-29`). |
| Scaled output (predict the return) | Uses the size of the move | Raw-return regression is dominated by a few huge winners: in Stage 2, a top-3 selection's +3.5% mean came from the 1.3% of picks that more than doubled. The L2 label is the robust form: a vol-adjusted excess return turned into a top-20% flag. **Optional arm later:** regress on the within-hour *rank* of the vol-scaled excess return, which keeps magnitude without the outliers. |

**Labels and fuzzy features:**
- HTF's PIV label is a zone label (fuzzy by design): "inside a swing-low zone", not "this exact bar".
- SPY (a) grades positives 1-4 by the excursion that followed.
- Fuzzy *features* (30m `swing_setup_score_long/short`; the ATR-band rule for levels) help when they encode domain
  knowledge a tree cannot easily build from raw columns, such as the distance to the nearest of a set of levels
  in ATR units.
- Plain threshold-style memberships add little to trees, which already split continuous columns into ranges.

**Hyperparameters:** they do not drift by themselves. What changed is the data and the labels, so the old tuning
does not carry over.

| Unit | Settings | Trees | Where the tree count came from |
|---|---|---|---|
| SPY | lr 0.035, depth 5, subsample 0.85, colsample 0.85 | 181 / 272 | Old live models (pivot ranker on GA features) |
| 30m | lr 0.03, depth 6, min_child_weight 20, gamma 0.1, alpha 0.1 | 500 | Old 30m competition |
| Momentum/HTF | lr 0.04, depth 5, min_child_weight 50 | 400 | Stage 3 recipe, but Stage 3's early stopping chose 108-143 |
| Meta | lr 0.04, depth 4, min_child_weight 50 | 300 | |

With weak signal, the setting that matters most is the number of trees: too many and the model memorises noise.

**Recommendation:**
- Add **early stopping inside each fold**. Hold out the last ~15% of the fold's training sessions (embargoed),
  allow up to 1,000 trees, and stop after 60 rounds without improvement. The twin uses the model's tree count, so
  the twin is not handicapped.
- Keep the full random search **off** for this run. Twenty configurations per fold on a weak signal can fit noise
  of their own, and it multiplies the compute by ~20. Tune only the winning variants afterwards, nested inside
  the training folds as `common.nested_hp_search` already does.

## 7. Before the run

**Fix first (garbage in):**
1. **30m gap block:**
   - Use the previous *session's* close in `build_features.py`, and remove or fix `gap_fill_rate_*`.
   - Rebuild the 30m research matrix, then re-export the bundle (several hours, mostly the 8.9 GB export).
   - The same code feeds live 30m. 30m is exits-only until this retrain, so changing the live features with the
     retrained model is safe; the current live model was trained on the buggy values.
   - Drop `sector_id` and `market_cap_bucket`.
2. **Hygiene drop** (`04_hygiene_drop.py`; the lists are in `outputs/*_hygiene_drop.json`):
   - SPY 1,446 → 1,192; 30m 152 → 136; Meta 35 → 28; momentum/HTF 91 → 90.
   - It is a fixed rule set before training (constant, near-constant, exact duplicate), so it uses no label
     information.
3. **Early stopping per fold** (section 6) in `xsec._fit` and `spy.fit_ranker`.

**After the run, locally, no kit change:**

4. Meta vs momentum's own score on the same 16:00 rows (section 2).

**Optional / later:**

5. A SPY feature-reduction arm selected *inside* each fold (top-N by gain from the inner split). This replaces the
   GA step without leaking.
6. 30m as a 2-session head on the point-in-time 1h matrix.
7. The extended-hours arm for SPY.
8. The market-shock overlay, plus headline-event logging.
9. A SPY options arm on 2023-03 onward from the OPRA ladder.

### Applied 2026-12-14 (user: "please apply the 3 fixes")

Kit versions: `spy-daytrader-retrain@6`, `swing-30m-retrain@3`, `momentum-htf-1h-retrain@2`, `meta-ranker-retrain@6`.
All four bundles were re-exported. `spy_levels` is unchanged: its recipe is pre-registered, with fixed trees.

1. **30m gap block.**
   - `build_features._add_cat7_gap`: the session's first regular bar open vs the previous session's last
     *regular* close (bar start before 16:00 ET), the same value on every bar of the session. On AAPL/NVDA it matches
     the SIP daily gap with corr 0.99 and a median difference of 4 bp. It is blank on 0.07% of 09:30 bars, so the
     10:00 decisions now reach training.
   - `location_features`: the fill rate now counts *opening* gaps that trade back to the prior high/low.
   - `sector_id` / `market_cap_bucket` are dropped (`always_drop`).
   - Tests: `strategies/multi_ticker_swing/tests/test_gap_features_causal.py` (+3). All 156 tests in the 30m suite pass.
   - **Raw store caught up first:** 238 of the 1,152 training names had no 30m bars after 2026-04-14 or June. These
     are all tier-3 names, 40 v3-only names (NVDA, GOOGL, ADBE, BAC...) and 11 others; live refreshes only tiers 1-2.
     `scripts/repair_30m_swing_bars --apply --tickers <fixes/stale_30m_tickers.txt>` added 473k bars and refetched
     PPLT whole (its price basis changed). It dropped nothing and skipped 14 delisted names. Backup:
     `strategies/multi_ticker_swing/data/raw/_backup_30m_repair_20261215T034420Z`.
   - Matrix rebuilt to `Data/research/swing_30m_wide_20261214`; the 12-03 matrix is kept.
     - The matrix has 18.80M rows (was 16.80M), including 1.47M rows on the 09:30 bar (was 0).
     - 1,141 tickers in 2026 H2 (was 918).
     - Median absolute gap 0.73% (was 0.07%: bar to bar).
     - Bundle `swing-30m-retrain@3`: 18.08M rows, 1,151 tickers, long/short label rates 17.2% / 17.1%,
       context coverage 94.7%, rest-of-session leak screen max |rho| 0.03. The same feature code
     feeds live 30m from its next restart. Live exits are rule-based, so nothing changes in live trading until the
     retrained model is wired.
2. **Feature hygiene at export** (`common.feature_hygiene`, rule `feature-hygiene@1`).
   - Same rule as `04_hygiene_drop.py`, now measured on up to 200k rows from before each unit's `selection_end`.
     It never reads labels and never screens arm columns.
   - Each manifest's `features` lists the kept columns, and each drop is recorded under `hygiene`.
   - SPY 1,446 → 1,188. It agrees with the audit list on 250 of its 254 drops; the rest sit at the 0.99 border
     (e.g. `pct_from_recent_high` vs `dist_to_recent_high_24`, |rho| 0.985 on full data).
   - Momentum/HTF 91 → 90 (`dollar_vol_surge_20` = `rvol_20`).
   - Meta's own features 35 → 28. The calendar's "high-impact" counts equal the all-event counts, so every
     scheduled event is high-impact. The three credit z-scores are one series.
   - 30m 152 → 137: `sector_id` and `market_cap_bucket` (always_drop), plus 13 copies, e.g. `overnight_ret` = `gap_pct`,
     `log_ret_1` = `ret_1`, `bars_from_open` / `bars_to_close` = `session_frac`. The fixed `gap_fill_rate_*` is kept.
3. **Per-fold early stopping** (`common.EARLY_STOPPING`, `xsec.early_stopped_trees`, `spy.early_stopped_trees`).
   - Inner split: the last 15% of each fold's training sessions, embargoed by the fold's embargo.
   - Stopping metric: logloss (binary) or ndcg (SPY pivot ranker); stop after 60 rounds without gain; at most 1,000 trees.
   - Then refit on all the fold's training rows. The twin reuses the model's tree count. The final model uses the
     same procedure on every row.
   - Per-fold counts go into the checkpoints (`n_trees`) and `results.json` (`trees_by_fold`).
   - No production config carries `n_trees` any more (a test guards this). Smoke runs still force a count.
   - **Checked on real data.** A one-fold SPY smoke run on the real bundle passed: 1,188 features, leak screen
     clean, report, replay and final model written.
     - b_long stopped at 2 trees in fold 0 and 12 for the final model (inner logloss 0.690 vs 0.693 for a coin flip).
     - The metric diagnostic (`fixes/05_spy_stop_metric.py` / `.csv`) covered 8 selection-window folds, b_long/b_short,
       never the holdout. Mean test AUC: 0.5097 with logloss stopping, 0.5098 with AUC stopping, 0.5023 with a
       fixed 400 trees. Logloss stays (AUC's tree counts swing from 2 to 279).
     - On the IEX grid, label (b)'s fold test AUC is 0.49-0.53. That is what the SPY unit starts from; the SIP-feature
       grid (another session, spy@7) and the window-focused variant in ADVICE.md are the next levers.
   - Tests: retrain suite 39 → 47 (inner split, hygiene, the twin reusing the count, config guards); all 47 pass,
     as do the 156 in the 30m suite.

## Files

- `01_feature_quality.py` → `outputs/<unit>_features.csv` and `outputs/<unit>_summary.json`: per-feature blanks,
  distinct values, top-value share, nearest twin; label rates by year.
- `02_war_headline_days.py` → `outputs/war_headline_days.csv`.
- `03_example_rows.py` → `outputs/example_row_<unit>.csv`.
- `04_hygiene_drop.py` → `outputs/<unit>_hygiene_drop.json` (the audit's proposal; the applied rule now runs at
  export, see "Applied 2026-12-14").
- `ADVICE.md`: advisory review of each hypothesis (the IC each unit needs to pay its costs, mechanisms, execution,
  economics, what to add, a proposed ship rule).
- `fixes/`: the stale-name list, and the rebuild and export logs of 2026-12-14.

## Sources

Event dates and timing for section 4. The SPY numbers are our own Alpaca SIP daily bars.

- Fortune / Associated Press, "Wall Street wavers on Middle East missile news", 2024-10-01:
  https://fortune.com/2024/10/01/stock-market-today-dow-sp500-nasdaq-3/
- Kitco (Reuters wire), "Indexes end down as Iran launches missiles at Israel; defense shares rise", 2024-10-01:
  https://www.kitco.com/news/off-the-wire/2024-10-01/indexes-end-down-iran-launches-missiles-israel-defense-shares-rise
- Fortune, "Markets edge higher Monday after Iran fires missiles at U.S. base in Qatar", 2025-06-23:
  https://fortune.com/2025/06/23/markets-edge-higher-monday-after-iran-fires-missiles-at-u-s-base-in-qatar/
- ABC7 / Associated Press, "Stocks rise and oil tumbles as Wall Street hopes for a limited retaliation after US
  strikes on Iran", 2025-06-23:
  https://abc7.com/post/oil-flip-flops-shares-are-mixed-us-strikes-iranian-nuclear-sites/16824897/
- Al Jazeera, "US stocks end sharply higher; Nasdaq gains 3 percent", 2022-02-24:
  https://www.aljazeera.com/economy/2022/2/24/us-stocks-end-sharply-higher-nasdaq-gains-3
- Kiplinger, "Stock Market Today: Russian Invasion Sparks Roller-Coaster Day for Stocks", 2022-02-24:
  https://kiplinger.com/investing/stocks/604279/stock-market-today-022422-russian-invasion-sparks-roller-coaster
- Fortune / Associated Press, "Oil prices jump and Dow plummets 1.8% after Israel's attack on Iran stokes fears of
  wider war", 2025-06-13: https://fortune.com/2025/06/13/oil-prices-dow-stock-market/
- CBS News, market report 2025-06-13 (title not checked):
  https://www.cbsnews.com/news/stocks-down-israel-attack-on-iran-6-13-2025
- CNBC, market report 2020-01-03 (title not checked):
  https://www.cnbc.com/2020/01/03/what-happened-to-stock-market-friday-us-iran-tensions-hit-stocks.html
- CBS News, "Stocks slump after Soleimani assassination", 2020-01-03:
  https://www.cbsnews.com/news/us-stock-market-drops-friday-following-soleimani-assassination
- Data/API: Alpaca Market Data (SIP daily bars `Data/research/bars_1d_sip_adj/SPY.parquet`; the kit bundles'
  IEX/SIP minute, 30m, 1h and daily bars); internal news archive
  `signals/meta_context/data/processed/news_catalyst_per_record.parquet` (sources listed in section 5).
- The headline wording above comes from the search-result titles; the article bodies were not read in full.
