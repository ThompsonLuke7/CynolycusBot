# Retrain review: the 2026-12-21 Colab run, live vs retrained, and what it means for the global policies

Written for the owner, 2026-12-22. Covers every unit of the one-shot retrain kit (`Data/retrain_kit/cynolycus_retrain/`):
SPY day trader, 30m swing, momentum + HTF (1h clock), Meta ranker, SPY levels. Nothing here is deployed or wired.

Verdict words: **Works** / **Doesn't work** / **Can't tell yet**. "Holdout" = the last fold(s) of each unit, never used
for any choice: 2025-07-01..2026-05-15 for momentum/HTF/Meta, 2026-01-01..2026-10-01 for SPY and the 30m swing.
The October-November 2026 window and the momentum/HTF test (from 2026-05-15) stay sealed.

## Bottom line

1. **No retrained model passes the ship rule** ([ADVICE.md section 5](../retrain_audit_2026-12-14/ADVICE.md); proposed
   before the run, never formally adopted, applied here exactly as written). Nothing should replace a live model.
2. **Model vs model, same rows** (momentum, HTF; holdout):
   - The new momentum model ranks names much better than today's live momentum model. IC +0.067 higher, 95% CI
     +0.045..+0.087.
   - But it ranks **no better than plain 12-1 momentum**: IC −0.011 vs 12-1, CI −0.044..+0.022.
   - On P&L, live, new and 12-1 cannot be told apart in a 10-month holdout.
   - HTF: the live model's replay did better than the new one (−30 bp/day, CI −64..+3).
3. **The momentum and Meta skill is a regime bet.** Their IC is strongly positive in 2020 and 2024-26, when momentum
   paid, and negative in 2019 and 2021-23. It is not a stable edge, which is the same finding as Stage 3.
4. **The Colab charts were bugged**, exactly as you suspected (section 5). Both bugs are fixed in the shared report code,
   and corrected charts are in `outputs/charts/`.
5. **Global policies: yes, several were fit to the old models.**
   - The live Meta quality floor (0.4) would block the new Meta model completely: in most folds no name reaches 0.4.
   - The shared exit engine (stop 39%, take-profit 30%/16%, 53-bar horizon) was chosen on the old models' streams.
   - Section 6 has the full inventory and a protocol for comparing system to system. That comparison only matters once
     a model passes the model-to-model gate, and none did this round.

## 1. What was imported

All five tars passed `import_results` with config hashes equal to the repo's unit configs. None was a smoke run, and
every leak screen found 0 leaks. Results are in `Data/research/retrain_results/<unit>/<stamp>/`.

| Unit | Config | Rows | Run time | Variants |
|---|---|---|---|---|
| spy_daytrader | spy-daytrader-retrain@8 (bc644f1f) | 929,449 minute decisions, 1,196 features | 5.4 h | a (pivot) / b (post-entry) x long/short x base/X |
| swing_30m | swing-30m-retrain@5 (3ec4b11b) | 20.3 M, 135 features, 1,152 names | 8.5 h | long/short x base/X |
| momentum_htf_1h | momentum-htf-1h-retrain@3 (66da001d) | 24.6 M, 90 features, 5,110 PIT securities | 6.3 h | momentum_L2_20, htf_PIV x base/X |
| meta_ranker | meta-ranker-retrain@7 (c712241f) | 2.57 M, 31 features, 4,639 PIT securities | 0.4 h | L2_20 (quality), L1_20 (upside) x base/X |
| spy_levels | spy-levels@2 (43377ae7) | 66,755 level touches, 764 sessions | not recorded | pre-registered |

The importer also wrote `meta_ranker/<stamp>/quality_preflight.json`. Its warning is the Meta floor problem in section 6.

## 2. Verdict per model

IC is the rank correlation between score and outcome among all names at the same decision time (0 = no skill). The
**bar** is 2 x the IC needed just to pay costs (ADVICE section 1). The **twin** is the same recipe trained on shuffled
labels: a model that cannot beat it learned nothing. Replay is each unit's own top-k slot policy, net of costs and
marked daily. Script: [`01_scorecard.py`](01_scorecard.py) -> `outputs/scorecard.csv`.

| Model | Holdout IC (95% CI) | Twin IC | Bar | Selection folds with IC > 0 | Holdout replay Sharpe: model / twin / 12-1 | Verdict |
|---|---|---|---|---|---|---|
| momentum L2_20 | **+0.048** (+0.026..+0.072) | −0.000 | 0.012 | 3 of 6 | 1.51 / −2.40 / 1.14 | **Can't tell yet** (regime bet; equals 12-1) |
| momentum L2_20 + X | +0.043 (+0.012..+0.076) | −0.009 | 0.012 | 2 of 6 | 1.21 / −0.75 / 1.14 | Doesn't work (X fails its keep rule) |
| HTF PIV | −0.009 (−0.024..+0.005) | −0.010 | 0.016 | 5 of 6 | 0.62 / −0.38 / 0.98 | **Doesn't work** as a ranker; top-10 tail Can't tell |
| HTF PIV + X | −0.010 | −0.009 | 0.016 | 5 of 6 | 0.23 / −1.25 / 0.98 | Doesn't work |
| Meta L2_20 (quality) | +0.047 (+0.022..+0.076) | +0.004 | 0.012 | 1 of 5 | 1.50 / 0.92 / 1.28 | **Doesn't work** (regime; 4 of 5 selection folds negative) |
| Meta L2_20 + X | +0.040 | +0.003 | 0.012 | 0 of 5 | 1.65 / 0.53 / 1.28 | Doesn't work |
| Meta L1_20 (upside) | +0.20 vs best price | +0.02 | 0.012 | 5 of 5 | −1.29 / −2.28 / 1.28 | **Doesn't work** (−3.4% per trade) |
| 30m long | +0.004 (−0.005..+0.012) | −0.000 | 0.016 | 8 of 8 (decaying) | −0.23 / 0.67 / – | **Doesn't work** |
| 30m short | +0.002 (−0.007..+0.011) | −0.003 | 0.016 | 7 of 8 | −2.82 / −1.40 / – | **Doesn't work** |
| SPY a (pivot) long/short | AUC 0.86 / 0.84 (mechanical) | 0.49 / 0.53 | – | – | net bp/trade: long −0.3..−1.3, short −2.4..−4.0 | **Doesn't work** |
| SPY b (post-entry) long/short | AUC 0.512 / 0.528 | 0.509 / 0.531 | – | – | net bp/trade: long −7.5..+0.8 (twin +0.3..+6.1), short −4.3..−7.4 | **Doesn't work** |
| SPY levels | AUC 0.585 vs fake-level model 0.578 | 0.540 | – | – | real − fake +$0.026/sh (−0.073..+0.126) | **Doesn't work** (pre-registered) |

In plain words:

- **SPY day trader.** Figures are net of the 2 bp cost, across both cadences (every minute, every 10 minutes), both
  thresholds (the live percentile and the best one found in selection), and base and X:
  - Shorts and label (a) lose everywhere: a-long −0.3 to −1.3 bp per trade in the holdout, a-short −2.4 to −4.0,
    b-short −4.3 to −7.4.
  - The b-long cells made +0.1 to +2.5 bp per trade in 2022-25, but the shuffled-label twin made the same
    (+0.4 to +2.6). That is SPY's upward drift, not skill.
  - In the 2026 holdout b-long lost (−7.5 to +0.8; one X cell positive) while its twin made +0.3 to +6.1.
  - Label (b), "does this trade net more than 2 bp in 40 minutes", is no better than its twin (AUC 0.51-0.53). Early
    stopping kept only 1-62 trees per fold, so the model found nothing to learn.
  - Label (a)'s high AUC is mechanical: a random walk scores 0.91 on it.
  - The old recipe also lost −1.34 bp per trade in its walk-forward replay
    (`research/spy_regime_replay_2026-11-29`). Old and new both lose.
- **30m swing.** The long side's IC fell every year: +0.011, +0.010, +0.006, +0.012, +0.002, +0.009, +0.003, +0.002
  by half-year fold, and +0.004 in the holdout.
  - It never reached the 0.016 bar. The score barely sorts: the *bottom* decile was the best decile in both windows,
    and in the holdout the top decile was the worst.
  - Shorts lose 0.4-0.9% per trade. The module's exits-only freeze stays.
- **Momentum L2_20.** In the holdout the score ranks well: monotone deciles, and the top decile beat the average by
  +2.1% per 20 sessions. It also beats its twin by +77 bp/day (CI +43..+111).
  - But its IC by year is −0.023, +0.023, −0.013, −0.024, −0.009, +0.019, +0.023 and +0.042 for 2019-2026.
  - In the selection window (2019-07..2025-06) its deciles were nearly flat (top decile about +0.1% over average),
    and its replay (Sharpe 0.28) trailed plain 12-1 momentum (0.39). In the holdout it equals 12-1 (+2 bp/day,
    CI −36..+41).
  - It behaves like a momentum-factor bet: it pays when momentum pays and loses when momentum reverses
    ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002)).
  - Early stopping kept 12-164 trees in the selection folds, with inner logloss at the base rate. The 20-session
    vol-neutral label is mostly noise for these features.
- **HTF.** As a ranker it fails: the holdout IC is negative (2026 alone −0.018, CI −0.029..−0.007) and the holdout
  deciles are inverted. Its top-10 replay still beat the twin in both windows. The holdout gap is +10 bp/day,
  CI −14..+37: Can't tell yet whether the top tail is real or a volatility/beta tilt.
- **Meta.** L2_20 has momentum's pattern but worse: IC negative in 2020-2023, positive 2024-26.
  - L1_20 ("best price within 20 sessions") reaches IC 0.20 because volatile names have bigger best prices.
  - With a fixed 20-session exit, L1 loses 3.4% per trade, as ADVICE warned
    ([Bali, Cakici & Whitelaw 2011](https://doi.org/10.1016/j.jfineco.2010.08.014)).
- **Arm X (shared context block).** The kit computes its pre-set keep rule only for SPY, where all four X arms fail.
  [`04_arm_x_keep.py`](04_arm_x_keep.py) applies the same rule (selection window: X − base IC CI clear of 0, X beats
  its twin, X better in at least 2/3 of years) to the other units:
  - momentum, HTF, Meta L2 and both 30m sides fail. HTF X gains only +0.0005 IC (CI −0.0002..+0.0013, 4 of 7 years).
  - Meta L1 X passes: it ranks "best price" better (IC +0.026, CI +0.020..+0.031, 5 of 6 years). But L1 cannot be
    traded, and its X version lost 11.6% per trade in the holdout replay.
  - Do not adopt X anywhere.

**What could still be detected.** A 10.5-month holdout resolves only large P&L gaps:
- **Momentum vs 12-1:** on the same rows (section 3) the new model leads by +18 bp/day with a ±35 bp/day CI.
  Confirming a gap that size needs about 4x the data, roughly 3 more years. On all rows at 16:00 the gap is
  +2 bp/day (±39), too small to ever confirm.
- **HTF tail vs twin:** +10 bp/day (±26) needs about 6x the data.
- **IC is far more sensitive** (CI ±0.02-0.03), and on IC the new momentum score is not better than plain 12-1.
  So: Can't tell yet on P&L, Doesn't beat 12-1 on ranking.

## 3. Model vs model: today's live models against the retrained ones (same rows)

Script: [`03_live_vs_new.py`](03_live_vs_new.py) -> `outputs/live_vs_new_momentum_htf.csv`. Survivor check:
[`03b_survivor_check.py`](03b_survivor_check.py).

How it works:
- **Live models:**
  - momentum `strategies/momentum_expansion/models/expansion_v1/expansion_xgb.json`
  - HTF `strategies/multi_ticker_swing_htf/models/htf_swing_xgb.json`
  - Both were fit 2026-06-15 on the first 80% of days of 2020-09..2026-05. The holdout below sits in the 20% they used
    to pick their tree count, so it is close to, but not fully, out of sample for them.
- **Scoring:** each live model is scored on its own training matrix (old 4H bars, its own feature code), so no feature
  is rebuilt.
- **Join:** the old 10:00-14:00 ET bar is matched to the new 14:00 decision, and the old 14:00 bar to the new 16:00
  decision (which fills at the next open). No look-ahead.
- **Comparison:** same outcome, same top-10 replay, same 20 bp cost.
- **Rows:** the old matrices hold only today's ~1,080 names, so the matched rows (51% of the new rows; 1,002 names
  for momentum, 1,007 for HTF; 433-434 decisions) are survivors.
  - That does not change the new model's IC (+0.0485 on all point-in-time rows and on survivors alike).
  - It does inflate returns: the all-names average is +2.03% per 20 sessions on survivors vs +1.27% on all rows.
  - Read the dollar figures below as optimistic for every column alike.

| Holdout, 14:00 + 16:00 decisions | IC vs own label | Trades | Mean net/trade | Total | Daily Sharpe | Max DD |
|---|---|---|---|---|---|---|
| **momentum** live (today) | −0.018 | 101 | +8.1% | +103% | 1.57 | −47% |
| momentum new | +0.049 | 101 | +11.8% | +184% | 2.84 | −19% |
| momentum new twin | −0.003 | 101 | +3.0% | +33% | 1.24 | −15% |
| momentum plain 12-1 | +0.060 | 101 | +7.1% | +79% | 1.38 | −40% |
| **HTF** live (today) | −0.018 | 211 | +4.0% | +98% | 1.69 | −36% |
| HTF new | −0.008 | 211 | +1.0% | +13% | 0.64 | −26% |
| HTF new twin | −0.010 | 211 | +1.1% | +15% | 0.65 | −29% |
| HTF plain 12-1 | +0.049 | 211 | +4.0% | +91% | 1.50 | −44% |

Daily replay gaps (bp/day, 95% week-block CI):

| Gap | Momentum | HTF |
|---|---|---|
| new − live | +11.0 (−33..+54) | −30.0 (−64..+3) |
| new − 12-1 | +17.6 (−18..+52) | −30.3 (−75..+14) |
| live − 12-1 | +6.6 (−29..+44) | −0.3 (−37..+36) |

IC gaps:
- momentum: new − live +0.067 (+0.045..+0.087); new − 12-1 −0.011 (−0.044..+0.022); live − 12-1 −0.078 (−0.114..−0.041).
- HTF: new − 12-1 −0.057 (−0.095..−0.019).

The two models pick very different names: their top-10 lists overlap 17% (momentum) and 5% (HTF), and their score
rank correlations are 0.25 and 0.12. The new momentum X arm on the same rows has IC +0.044 but loses 0.3% per trade
(Sharpe −0.07), so the context block does not help here either.

The live models' negative IC is measured on the *new* label (L2_20 / L2_10), which they were not trained on. Their
own target was a peak-return label. P&L is the fair yardstick, and on P&L the honest summary is: **new ≈ live ≈ plain
12-1 momentum in this holdout.** The holdout was a strong momentum market (2025-07..2026-05), so anything with a
momentum tilt looked good.

Not compared on the same rows, and why:
- **Meta.** Live Meta stacks the old momentum/HTF scores. Its matrix history only starts 2025-11-17 and carries the
  earnings-count leak fixed later (meta@3). A fair comparison needs that matrix rebuilt.
- **30m.** The live ranker (`oof_ranker_20260618`, 192 features) was refit on all data through June 2026, so the new
  holdout is mostly in-sample for it.
- **SPY.** The live models' only honest number is the walk-forward −1.34 bp/trade above.

## 4. Charts (corrected)

Script: [`02_charts.py`](02_charts.py) -> `outputs/charts/` (index in `outputs/charts_index.json`). Examples are drawn at
random with a fixed seed, never picked on outcome: 2 holdout trades, 1 selection trade and 1 holdout window per model.

- `summary_<model>.png`, one per model:
  1. Outcome by score decile: does a higher score mean a better trade? Selection vs holdout, with the twin.
  2. IC by year with CIs, the twin, and the 2 x cost bar.
  3. Growth of $1 for the top-k replay vs the twin vs plain 12-1 momentum, holdout shaded.
- `example_<model>_<i>.png`, four per model, each with these layers:
  - real candles: 1h session bars; daily bars for Meta; 30m SIP bars for the 30m swing
  - the replay's actual trades on that name (entry -> X exit, net after cost)
  - decisions where the name was in the model's top k
  - rows whose realized outcome ranked in the top 20% of names
  - the name's score percentile among all names, model vs twin
- `spy_<variant>_<i>.png`: random holdout sessions on minute candles. The signal is the live rule: score at or above
  the 85th percentile of the previous 60 sessions.

What to look at first:
- [summary_momentum_L2_20.png](outputs/charts/summary_momentum_L2_20.png): the IC sign flips year to year, and the
  replay tracks 12-1 in the holdout.
- [summary_htf_PIV.png](outputs/charts/summary_htf_PIV.png): inverted holdout deciles.
- [summary_meta_L1_20.png](outputs/charts/summary_meta_L1_20.png): the upside label ranks "best price" well
  (IC 0.07-0.23 every year), yet its top decile lost about 1.1% vs the average in the selection window, and the
  replay lost 99.7% there.
- [summary_long.png](outputs/charts/summary_long.png): 30m IC decaying toward zero.
- [spy_b_long_0.png](outputs/charts/spy_b_long_0.png): on 2026-08-27 the signals bunch up just after the midday
  run-up, near the high, and the score moves in steps. This is typical of a model with a handful of trees chasing
  recent drift.
- [example_momentum_L2_20_0.png](outputs/charts/example_momentum_L2_20_0.png): a random holdout trade (UAMY +7.3%
  over 20 sessions), drawn with real 1h candles.

## 5. The Colab chart bug (fixed)

- **Multi-ticker charts had no candles.** `strategies/model_training/retrain/xsec.py` builds the chart's price frame
  as open = high = low = close = the decision price, because the Colab bundles carry only closes. Zero-height candles
  draw nothing, so only the label triangles showed. The Meta score line was also flat at ~0.200 because that model
  learned almost nothing (1-77 trees per fold), not because of plotting.
- **SPY time labels were piled at the left edge.** Ticks went only at session starts, and a one-session window has
  two.
- **Fix** (`strategies/model_training/training_report.py`, both with tests):
  - a bundle without bar ranges now draws the price as a line with visible markers;
  - windows of 3 sessions or fewer get hourly ticks.
- The kit is not rebuilt. Real candles for the multi-ticker units would need bars in the bundle (not done; the local
  charts here use the repo's bar stores).

## 6. Model vs model, or system vs system? The global policies

They answer different questions, and both are needed, in order:

1. **Model vs model** (sections 2-3): same rows, same outcome, same plain top-k replay, same costs. It isolates the
   score. It is the gate: a model that cannot beat its twin and the named baseline here will not be rescued by
   policies, because any throttle "wins" when the edge is negative (account post-mortem 2026-11-03: overlays behaved
   like random refusal).
2. **System vs system**: the whole live stack, scores plus every policy that acts on them. This matters because some
   policies were fit to the old models' outputs. Moving a new model into an old policy tests the policy's fit as much
   as the model.

### Which global policies depend on the old models

| Policy | Where | Fit to old-model output? | What happens with a new model | Action when a model passes |
|---|---|---|---|---|
| Meta quality floor: s_quality >= **0.4** | `signals/meta_context/meta_ranker/live_runner.py`, `nervous_system_adapter.py` | **Yes**: an absolute probability from the old quality model | New L2_20 scores: median 0.20, p99 0.20-0.28. In 5 of 6 folds **no** name passes on any date; the sixth has 8 rows on 6 dates (`quality_preflight.json`; the X arm: 4 of 6 folds empty). Meta would almost never enter. | Replace with a rank/percentile rule, or re-derive the floor on the new selection-window scores |
| Exit engine `ExecPolicy`: stop 39%, take-profit 30% selling 16%, horizon 53 bars, no trail; options use a 1.5 x ATR underlying stop | `core/live_4h_exec.py`, shared by Meta/Momentum/HTF/Dealer | **Yes**: chosen 2026-07-18 on the old Momentum/HTF/Meta top-10 streams (`research/capstone/exit_policy_cross_module.csv`), shares-only, with HTF's off-population OOF and Meta's leaky earnings fields | The new models were judged on a plain fixed hold (20 or 10 sessions). Their live P&L under this engine is untested. | Re-select on the new model's selection-window stream, freeze, then judge on the holdout |
| Horizon in runs, not sessions | `ExecPolicy.horizon_bars` (calendar mode exists since 12-10; Dealer uses it) | Partly: 4H modules run 1.35-1.69 runs per session, not 2 | A 53-run horizon ≠ the new labels' 20 / 10 sessions | Set the session horizon to the label horizon |
| 30m entry threshold: calibrated probability >= 0.60 / 0.70 per name | `strategies/multi_ticker_swing/live/universe.py`, `ranker_scanner.py` | **Yes**: old classifier calibration | The new unit is a top-5 ranker with a different base rate | Use top-k / percentile, as the replay does |
| SPY: long percentile >= 0.85, short >= 0.906; meta min-probs 0.50 / 0.65 / 0.75 | score -> percentile calibrator in `strategies/spy_intraday/Models/competition_ranker.py` (fit on the old model's calibration split); min-probs in `strategies/spy_intraday/Policy/order_policy.py` | Percentile cut-offs are scale-free once the calibrator is refit; the min-probs were fit to the old meta model | Moot: SPY doesn't work | – |
| HTF rank floor 0.85 + liquidity floor 0.6 | `strategies/multi_ticker_swing_htf/live/runner.py` | Rank is scale-free; the liquidity floor shrinks the universe vs the replay | Different universe from the one judged | Replay with the floor included |
| Option routing | `core/live_4h_exec.py` routing, `core/option_liquidity.py` | Not fit to scores, but the new models were judged on **shares** at 10-20 bp | Options cost ~35% round trip on our names (ADVICE section 3) | Route to shares until an option edge is shown |
| Sizing: $5,000 per entry ($1,875 for Meta) | `ExecPolicy.target_notional`, Meta `--target-notional` | No (equal weight, matching the replay) | – | Keep |
| Risk limits: position/sector/theme notional caps, $5 M min liquidity, daily loss, gross caps | `core/nervous_system/config/policy.py`, `Data/runtime/trading_controls.json` | No (risk, not edge) | – | Keep; the 30m freeze stays |
| Regime gates and freezes | regime votes, readiness | Not fit to a model; the post-mortem found them no better than random refusal | – | Any gate must beat a random-refusal placebo |

### Protocol for a system-to-system comparison (run only for a model that passed the gate)

1. **Re-fit only the policies that consume model output** (score floors, exit shape, horizon), on the new model's
   **selection-window** stream, then freeze them. Risk limits stay as they are.
2. **Run a 2x2 on the holdout** at the live cadence, with live sizing, costs and fills:

   | | Current policies | Re-fit policies |
   |---|---|---|
   | Old model | today's live stack | (attribution only) |
   | New model | new model in old policies | **candidate stack** |

   The diagonal answers "is the new system better"; the off-diagonal cells say whether the gain came from the model or
   from the policy.
3. **Run a placebo for every gate:** refuse the same number of entries at random. A gate that doesn't beat that adds
   nothing.
4. **Mind which windows are already seen.** The 2025-07+ window was the test window of the July exit-policy search,
   and it is this retrain's holdout. Policy choices must come from the selection window only. The momentum/HTF sealed
   test (2026-05-15+, sealed until ~2027-06) is used once, at the very end, for the whole candidate stack.
5. **Then paper trade**, with the decision archive logging each policy's veto so live can be compared to the replay.

The old stack already has a system-level number: the paper account post-mortem (2026-11-03), where every module lost
money. The new stack has none.

## 7. Next steps (roadmap: retraining plan)

1. **Wire nothing.** Live modules stay as they are, and the 30m exits-only freeze stays.
2. **Momentum / Meta.** The incumbent to beat is plain 12-1 momentum, which the model only matches.
   - Next variant (ADVICE section 6, item 1): add the 6-1 / 12-1 returns and the frog-in-the-pan score
     ([Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x) for 12-1).
   - Judge it on the IC gap **over** 12-1 and on replay vs 12-1. Needs a 1h matrix rebuild.
3. **HTF.** Test it as entry timing inside momentum's / 12-1's top quintile, which needs only the two OOF files
   (ADVICE section 2). That is the claim it actually makes.
4. **SPY and the 30m swing.** Price/volume features predicting the next 40 minutes or 2 sessions do not work on this
   data, with labels (a) and (b), base and context arms. The next tests are pre-registered hypotheses, not another
   ML grid:
   - SPY: first-30-minute + overnight return -> last 30 minutes;
   - 30m: same-half-hour seasonality, and reversal by market-volatility bucket.
5. **If Meta is retrained again**, replace the absolute 0.4 quality floor with a percentile rule in the same change.

## Files

- `common.py`: paths, loaders, per-decision IC, week-block bootstrap.
- `01_scorecard.py`: ship-rule scorecard; 12-1 baseline; daily replay series (`outputs/daily_*.parquet`).
- `02_charts.py`: corrected charts (`--only short spy` re-renders a subset and merges the index).
- `03_live_vs_new.py`, `03b_survivor_check.py`: live vs new on the same rows.
- `04_arm_x_keep.py`: applies the pre-set arm-X keep rule to the cross-sectional units (the kit computes it only for
  SPY).
- `outputs/`: `scorecard.csv`, `live_vs_new_momentum_htf.csv`, `survivor_check.csv`, `arm_x_keep.csv`, `charts/`,
  `charts_index.json`.

Re-run any script with `.venv/bin/python -I research/retrain_review_2026-12-21/<script>.py`. Each reads only the
imported results and local bar stores.

## Sources

- N. Jegadeesh & S. Titman, "Returns to Buying Winners and Selling Losers: Implications for Stock Market
  Efficiency," *Journal of Finance* 48(1): 65-91 (1993),
  DOI [10.1111/j.1540-6261.1993.tb04702.x](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x): definition of the
  12-1 momentum baseline.
- K. Daniel & T. J. Moskowitz, "Momentum crashes," *Journal of Financial Economics* 122(2): 221-247 (2016),
  DOI [10.1016/j.jfineco.2015.12.002](https://doi.org/10.1016/j.jfineco.2015.12.002): momentum pays in trends and
  crashes in rebounds.
- T. G. Bali, N. Cakici & R. F. Whitelaw, "Maxing out: Stocks as lotteries and the cross-section of expected returns,"
  *Journal of Financial Economics* 99(2): 427-446 (2011),
  DOI [10.1016/j.jfineco.2010.08.014](https://doi.org/10.1016/j.jfineco.2010.08.014): why the upside label picks
  losers.
- Cost hurdles, the ship rule and the other cited methods:
  [retrain audit ADVICE.md](../retrain_audit_2026-12-14/ADVICE.md) and its Sources section.
- Data, all local:
  - the imported Colab results (`Data/research/retrain_results/*/2026122*`);
  - 1h session bars `strategies/momentum_expansion/data/work_1h_clock/bars_1h` (from Alpaca SIP, split-adjusted);
  - 30m SIP bars `Data/research/bars_30m_sip_split`;
  - SPY minutes from the kit bundle;
  - the live models' training matrices `strategies/*/data/processed/training_matrix_4h.parquet`.
