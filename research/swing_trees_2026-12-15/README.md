# Can the swing models find a rally early and keep the gain?

December 15, 2026 · [Frozen plan](PLAN.md) · [Methods and reproduction](METHODS.md) · [Results](results/) · [Earlier linear study](../swing_alignment_2026-12-15/README.md) · [Seven original cases](../swing_capture_2026-12-15/README.md)

**Keep broad training and two independent base models, Momentum and HTF. Give the liquid 250 a parallel paper comparison. Keep Meta as a research challenger.** The largest practical issues are extreme downside in the names selected for upside, losing early alerts as the list narrows, a score threshold incompatible with the new Meta task, and missing evidence on rapid option stops. The evidence does not justify a new production policy.

I ran **94 XGBoost fits** including 26 shuffled controls using the repository’s retraining code. These are new 16:00 ET fits on the 3,501,000 closing rows of the available @2/@6 kits. The complete hourly notebook results were unavailable. The newer @3/@7 identity-sector changes affect the optional context arm. I froze the available versions and tested business identity separately. This is neither an all-hour refit nor a comparison against the installed models. No model, order, trading limit or live code was changed.

Throughout, **earlier / later** means 1,226 annual walk-forward decision dates from July 2020 to May 2025 / 197 internal replication dates from July 2025 to April 16, 2026. Outcomes end June 30, 2025 / May 14, 2026. The later period has been seen before and has roughly five 40-date blocks. Stage 3 remained sealed. Recent paper records provide separate operational evidence.

Every model competes for ten equal slots, next regular open through the twentieth close, with 20 bp round-trip stock costs. A hit means a close at least 20% above entry during the hold. Net means the average return per allocated slot, with overlapping start dates. An early loss means a close down 5% before one up 10%. These events can overlap. All comparisons in percentage points (pp) below use paired date blocks unless indicated. MDE is the approximate minimum detectable effect at 80% power. Wide intervals leave room for real benefits and harms. Results from many exploratory comparisons are unadjusted.

## 1. Which label should own a decision?

**Yes for Meta quality.** [Exact row checks](results/verify.txt) on 2,569,500 overlapping security-times matched the targets, entries, returns and missing patterns across the kits. Momentum and Meta quality both use `y_L2_20`, the top fifth of 20-session SPY-excess closing returns within a volatility decile. Meta adds out-of-fold ranks and context. Meta upside uses `y_L1_20`, the best intraday excursion relative to volatility peers. The two labels disagree on 250,831 of 2,536,304 jointly valid rows. HTF independently estimates a four-hour pivot zone, evaluated primarily over ten sessions. See [target construction](../../strategies/momentum_expansion/ablation/stage2_labels.py) and the [Dec 14 decision rule](../retrain_audit_2026-12-14/README.md).

| Ten slots on the same dates | Net earlier / later | Hit +20% earlier / later | Early loss earlier / later |
|---|---:|---:|---:|
| Momentum | +0.24% / +7.42% | 22.8% / 29.3% | 57.3% / 48.5% |
| HTF pivot | +0.68% / +1.73% | 9.1% / 9.1% | 45.6% / 40.7% |
| Meta quality | −0.51% / +3.72% | 13.4% / 14.5% | 49.3% / 47.5% |
| Meta upside | −7.19% / −9.29% | 31.2% / 29.4% | 65.7% / 69.6% |
| Meta mean percentile | −1.64% / +4.32% | 21.6% / 22.1% | 55.2% / 49.9% |
| HTF ranks Momentum's top 250 | +0.60% / +1.94% | 12.7% / 15.5% | 51.1% / 47.6% |
| Equal Momentum and HTF ranks | +0.51% / +3.31% | 16.4% / 20.0% | 53.8% / 47.9% |
| Five Momentum plus five other HTF | +0.65% / +5.14% | 17.3% / 19.8% | 51.6% / 45.1% |

[Full comparison and annual differences](results/judge.txt) · [Meta combination and paths](results/combination.txt)

* **Incremental ranking.** Daily rank correlation with future returns was −0.0050 / +0.0363 for Momentum and −0.0161 / +0.0310 for Meta quality. Meta won two of five earlier years. Its differences were −0.0111 / −0.0053, MDE 0.0179 / 0.0193. Its net differences were −0.75 / −3.70 pp, MDE 2.98 / 6.57. Meta failed its burden of proof. Shared targets alone would not settle this. Repeat on the full hourly models before retiring any installed component.
* **Score compatibility.** Applying [Meta's default eligibility rules](../../signals/meta_context/meta_ranker/live_runner.py#L506) to refit scores produced 12,076 / 1,957 slots before raw quality. Only **47 / 0** survived 0.40. The maximum later quality score across all names was 0.3823. Even perfect liquidity would not rescue a single later entry. This is a model-swap test. The existing paper model has a different score scale. Require a versioned score-distribution and coverage check before importing a model. Use inner folds to compare calibrated thresholds against plain ranks.
* **The upside trap.** Median daily ATR was 19.2% / 29.4% of price for upside picks versus 6.2% / 5.0% for Momentum. Of the upside picks hitting +20%, 1,113 of 3,829 / 152 of 579 ended flat or negative after costs. Upside trailed Momentum by 7.43 pp [4.28, 10.65] / 16.71 pp [8.20, 24.90]. Restricting upside to the liquid 250 improved it by 7.33 / 13.44 pp, yet returned just +0.14% / +4.15%. Audit extreme ATR and corporate actions before trusting that tail. Test upside as an alert alongside a separately estimated adverse excursion and expected net payoff.
* **Independent roles.** HTF at ten sessions earned +0.52% / +0.83%, beating its shuffled twin by 0.91 / 0.87 pp, MDE 0.60 / 1.65. The five-plus-five split changed 20-session net versus Momentum by +0.41 / −2.28 pp, MDE 1.08 / 2.74. Test separate native horizons with common risk limits. The data do not establish a universal capital split.

## 2. Did retraining fix the highest ranks?

[Re-running the earlier linear baseline](results/baseline.txt) on the same dates, Momentum trees improved +20% hits by 8.20 / 12.74 pp. Net improved 0.92 pp [−0.73, 2.64], MDE 2.42 / 6.96 pp [4.21, 10.65], MDE 4.79. Earlier early losses rose 4.10 pp. The top ten beat ranks 11–60 by just 0.035 pp [−1.248, 1.397], MDE 1.90 / 2.75 pp [0.29, 5.53], MDE 3.84. **The earlier linear inversion did not reliably carry over.** Momentum beat its shuffled twin in all five earlier years. Against a [simple prior-month-skipping trend](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html) the net differences were −0.35 / +1.61 pp, MDE 3.54 / 9.74. Repeat with risk-matched trend and volatility peers.

**Capital changes the interpretation.** Only 45.4% / 55.8% of Momentum slots were profitable and 42.2% / 51.5% beat gross SPY. Doubling costs left +0.04% / +7.22%. [Removing the five best contributors](results/context.txt) to cash after the fact left −0.35% / +4.17%. CIFR, QBTS, TE, OPEN and ONDS contributed 3.24 pp later. This is a concentration stress. The seven motivating charts were never a selection criterion.

| Non-overlapping portfolio, median of 20 start offsets | Cumulative earlier / later | Max drawdown earlier / later | Daily Sharpe, annualized earlier / later |
|---|---:|---:|---:|
| Momentum | −40.3% / +92.3% | −80.0% / −21.9% | 0.05 / 1.99 |
| Momentum in liquid 250 | +33.3% / +91.7% | −62.5% / −28.3% | 0.34 / 1.87 |
| Momentum in middle volatility 250 | +48.6% / +17.6% | −40.7% / −16.1% | 0.43 / 0.88 |
| HTF at 20 sessions | +27.4% / +14.8% | −45.1% / −14.3% | 0.31 / 0.78 |
| Five plus five | +5.3% / +56.3% | −62.2% / −16.8% | 0.23 / 1.86 |

There were only 62 / 10 median rebalance cycles. For broad Momentum the earlier 10th and 90th percentile cumulative outcomes ranged from −61.7% to +16.4%. A positive overlapping average can coexist with severe compounded losses. The periods have different lengths. Neither the high later returns nor the exact fill prices should be projected forward.

## 3. Narrow the traded list, the training set, or both?

The [shared snapshot](../swing_alignment_2026-12-15/README.md) had 2,903 eligible entries. The tree export has 1,500 at each decision. In a separate [2,900-name historical reconstruction](results/parent.txt) from 8,159 security histories, the top 1,500 retained 39.4% / 42.7% of +20% stock-dates and the top 250 just 5.7% / 7.6%. Smaller, illiquid stocks can dominate that denominator. This uses next-close entries and tests coverage only. It cannot support a 2,900-name model comparison or establish options liquidity.

I tested the proposed 99% standard three ways. **No rule came close consistently.** Across the three 250-name lists just 51–53% of individual slots ended positive after costs. No single decision had 99% winning names. Equally weighted baskets were positive on 55–59% / 61–69% of dates. The middle-volatility basket beat all 1,500 on 66.6% / 31.5% of dates, a reversal. Liquid beat broad on 55.8% / 49.2%, MDE versus 50% of 14.1 / 31.9 pp. Mixed beat broad on 51.9% / 54.8%, MDE 5.8 / 17.9 pp. [Basket comparisons](results/episodes.txt).

| Point-in-time competition for ten Momentum slots | Broad training net earlier / later | Retrain only on that list | Broad training hit +20% |
|---|---:|---:|---:|
| All 1,500 | +0.24% / +7.42% | same | 22.8% / 29.3% |
| Random 250, exact expectation | +0.26% / +5.04% | — | 18.0% / 25.5% |
| Highest lagged dollar volume 250 | +0.89% / +7.55% | +0.23% / +1.60% | 16.2% / 31.1% |
| Most liquid 250 within middle half of ATR percent | +0.83% / +1.64% | +0.58% / +0.59% | 9.3% / 12.1% |
| Equal ranks of liquidity, same-clock volume and recent relative strength | +0.39% / +6.42% | +0.67% / +6.07% | 17.5% / 29.8% |
| Continuation filter, variable size | +0.11% / +7.76% | — | 16.3% / 35.9% |

[All model and list comparisons](results/judge.txt) · [List sizes, risk votes, doubled costs and filter removals](results/sensitivity.txt)

* The exact benchmark averages over every possible uniform selection without replacement, then takes the same model's ten best. Liquid 250 exceeded it by +0.63 pp [−0.32, 1.61], MDE 1.35 / +2.51 pp [−1.90, 6.80], MDE 6.28. Liquid 100 gained +0.51 / +1.80 pp, MDE 1.41 / 6.64. Liquid 500 gained +0.49 / +0.04 pp, MDE 1.37 / 4.46. Test a frozen 250 against volatility-, sector- and turnover-matched lists. No size is established as optimal. Early losses versus broad fell 6.62 pp earlier and rose 4.57 pp later.
* Training on just the liquid names cost −0.66 / −5.95 pp versus broad training on identical candidates, MDE 1.59 / 9.38. The final restricted model stopped at three trees with a contested last seat on 151 of 197 dates. Averaging over ties gave +1.43% instead of +1.60%. Middle and mixed training changed net by −0.25 / −1.05 pp and +0.28 / −0.35 pp, MDE 0.95 / 2.44 and 0.80 / 2.93. HTF liquid retraining changed net by +0.08 / +0.09 pp, MDE 0.20 / 0.58. Retain broad labels and samples. Test soft training weights before another hard cut.
* The mixed list replaced 48.6% / 48.0% of names per decision versus 1.7% / 1.4% for liquidity and 6.8% / 6.6% for middle volatility. This measures shortlist churn. It is distinct from portfolio turnover.
* Removing each [Momentum gate](../../strategies/momentum_expansion/inference/candidate_filter.py) individually found no defensible blanket relaxation. Removing relative strength added +0.19 / +0.24 pp, MDE 0.31 / 0.57. Removing near-high cost −0.27 / −1.33 pp, MDE 0.96 / 1.04. Route recovering names to a separately scored pivot watch. Keep the continuation safeguards pending a matched test of displaced names.

## 4. When is the first actionable alert?

The [episode replay](results/episodes.txt) collapses overlapping starts in each security for 20 sessions. It found 19,676 / 3,499 distinct windows reaching +20%, typically on session 16. An early alert here means the first available next-open entry within that episode was no more than 6.67% above the starting open. This is a retrospective opportunity count. It permits pullbacks and ignores occupied positions. It does not claim we knew the low or earned the move.

| List | Early counts earlier / later | Median delay in sessions among all detected episodes |
|---|---:|---:|
| Momentum top 250 | 9,450 / 1,755 | 1 / 0 |
| Momentum top 50 | 3,141 / 597 | 2 / 3 |
| Momentum top ten | 802 / 154 | 3 / 4 |
| Momentum top ten within liquid 250 | 577 / 125 | 3 / 3 |
| Momentum top ten after continuation screen | 632 / 148 | 7 / 6 |
| HTF top ten | 950 / 150 | 3 / 4 |
| Meta combination top ten | 824 / 136 | 2 / 5 |

The continuation screen caught more episodes eventually (1,567 / 327 versus 1,103 / 240 for unconstrained Momentum) but fewer early. A new random ten every day would touch about 888 / 167 early, and random 250 about 11,798 / 2,174. Random redraws maximize variety relative to persistent lists. **Repeated picks can raise per-pick precision while reducing the number of unique rallies seen.** Track both, plus unique false alarms and occupied slots. The next control should match persistence as well as list size.

I tested a single feedback step. Park yesterday's top 250 rejected by continuation. On new confirmation today reserve up to two of ten places, then expire the opportunity. This displaced 763 / 99 choices. Net changed +0.078 / −0.092 pp, MDE 0.134 / 0.584. Early loss fell 0.37 / 0.41 pp but +20% hits also fell 0.28 / 0.61 pp. Do not reserve seats. Next let new evidence trigger a rescore with no automatic priority.

A one-session delay with the same exit cost Momentum 0.01 / 0.51 pp, MDE 0.30 / 0.96. Refreshing the ranking on that delayed day gained 0.04 / 0.40 pp versus waiting, MDE 0.28 / 0.84. Holding 20 versus 10 sessions added 0.13 / 3.24 pp, MDE 2.01 / 4.17. These tests leave the intraday clock unresolved. Compare identical hourly predictions at the registered [decision clocks](../timeframe_2026-11-30/02_decision_clock_preregistration.md) with actual data arrival delays.

## 5. What actually happened in paper trading?

These [paper observations](results/paper.txt) cover existing software and mixed historical versions. The refitted trees never placed orders. I used [Alpaca activity records](https://docs.alpaca.markets/us/reference/getaccountactivities-2) for fills and treated [paper execution](https://docs.alpaca.markets/us/docs/paper-trading) as simulated.

* **Time to decide.** From Nov 17 through Dec 15, median delays from intended 14:00 ET endpoint to decision were 34.6 minutes for Momentum, 30.4 HTF and 37.3 Meta. Median inference durations were 484, 0.74 and 11 seconds respectively. Four HTF and one Meta afternoon runs still had the earlier modal bar. Time data readiness, scheduled waiting and compute separately. Faster inference alone cannot remove all three delays.
* **Time to fill.** 67 of 69 recent buys had a same-module and underlying selection within the preceding hour. This is an association, not a unique signal ID. The 30 matched 14:00 entries took median 7–9 seconds from decision to first fill by module. For 24 share fills the price change from the 14:00 proxy was +0.24% mean, −0.07% median, with median absolute move 0.73%. There is real price movement in both directions. This method misses long-resting orders. Across the longer registry, eight Momentum option buys took median 729 seconds from registry to fill.
* **Rapid exits.** [476 of 479 matched sales](results/exits.txt) reconciled by symbol, quantity and VWAP. Only 169 had elapsed times. Nine were under one hour, all options. Eight were underlying ATR stops and one was a premium stop. Of 58 ATR exits with comparable [SIP trade lows](https://docs.alpaca.markets/us/reference/stockbars), **24 lows stayed above the reconstructed stop**, including six of eight rapid exits. [AEHR on Oct 1](results/stops.txt) exited in about ten seconds. The reference close was 102.525, the reconstructed stop 96.047 and the daily trade low 98.33. Only three of eight rapid ATR exits saw the underlying back above reference five closes later.
* **The immediate audit.** The [exit code](../../core/live_4h_exec.py#L294) can use a cached four-hour close and rolling average high-low range. The [risk price](../../core/risk_prices.py#L76) can use a midpoint, by default IEX, or a recent bar. The quote check tests age and ordering but has no maximum width. The realized feed, bid, ask and precise trigger observation are missing from these closed records. A quote can differ from a trade. This discrepancy does **not** prove a bad stop. Log the input source, timestamps, bid/ask, fallback, spread, basis bar, ATR, threshold, decision and order IDs. Shadow a synchronized consolidated quote check. Keep protective exits active.
* **Did selling early cause the losses?** Of 125 share buys, 58 single-entry positions from ten dates passed the reconciliation and maturity criteria. Managed proceeds plus residual shares at session 20 returned −13.90% versus −12.95% holding unchanged. Difference −0.94 pp [−2.34, +0.78], MDE 2.20. Twelve reached +20%, averaging +33.8% best close, +16.27% managed and +15.54% fixed. None of those twelve fully exited by day 20. This small selected cohort argues for inspecting entries and risk alongside exits. Repeat on all reconciled cohorts with actual quantities and a frozen partial-runner policy.

No hypothetical option returns were computed. The [prior invalid-price study](../options_experiment/10_RETRACTION_option_pnl_invalid.md) explains the requirement for synchronized, executable quotes, underlying co-movement and staleness checks. An underlying move alone cannot establish the gain on a contract.

## 6. Can themes and catalysts trigger another look?

The new Meta inputs retain three [earnings calendar](https://finance.yahoo.com/calendar/earnings) flags. They omit the general news stream, guidance and legacy themes. Neither retaining nor removing Meta solves that gap.

[Historical context tests](results/context.txt) used past [SEC filings](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) for business identity, excluded the stock itself from peer breadth and kept market votes separate. Three-session breadth improvement with 20% ranking weight gained 0.70 / 0.17 pp versus exposure-defined peers, MDE 0.82 / 2.37. Versus Momentum alone the difference was +0.65 / −1.75 pp, MDE 1.88 / 2.95. One and five sessions also reversed. Allowing improving peers on defensive days versus random permission of equal width changed returns +0.01 / −0.66 pp, MDE 0.33 / 0.92. Only 26 later dates had five or more votes. The earlier seven-vote days had 37.4% hits **and** 59.6% early losses. A risky market can have sharp rebounds.

[Reported gross-margin change](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) added +0.82 / +0.96 pp, MDE 2.05 / 5.21 with only 45.8% coverage. Revenue growth changed net −0.18 / −0.51 pp, MDE 1.81 / 4.36. Skipping imminent reports changed net −0.12 / +0.11 pp, MDE 0.27 / 0.50. Test within covered, same-industry stocks and separate pre-release gaps from executable post-release drift. Calendar flags cannot resolve APP's exact release timing.

[Independent news and group replay](results/evidence.txt) found 3,071 normalized forward-looking ticker-headlines scored since Nov 17, with 12 usable AI group timestamps. The screened sources were [Alpaca](https://docs.alpaca.markets/us/reference/news-3), [Google News](https://news.google.com/) and [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm). A fresh story or newly improving AI breadth arrived on a retained, unselected top-decile candidate 349 times for Momentum (153 names), 184 for HTF (121) and 146 for Meta (113). Simultaneous fresh stories and improving breadth covered 28 / 25 / 13 distinct names respectively. These are opportunities to rescore. They establish neither direction nor incremental returns. The archive cannot validate a multi-year narrative backtest or infer that money left AI for WMT.

## 7. Changes to prioritize

1. **Instrument the existing execution path** in [risk pricing](../../core/risk_prices.py) and [exit handling](../../core/live_4h_exec.py). Link the bar, quote and reason to every decision, order and fill. Resolve the [partial-trim reconciliation tests](../../core/tests/test_trim_decrements_managed_size.py) before any exit comparison that depends on reconstructed quantities.
2. **Make threshold compatibility a release check** for [Meta](../../signals/meta_context/meta_ranker/live_runner.py) and other model consumers. Report raw score ranges, slots before and after each gate, and ties. Repeat this scorecard on the full hourly @3/@7 outputs with matched hashes, all base clocks and optional context X. Require a common-clock paper overlap against the incumbent. The current research does not establish whether the deployed retrain improved.
3. **Keep discovery broad.** Compare liquid 250 and full-universe ranking side by side. Preserve the top 250 and rejection reasons as observation records. Test ranking by expected net after early downside and costs. Match random lists on churn and risk, then compare unique early alerts and the displaced trades at fixed capital. A 2,900-name training test requires rebuilding the point-in-time feature export.
4. **Reassess on new facts.** Give Momentum and HTF independent access to one dated evidence record keyed by security and idea. Store publication, observation, scoring time, event ID, expiry and direction. A genuinely new story, peer change or pivot can trigger one fresh comparison against current candidates. No automatic slot, duplicate order or dependency of exits on the evidence service. Test against unchanged decisions and time-shuffled stories. Rank all recipient groups during deterioration, withhold the prospective winner from the group and compare matched ordinary days. Wait for independent rotations before drawing a conclusion about WMT.
5. **Keep the seal.** Follow the [forward plan](../swing_alignment_2026-12-15/NEXT_TESTS.md) after version parity. Freeze 126 complete sessions, then a separate 126 for confirmation, allowing outcomes to mature. Require a positive paired lower bound after costs, at least two thirds of selection years improving, replication and acceptable downside. No challenger here cleared every condition.

## Verification and limits

The 12 replay and alignment tests passed, including a small exhaustive random-subset comparison, disjoint episodes, no lookahead in list construction, rechecks by security identity and news timing. Both periods reproduced all 35 common scorecard rows from an earlier partial run. The [Treasury date check](results/treasury.txt) matched 1,713 values against prior-day [FMP rates](https://site.financialmodelingprep.com/developer/docs/stable/treasury-rates). This resolves a date-alignment concern after a high first-year correlation, without ruling out revisions.

The underlying stop, risk-pass and entry-clock suites passed 83 tests. The separate [legacy trim suite](../../core/tests/test_trim_decrements_managed_size.py) failed four of five. Its assumptions about decrementing quantities during planning and using the whole account position conflict with [ownership limits](../../core/live_4h_exec.py#L765) and [fill reconciliation](../../core/live_4h_exec.py#L2384). The newer [trim tests](../../core/tests/test_underlying_option_stop.py#L357) explicitly expect unchanged state at planning time. Those failures alone do not demonstrate excess sales. Add a full plan-to-partial-fill-to-retry test before revising the older assertions. No execution tests or trading logic were edited.

## Sources

Local scorecards, inputs and frozen recipes are linked above and in [Methods](METHODS.md). The external sources describe the local inputs and benchmark. No external performance estimate was imported.

- Alpaca, [Historical Bars](https://docs.alpaca.markets/us/reference/stockbars), [Retrieve Account Activities](https://docs.alpaca.markets/us/reference/getaccountactivities-2) and [Paper Trading](https://docs.alpaca.markets/us/docs/paper-trading), undated. Local SIP bars, shared cache and paper journals. Actual risk-trigger feed unverified.
- U.S. Securities and Exchange Commission, [Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) and [EDGAR Application Programming Interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), rolling data. Local filing and monthly feature panels.
- Financial Modeling Prep, [Treasury Rates](https://site.financialmodelingprep.com/developer/docs/stable/treasury-rates), undated. Yahoo Finance, [Earnings Calendar](https://finance.yahoo.com/calendar/earnings), rolling calendar. Original vendor vintages incomplete.
- Alpaca, [News](https://docs.alpaca.markets/us/reference/news-3), Google, [Google News](https://news.google.com/) and Federal Reserve Board, [RSS Feeds](https://www.federalreserve.gov/feeds/feeds.htm), rolling feeds. Archived headlines with incomplete original publisher links.
- Kenneth R. French, [Detail for Daily Momentum Factor](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html), undated. Lookback inspiration only.
