# Which swings did CynolycusBot catch?

**December 15, 2026 · Paper system through the December 14 close · Research only**

**Keep the pivot detector. Test a liquid-leader watchlist beside the full universe, and measure how much of a swing the position can actually hold.** HTF bought MU on the pivot day. The 30-minute strategy also saw AAPL near the bottom and traded part of AMD. Elsewhere the system missed leadership, traded for minutes, or couldn't open a position. Speed alone doesn't explain this mix.

The most revealing comparison is November 25. Changing only which stocks competed for ten slots moved AMD from 31st to 7th in Meta. It also concentrated exposure to the same rebound. By December 14, the narrower Meta list had lost its entire early gain. This is a reason to test selection and exits together.

## What the paper system did

Dates are ET in 2026. I matched approximate chart swings to local daily bars, choosing endpoints in hindsight. The [Alpaca daily bars](https://docs.alpaca.markets/us/reference/stockbars) below are closing prices. The last column shows an illustrative alert followed by the remaining stock move from the **next regular open** to the selected endpoint. These numbers describe room left on a chart. They assume neither an order nor an ability to call the top.

| Stock and window | Close to close | Evidence from the paper system | First illustrative alert and remaining move |
|---|---|---|---|
| MU Nov 25–Dec 3 | 601.25 → 761.10, **+26.6%** | HTF bought one Dec 18 600 call on Nov 25. Sold Dec 1 for **+$5,005** before fees. | Rebound Nov 27, Nov 30 open 674.75 → +12.8%. Server was down for the alert. |
| AMD Sep 3–Oct 6 | 456.16 → 649.42, **+42.4%** | Late participation. 30m logged the Oct 2 637.5 call. Three paper contracts bought Sep 30 at 2.81 and sold Oct 2 at 5.15, **+$702** before fees. | Rebound Sep 4, Sep 8 open 488.92 → +32.8%. |
| AMD Nov 5–12 and Nov 25–Dec 3 | 404.40 → 585.30, **+44.7%** and 406.03 → 490.43, **+20.8%** | No corresponding multi-day long found. A Nov 16 Momentum bar reached the shortlist after the first surge and failed entry confirmation. Nov 25 intraday put and Nov 30 call lasted under a minute each. | Rebounds Nov 9 and Nov 27 → +16.4% and +12.9%. |
| APP Oct 30–Dec 11 | 228.50 → 448.53, **+96.3%** | No swing through earnings. Nov 9 intraday call held about six minutes. The older HTF share trade had ended Sep 29. | Nov 3 rebound → +78.7% **through earnings**. Nov 5 breakout → +26.0% from Nov 6 open. |
| AAPL Jun 25–Jul 28 | 275.15 → 340.08, **+23.6%** | 30m recorded a long at 13:10 Jun 25 with stock reference 276.455. The 277.5 call expired **Jun 26**. It subsequently logged puts Jun 29 and Jul 13. No verified June sale result. | Rebound Jun 30, Jul 1 open 293.44 → +15.9%. |
| LLY Oct 2–Nov 13 | 1,142.85 → 1,443.50, **+26.3%** | Above Momentum's 1,000 price ceiling. 30m vetoed a long Oct 13 on QQQ-relative strength. Nov 10 intraday call lasted 55 seconds. | Rotation Oct 16 → +16.1%. High-volume breakout Oct 30 → only +3.6%. |
| GE Oct 23–Nov 11 | 285.64 → 342.75, **+20.0%** | No multi-day long found. Nov 5 at 14:09 the 30m defensive risk rule blocked a high-beta long, after much of the rebound. | Rebound Oct 26, Oct 27 open 291.21 → +17.7%. |
| WMT Oct 5–Nov 27 | 105.07 → 133.13, **+26.7%** | No sustained position found. Nov 9 intraday calls lasted about a minute. Nov 30 calls were after the peak. | Rotation Oct 16, Oct 19 open 118.41 → +12.4%. |

I used [paper fill activities](https://docs.alpaca.markets/us/reference/getaccountactivities-2) for the two realized numbers, with the standard [100-share multiplier](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications). AMD's order registry link is missing, but the 30m journal matches the exact contract, direction and dates. AAPL has session records only. A restart's restored position is not a second purchase. Other modules may already have held correlated exposures. A missed individual stock and a missed portfolio rally are different questions. The [Nov 24–Dec 4 paper review](../daily_live_reports/2026-11-24_to_2026-12-04.md) records substantial upside from leverage and other calls.

## MU, from signal to exit

* **14:36 Nov 25.** Momentum's 20-bar range position was 0.145 against a 0.45 minimum. MU was 13.44 ATR below its high, ranked only at the 50th percentile on proximity to highs and the 4.9th on 20-bar return. It failed the [continuation filter](../../strategies/momentum_expansion/inference/candidate_filter.py). Removing that whole filter while retaining universe and feature completeness leaves it **79th** for three slots. AMD would be 112th.
* **14:37:05.** [HTF](../../strategies/multi_ticker_swing_htf/live/runner.py) ranked MU 28th of 2,818 by raw score, **fourth after eligibility**. Its 0.713 is a model score. The 10:00 ET bar label refers to the start of the bar ending at 14:00. The order was submitted at 14:37:16 and the broker fill was **14:42:52**, about six minutes later than the earlier review's entry timestamp.
* **14:37:18.** [Meta](../../signals/meta_context/meta_ranker/live_runner.py) gave MU a 0.958 combined percentile score, rank 71 after initial filters. Its quality score 0.286 also fell below 0.40. AMD scored 0.973, rank 31 and quality 0.463. The combined score averages two percentile ranks. It gives no calibrated win probability.
* **Nov 27–Dec 1.** The server missed the Nov 27 half-day. The Nov 30 after-close pass deferred the exit. At 09:37:05 Dec 1 the broker sold at 109.45 versus 59.40 paid, **+84.3%**. The [shared exit policy](../../core/live_4h_exec.py) ordinarily trims 16% once gain reaches 30%. Its one-unit minimum closed the entire contract. The threshold triggers a sale request. The actual fill depends on timing and price. An uninterrupted server could have exited earlier.
* **Later attempts.** Dec 11 Momentum ranked MU first but a seven-share order was refused for insufficient buying power. On Dec 14 a Jan 15 800 call was skipped locally for insufficient options buying power. These were separate from the successful November trade. The [Stage 3 shadow scorer](../../strategies/momentum_expansion/ablation/score_archive_stage3.py) also put MU in its raw top ten on Nov 20 and Dec 8, before two rebounds. It scores archived rows offline and places no orders.

**Option sensitivity.** The actual MU order plan recorded delta 0.5484, stock reference 588.47 and midpoint 58.80. A small 1-point stock rise initially implied roughly **$55 per contract**, all else equal. Delta changes, implied volatility can fall and time passes. A $100 stock rally cannot be converted into a fixed $10,000 gain or a guaranteed double. See [OIC on option price behavior](https://www.optionseducation.org/referencelibrary/faq/option-price-behavior). These are actual paper executions, with [simulation limitations](https://docs.alpaca.markets/us/docs/paper-trading). I did not value a hypothetical later sale or infer option returns from stock bars.

## Did the system see the market turn?

**Yes, in stages.** From Nov 25 to Dec 3, SPY gained 3.14%, QQQ 6.03%, SMH 11.06%, the logged AI core 15.60%, compute semis 17.94% and semicap/memory 18.90%. MU was in both subgroups and beat SMH by 15.53 percentage points. It was a broad rebound with particularly strong participation in AI. By the tenth session, Dec 9, SPY was up just 1.12%, SMH 3.15% and MU 22.92%. The later divergence matters as much as the early confirmation.

| Session | AI core above 20-session average | Shadow state | Broad regime | AI news tone excluding price recaps |
|---|---:|---|---|---:|
| Nov 25 | 9% | Breakdown | Crisis | −0.105 |
| Nov 27 | 17% | Breakdown | Risk off | −0.117 |
| Nov 30 | 45% | Weakening | Risk off | −0.048 |
| Dec 1 | 74% | Normal | Risk off | −0.053 |
| Dec 3 | 81% | Normal | Risk off | +0.033 |

The [group monitor](../group_state_2026-11-30/README.md) is nightly research. The first two rows were logged late on Nov 30. The Dec 1 row was written just after midnight Dec 2 ET, **after the exit**. MU itself was still labeled weakening Dec 3. A recovering group can remain below its slow trend. Requiring an all-clear from both market and group would have missed this trade. Earlier group tests found no reliable continuation following a breakdown at a 20-session minimum detectable effect of roughly 0.6–1.0 percentage points. Test changes in participation and relative performance separately from the slow state.

**WMT was consistent with rotation.** Over its window XLP rose 14.36%, SPY fell 6.0% and SMH fell 30.6%. WMT's daily return correlation was +0.89 with XLP and −0.29 with SMH. This supports a staples bid, without establishing who sold AI or where those proceeds went. LLY also had XLV up 13.64%. GE outpaced XLI's 3.86% and AAPL rose against a 5.71% QQQ decline. A universal QQQ confirmation rule can discard the relative leaders the watchlist is intended to find.

### What news actually reached the decision?

The installed June HTF and Momentum manifests include market, sector-relative and earnings timing features. Neither uses the narrative feed. The deployed **Meta** models do use news, prior theme features and guidance. The [new training kit](../retrain_audit_2026-12-14/README.md) has a different feature set. The [retraining plan](../retraining_plan_2026-11-30.md) explicitly removes themes that cannot be reconstructed historically without hindsight.

* MU's archived Meta row already had 125 catalyst records, zero breaking items, missing theme heat and zero theme breadth. Replaying the installed models reproduced all 2,818 combined scores within 0.000001. Masking news across the cross-section changed MU from 0.958 to 0.972 and quality from 0.286 to 0.327. Masking theme and membership features instead lowered the combined score to 0.930. Neither case clears quality. This checks sensitivity to missing inputs on one decision. The models were held fixed.
* The separate [intraday poller](../../scripts/intraday_catalyst_poll.py) had a bearish AI selloff item by 10:15 Nov 25. Of 14 MU rows scored Nov 25–Dec 3, nine were quote pages and all 14 were classified as “other.” The main archive had 54 Nov 25 MU rows mentioning Micron, but the first availability was 18:57 ET. A [Finnhub](https://finnhub.io/docs/api/company-news) or [Google News](https://news.google.com/) timestamp alone would give the system credit for information it lacked. Several records can reflect one story.
* APP rose **10.7% on Nov 4 on 3.83× prior 20-day average volume**, then gapped 28.7% to 349.83. The [earnings calendar](https://finance.yahoo.com/calendar/earnings) places the event Nov 4. The first matching Nov 4 AppLovin archive item was available Nov 5 at 04:59 ET. The [Nov 3–4 handoff](../../LIVING_SUMMARY.md) records a stopped server and an entry freeze lifted that night. A Nov 4 bar later scored by the system does not establish a pre-release decision. The Nov 5 open still left 28.2% to Dec 11. The stock also fell from 410 on Nov 9 to 348.29 on Nov 20. The path mattered.
* The APP volume surge was a rebound from a deep decline. It had yet to clear the prior 20-session high. An earlier entry required taking report risk. For LLY, roughly 145 of the 301 points had already accrued by Oct 28, before the Oct 29 report. The first of 68 same-day Lilly headline matches in the main archive arrived at 19:27. A good earnings explanation can arrive too late to trade the gap.

## What a watchlist would have changed

I used the Nov 25 03:39 UTC universe snapshot, eligible stocks with prices dated Nov 24, ranked by trailing 20-day dollar volume. All seven were among the first 250. I chose this proxy because the screenshots do not specify a historical watchlist. I kept the same archived scores and preselection gates, then took the ten highest eligible names on the list. No features were recalculated, no portfolio or execution constraints simulated. All 250 had all six closes through Dec 3. **189 rose, 69 gained at least 10%, 29 gained at least 20%.** The median rose 3.83%.

| Nov 25 afternoon ranked list | Mean to Dec 3 | Up ≥20% | Mean Dec 3–14 | Mean Nov 25–Dec 14 |
|---|---:|---:|---:|---:|
| HTF original ten | +9.94% | 2 | −14.42% | −6.31% |
| HTF within liquid 250 | +27.57% | 7 | −16.38% | +6.56% |
| Meta original ten | +9.67% | 3 | −3.20% | +6.51% |
| Meta within liquid 250 | +22.66% | 6 | −18.60% | −0.53% |

The table uses unweighted means of individual stock returns over each indicated interval. The table measures selection only. No fills or portfolio results are implied. The lists overlap. Results come from **one selected rebound** in a sealed period and cannot choose a model, list size or exit date. Both original lists also had exposure outside these seven names. Momentum's three selections were NTSK, S and SAIL.

* HTF's liquid list was MU, DELL, LRCX, CRWV, CLS, ENTG, CRWD, ARM, BE and COHR. AMD rose from 34th to 13th. Meta's restricted list put AMD seventh, above its quality floor. There is a plausible route to discovery even with the same models.
* The [liquidity feature](../../strategies/momentum_expansion/features/feature_matrix_4h.py) is the percentile of the current bar's dollar volume against **that stock's own last 252 bars**. MRVL, CRDO, ORCL and CIEN outranked MU by raw HTF score on this list. All failed the 60th percentile floor. A quiet large-cap can be easy to trade. Among HTF rows past the score floor, this gate removed 79.4% on 10:00-labeled bars and 90.4% on shorter 14:00-labeled bars. Time of day and activity are entangled. Dropping the gate could also displace MU.
* [Momentum's weekly universe](../../strategies/momentum_expansion/config/momentum_config.py) has a separate 1,000 nominal price ceiling. LLY was absent in the Oct 25 snapshot and outside Momentum's universe on all 29 later scheduled rows where it appeared. That constraint has no direct connection to option spreads or dollar liquidity. HTF and Meta could still score LLY.

### Scope and confidence

Full candidate files here start Nov 17, with gaps. Through Dec 14, excluding pending-open reruns, I counted 32 HTF, 33 Momentum, 24 Meta and 16 Dealer decisions. Of the seven names only MU was selected by any of these four during that period. APP failed Momentum's setup gate 33/33 times. GE, AAPL, WMT and LLY failed the initial HTF score floor in all 32 runs. Dealer reached none of the seven for its tradeability screen. The 30m strategy was placed in exits-only mode Nov 27. Its later long selections on GE and WMT were not entries.

Before Nov 17, picks, fills and UI events carry more weight than reconstructed scores. Only 1,164 of 2,139 July 1–Nov 16 HTF pick records, including repeated bars, matched today's rebuilt matrix within 0.00001. The matrix even labels AAPL with diversified REITs on 12 rows and AMD with Formula 1 on ten rows in the chart windows. Those mappings deserve inspection. I cannot attribute earlier trades to them. No missing log was counted as proof of a model veto.

## How often do these setups work outside the screenshots?

I tested three simple alerts on **2017–2025** daily data. They were defined after seeing the examples. This is exploratory validation. No 2026 performance was used to optimize rules or model parameters. Each alert is evaluated from the next session's open. Its comparison is the average of non-alerting stocks in the same realized volatility quintile on the same date. Each signal and comparison pays an illustrative 20 basis points round trip. The screens are diagnostics, not substitutes for the production models.

* **Rebound** requires yesterday's close at least 10% below the previous 20-session high and today's close above yesterday's high.
* **Breakout** requires a close above the prior 20-session high on at least twice the prior 20-session average volume.
* **Rotation** requires a stock up at least 5% over ten sessions, its assigned sector ETF positive and SPY negative over those sessions. The chart examples use the indicated broad proxies in place of historical monthly assignments.

| Alert | Complete alerts | Mean 10-session net vs control | Difference and 95% interval, pp | Minimum detectable difference, pp | Reached +20% at a close vs control |
|---|---:|---:|---:|---:|---:|
| Rebound | 29,451 | +0.35% vs +0.61% | −0.26 [−0.52, +0.001] | 0.38 | 5.50% vs 5.70% |
| Breakout | 4,557 | +0.30% vs +0.39% | −0.08 [−0.53, +0.32] | 0.61 | 3.84% vs 3.56% |
| Rotation | 8,001 | +0.45% vs +0.32% | +0.13 [−0.27, +0.47] | 0.54 | 2.33% vs 2.82% |

The minimum detectable differences for the +20% rates were 1.56, 0.95 and 0.83 percentage points respectively. Smaller edges remain unresolved. None of the three reliably improved the average return. Annual spreads were positive in 2, 4 and 5 of nine years. These averages include false starts and quiet stocks that never became interesting charts.

**One useful distinction was downside.** Over ten closes, rotation reached −5% before +10% in 29.35% of alerts versus 34.06% of controls. The gap was −4.71 pp [−6.65, −2.13], MDE 3.32 pp, lower in all nine years. Rebounds had *more* such failures, 40.31% versus 37.77%, a +2.54 pp gap [1.79, 3.43], MDE 1.18 pp. Neither threshold is a simulated stop or limit fill. Volatility matching leaves beta, sector, event and other differences. The rotation result merits a separate risk test.

Classic momentum evidence concerns a different horizon. The [French momentum factor](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html) uses prior months 2–12. [Daniel and Moskowitz](https://www.nber.org/papers/w20439) document the vulnerability of momentum portfolios during sharp rebounds. The [kit review](../retrain_audit_2026-12-14/ADVICE.md) found direct return features extending only about four weeks. A former leader bouncing after a selloff, a stock repricing earnings, and a defensive leader compounding while tech falls should be evaluated separately.

## What to test next

1. **Separate discovery from permission to trade.** Shadow-log the full universe and a liquid watchlist side by side. Keep a reason for every exclusion. Test the nominal price cap separately from true liquidity, and compare time-of-day relative volume with the pooled bar percentile. Retain actual buying power, spreads, per-position risk and correlated exposure limits. Keep slot counts and capital identical.
2. **Track the transition by subgroup.** Use the existing [point-in-time context block](../context_block_2026-11-30/README.md). Measure changes in breadth and relative strength over one, three and five sessions beside the slower state. Score member strength relative to the market and its own group, excluding the stock itself from peer aggregates. Keep market risk and local leadership visible simultaneously. Test against price-only, same-sector and beta-matched controls.
3. **Match the question to the setup.** Run the planned all-row HTF pivot retrain. Prior HTF evaluation conditioned on subsequently confirmed swings. Compare that model with the continuation model on its own horizon. Separate pre-report risk from post-report continuation. Test fresh, time-stamped changes in guidance, margins, estimates and peer reactions on top of price. Exclude quote pages and duplicate recaps. The [fundamentals study](../fundamentals_2026-12-01/README.md) and limited news history support a forward test before making news or valuation mandatory.
4. **Measure capture through the exit.** Follow the [registered hourly comparison](../timeframe_2026-11-30/02_decision_clock_preregistration.md) with identical decisions sampled hourly, two-hourly, four-hourly and daily. Include observed processing delays and next-open fills. Track 5/10/20-session upside versus adverse excursion, fraction flagged before the first third of the move, false alerts per slot, filled exposure, net expectancy and drawdown. Compare one-contract exits with a risk-matched share position that can be trimmed. Use synchronized bid/ask quotes for options, with delta, implied volatility, expiry and spread checks. Retain the [options data safeguards](../options_experiment/10_RETRACTION_option_pnl_invalid.md). Do not increase quantities to make a trim possible.

The first decision is whether a watchlist improves **net capture per unit of risk** across independent market episodes after displacement of the original picks. Use the existing walk-forward boundaries and shuffled-label controls. Keep sealed periods out of model selection. Evaluate unseen paper sessions before any production change.

## Reproduction and limits

Run from the repository root with local caches mounted. Both scripts print results without modifying trading state or data.

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 .venv/bin/python research/swing_capture_2026-12-15/trace.py
PYTHONPATH=. .venv/bin/python research/swing_capture_2026-12-15/validation.py
```

* [Trace](trace.py) reads daily raw SIP bars from the Dec 1 manifest through Nov 30, then the shared raw daily cache through Dec 14. All 14 series match on every overlapping October–November close. The shared June 25 AAPL close was 279.94 versus 275.15 in raw SIP. The latter is used. Daily volume can include extended hours. No claim that the final volume was available before the close. The two caches share a vendor. Only the original archive establishes actual decisions.
* The chart proxies were SMH for MU/AMD, QQQ for AAPL, XLV for LLY, XLI for GE, XLP for WMT and IGV for APP. The chart table takes the first occurrence of the stated setup within each chosen window, which is optimistic. The sample of screenshots cannot estimate system-wide recall.
* [Validation](validation.py) reuses the [group study loader](../group_state_2026-11-30/03_historical_test.py), [security histories](../../scripts/research_data/build_pit_universe.py), monthly correlation sector assignments and [block statistics](../fundamentals_2026-12-01/fstats.py). Adjusted SIP, 2016 warmup, monthly top 250 by previous 60-session median dollar volume, at least 40 observations and prior adjusted close ≥5. 663 distinct securities, including former listings. Adjustments can change historical price screens. The universe's history and liquidity filters, symbol changes and missing delisting proceeds can bias results.
* Decisions Jan 3, 2017–Dec 16, 2025. Outcomes end Dec 31. Of 563,000 stock-dates, 1,630 lacked guarded volatility or sector inputs. Another 587 paths had missing or action-flagged returns or unusable entry prices, including 29/28/3 alerts respectively. Censoring can be optimistic. The existing loader keeps the last daily duplicate if present. No invented exit prices. Sector labels use the highest-correlation ETF, including uncertain matches. The stock inputs use trailing 20-session volatility and prior closed bars.
* Daily observations overlap and may repeat a name. Equal alert weights, no position limits, no assumed leverage, no contract simulation. A close reaching +20% can occur after a −5% breach. The return endpoint is always the tenth close. Confidence intervals resample 18 calendar half-years together with all stocks, 2,000 draws, seed 7. Approximate MDE = 2.8 × bootstrap standard error at 80% power and two-sided 5%. Few blocks, overlapping boundaries and multiple comparisons limit inference.
* Working tree based on `8dad2bc9`. November–December archived hashes were HTF `e55bc71211294345`, Momentum `9f96563039d2f719`, Meta `35036cb036db63b1`. Model files and caches can change on refresh. No retraining, broker calls or order changes.
* Verification on this working tree included synthetic alert timing and prefix checks, both scripts, compilation and 43 focused existing tests. 39 passed, including the single-contract full exit. Four [partial-trim tests](../../core/tests/test_trim_decrements_managed_size.py) failed on planning-time position changes and broker versus managed quantities. The [execution code](../../core/live_4h_exec.py) tracks fill evidence separately. Verify planned, partial and completed sizes in a dedicated reconciliation test before changing exits. No execution code or tests were modified.

## Sources

* Alpaca, [Historical Bars](https://docs.alpaca.markets/us/reference/stockbars), [Retrieve Account Activities](https://docs.alpaca.markets/us/reference/getaccountactivities-2) and [Paper Trading](https://docs.alpaca.markets/us/docs/paper-trading), undated documentation. Data from local daily caches, paper reconciliation and order archives.
* [Finnhub Company News](https://finnhub.io/docs/api/company-news), [Google News](https://news.google.com/) and [Yahoo Finance Earnings Calendar](https://finance.yahoo.com/calendar/earnings), continuously updated. Local timestamp and classification audit of `signals/news/data/processed/{news_records,live_catalyst_records,ticker_earnings_calendar}.parquet`. Feed items were not independently verified with their publishers. Individual publisher links are incomplete.
* OCC, [Equity Options](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications) and Options Industry Council, [Option Price Behavior](https://www.optionseducation.org/referencelibrary/faq/option-price-behavior), undated.
* Kenneth R. French, [Detail for Daily Momentum Factor](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html), undated. Kent Daniel and Tobias J. Moskowitz, [Momentum Crashes](https://www.nber.org/papers/w20439), NBER Working Paper 20439, 2014.
* Local evidence includes `Data/research/decision_state`, `decision_state_shadow`, `group_state_shadow`, `Data/inference/*/live_signal_audit.jsonl`, `Data/inference/broker_reconciliation/paper`, `UI/swing_audit`, the Nov 25 universe snapshot and `logs/live_server/server_20261130.log`. [Previous paper risk audit](../daily_live_reports/2026-12-09_to_2026-12-14.md) documents the subsequent reversal in portfolio results.
