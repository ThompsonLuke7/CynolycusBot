# What ran locally and what the swing system actually caught

Verified December 17, 2026 · [94 individual fits](results/trials.csv) · [120 model and watchlist comparisons](results/grid.csv) · [Paper decisions](results/paper.txt) · [Replication instructions](REPRODUCE.md)

**The local experiment reproduced exactly. The full Colab retrain remains outstanding.** The local run answers how the models rank stocks when trained and evaluated at 16:00 ET. A prediction made by a model trained on all seven hourly decisions may differ, including at the close. The new paper audit also found a concrete execution limit. Of 168 buy attempts linked to specific decisions, 124 were rejected for insufficient buying power. That includes a December 11 MU order. The November MU pivot trade did fill.

## 1. What the 94 actually count

I independently extracted 3,501,000 closing rows from the archived 24,627,000-row hourly export. The original XGBoost routine ran again in an empty directory, reran inner validation, refitted each model, and rebuilt Meta from the new out-of-fold predictions. All **34,473,000 scores** matched exactly, as did the identifiers, fold numbers, tree counts and seven replay reports. These are repeated scores of the same stocks under different rules. They are not independent observations. [Hashes, software and report comparisons](results/provenance.json).

| Training job | Folds | Saved score files |
|---|---:|---:|
| Broad Momentum M and pivot HTF P | 2 × 7 | 14 |
| M and P trained separately on each of three historical 250-name lists | 2 × 3 × 7 | 42 |
| Date-shuffled M and P controls, broad | 2 × 7 | 14 |
| Meta quality Q and upside U with broad base predictions | 2 × 6 | 12 |
| Date-shuffled Q and U controls | 2 × 6 | 12 |
| **Total** | | **94** |

That is 68 real-label fits and 26 controls. The 68 additional inner fits that chose tree counts are excluded from 94. With those, there were 162 classifier training calls per complete experiment. One classifier can contain many trees. No 94-model trading ensemble or new deployed weights resulted. The repeat used a separately written extraction and the same training and evaluation code. This checks reproducibility, not independent validation of every assumption.

**Hardware.** Local NVIDIA GeForce RTX 2080 Super Max-Q, 8,192 MiB. The routine requests CUDA and asserts the fitted booster reports CUDA before switching prediction to CPU. The repeat logged [563 whole-device readings](results/memory.csv), starting at 2,136 MiB and reaching 3,619 MiB. Sampling can miss short peaks and includes desktop and other processes. This is a measurement of the repeat only. The largest broad HTF training block, 3,142,274 × 90 float32 values, is about 1.05 GiB before additional working memory. Models were fit sequentially. [XGBoost's GPU documentation](https://xgboost.readthedocs.io/en/release_3.2.0/gpu/index.html) describes the compressed histogram data and working memory. The complete hourly matrix alone would be about 8.26 GiB as a dense host array. That number does not predict required VRAM.

**Where the run starts and stops.** The starting point was an existing point-in-time engineered [Alpaca historical bar](https://docs.alpaca.markets/us/reference/stockbars) export. The local job covered extraction, list membership, target joins, validation, fitting, scoring, ranking, stock returns and a ten-slot portfolio simulation. It did not redownload raw bars, regenerate all features from the vendor, train every hourly clock, train context arm X, run the other notebook units, produce deployment bundles, route orders or simulate contract quotes. The [Colab notebook builder](../../strategies/model_training/retrain/build_notebook.py) and [runner](../../strategies/model_training/retrain/runner.py) remain the full training path.

## 2. Which universe tests actually ran?

The [Dec 15 experiment](../swing_trees_2026-12-15/METHODS.md) rescored all 1,500 names at each close for M, P, Q and U. For all four it tested all names, liquid 250, middle-volatility 250, mixed 250, random 250 and the continuation screen. M and P alone also got restricted **training** with parent labels unchanged. The present [expanded grid](grid.py) holds training broad and compares six rankings across the same ten pools in both periods. The base blend combines M and P by percentile. The Meta combination uses Q and U percentiles. Both use ranks computed before narrowing. These two combinations do not train additional models. No narrow Meta refit was run. That would require a separate experiment changing its training rows and/or its base inputs.

Net mean stock return per allocated slot over 20 sessions, earlier / later. These overlap. Each ranking has ten equal slots, next regular open, 20 bp round-trip cost. Earlier has 1,226 dates beginning July 2020. Later has 197 dates from July 2025 through April 16, 2026. Returns end May 14. This is a previously examined internal replication. Stage 3 stayed sealed.

| Ranking | All 1,500 | Random 250 | Liquid 250 | Middle ATR 250 | Mixed 250 |
|---|---:|---:|---:|---:|---:|
| Momentum | 0.24 / 7.42% | 0.26 / 5.04% | 0.89 / 7.55% | 0.83 / 1.64% | 0.39 / 6.42% |
| HTF | 0.68 / 1.73% | 0.63 / 1.09% | 0.60 / 1.19% | 0.81 / 0.49% | 0.56 / 1.72% |
| Meta quality | −0.51 / 3.72% | 0.03 / 3.53% | 1.07 / 3.71% | 0.85 / 2.50% | 0.11 / 4.45% |
| Meta upside | −7.19 / −9.29% | −1.52 / −0.13% | 0.14 / 4.15% | 1.30 / 2.50% | −0.76 / 2.51% |
| Meta combination | −1.64 / 4.32% | −0.14 / 3.68% | 0.72 / 4.43% | 1.22 / 2.58% | 0.17 / 4.50% |
| M and P blend | 0.51 / 3.31% | 0.62 / 2.45% | 0.78 / 2.34% | 0.99 / 0.62% | 0.71 / 3.00% |

**The narrower list is not universally better.** Liquid minus exact random 250 was +0.63 / +2.51 percentage points for M, minimum detectable effect (MDE) 1.35 / 6.28. For P the difference was −0.03 / +0.10 points, MDE 0.50 / 1.51. At P's native ten sessions it was −0.04 / +0.26 points, MDE 0.35 / 1.01. None of the six later net intervals excludes zero versus random. Power is limited. The next comparison should match list churn, sector and volatility at identical risk limits. Keep broad training. The earlier broad Momentum portfolio's median maximum drawdown was 80% across starting offsets. Compounding occupied positions is materially different from averaging overlapping entries.

For the restricted fits, [the earlier scorecard](../swing_trees_2026-12-15/results/judge.txt) distinguishes M_liq (broad training) from Mliq (liquid training). On the same liquid list, retraining M gave 0.23 / 1.60% versus 0.89 / 7.55%, MDE for the difference 1.59 / 9.38 points. HTF gave 0.68 / 1.28% versus 0.60 / 1.19%, MDE 0.20 / 0.58. With only three trees in the last restricted M fit, rank ten was contested on 151 of 197 dates. Preserve the broad sample and test weighting before shrinking training.

**Compatibility.** Momentum and Meta quality share the exact L2 target. HTF learns a pivot and U learns peak excursion. Q adds context and base ranks. [Four of six Q folds](results/quality.csv) never cleared the old 0.40 floor anywhere, even before other filters. In the latest fold the maximum was 0.38228 across 325,500 predictions including 20 decision dates without mature 20-session outcomes. The [importer](../../strategies/model_training/retrain/import_results.py) now saves a per-fold check and warns on incompatible scores. The [runner](../../signals/meta_context/meta_ranker/live_runner.py) warns if no raw score can pass. Neither silently lowers a threshold. Calibrate only within earlier training folds. Retain the two independent base scores for comparison with the full Colab results.

[Kit comparison](results/parity.txt) checked matching keys, labels, entry and endpoint fields, 90 base inputs and the Meta own inputs against the newer @3/@7 kit. All 24,627,000 hourly rows and 2,569,500 Meta rows agreed in [the columns checked](parity.py). The test excluded the changed sector arm and newly trained hourly scores. The hourly models are still needed to supply those stack inputs.

## 3. Would the system have caught the seven moves?

These are [historical paper records](../swing_capture_2026-12-15/README.md) and a new [shadow replay](results/paper.txt). The actual chart windows fall after the sealed model cutoff. We cannot infer how a newly retrained model would have traded them. Full scheduled candidate logs begin Nov 17 with gaps. A shortlist, a review flag and a filled position are separate events.

| Name | Paper result on the motivating swing | What the new review adds |
|---|---|---|
| MU | **Caught.** HTF bought the Nov 25 pivot and sold Dec 1 for +5,005 dollars before fees. | A story scored Nov 24 at 11:30 ET would have flagged the already watched name for review. HTF still failed liquidity that day. On Nov 25 it ranked fourth after eligibility and first on the liquid list. Momentum failed continuation. Meta rank 71 became 16. The Nov 25 and 27 AI reports arrived late and could not confirm the entry. |
| AMD | 30m caught part of September's move late. No sustained November long found. | On Nov 25 the Meta shortlist would move 31 → 7, HTF 34 → 13. Momentum failed continuation. New group evidence triggered a Momentum recheck Dec 2, still gated. |
| APP | Missed the earnings swing. A six-minute intraday call followed. | First archive-based recheck Dec 2, too late for the early November gap. |
| AAPL | A June 25 long was recorded, with a call expiring June 26. No verified month-long capture. | June predates this watch archive. |
| LLY | No sustained capture found. Momentum price ceiling and a separate 30m veto affected eligibility. | The original window ended before the archive. |
| GE | No sustained capture found. A late 30m long was gated. | The original window ended before the archive. |
| WMT | No sustained position found through the rotation. | Only the tail was archived. No qualifying review appeared. The evidence cannot establish where capital flowed. |

**The newer MU trade attempts matter.** Momentum ranked MU first on Dec 11, 14 and 16. Dec 11 was a buying-power rejection. On Dec 14 and 16 the local option plan recorded insufficient options buying power. These occurred after the original swing. None adds an executed trade to the November result.

## 4. Timing, capital and exits

I joined the archived run ID, module and underlying to locally reconciled [Alpaca account activity](https://docs.alpaca.markets/us/reference/getaccountactivities-2). All 168 registered buy attempts with a decision ID matched a scheduled candidate from Dec 1–16. There were 43 filled, one unfilled as of the snapshot and 124 rejected for buying power across 66 names. Local skips like MU on Dec 16 never reached this denominator. Repeated attempts on different dates can be correlated. These are [simulated paper orders](https://docs.alpaca.markets/us/docs/paper-trading), not a forecast of live fills. No missed profit is assigned to a rejection.

| 14:00 ET decisions through Dec 16 | Fresh runs | Median minutes to inference start | Median compute | Median minutes to decision |
|---|---:|---:|---:|---:|
| Momentum | 19 | 25.04 | 477.85 s | 33.00 |
| HTF | 17 | 30.39 | 0.74 s | 30.41 |
| Meta | 7 | 37.12 | 11.05 s | 37.31 |

Most delay was before inference. These clocks alone cannot divide that interval into scheduler waiting, bar readiness and queueing. Five 16:00 passes still referred to earlier bars. The [timing table](results/paper.txt) separates deferred orders. HTF's 15 same-day equity fills took median 5.58 seconds from decision. Momentum had only two same-day option fills, median 378 seconds.

The earlier [daily range discrepancy](../swing_trees_2026-12-15/results/stops.txt) remains unresolved for 24 of 58 ATR sales. The [price lookup](../../core/risk_prices.py), [between-bar pass](../../core/live_risk_pass.py) and [scheduled engine](../../core/live_4h_exec.py) now attach the price, source, entry reference, ATR, threshold and decision time to underlying-stop exit context. A quote also records feed, bid, ask, spread, quote time, fetch time and age. A minute-bar fallback records the bar open and age. Scheduled cache evidence identifies the source without manufacturing a quote. The closed record carries the evidence and order ID. No additional market call or stop relaxation. Existing fills cannot recover lost quotes. This instrumentation has passed mock tests and has not been verified on a newly recorded paper stop.

## 5. Persistent observation without automatic orders

[The watch replay](../../scripts/decision_state/swing_watch.py) processes 99 scheduled snapshots across three modules Nov 17–Dec 16. It wrote 99 immutable research partitions. An identical second replay wrote zero. The state is reconstructed in order from the archive. An unselected raw top-decile score starts or renews a watch for three following market sessions. Selection ends it. A model change resets it. Missing scores and stale bars do not trigger a review. A new [independent evidence record](../../signals/group_state/watch_evidence.py) prompts a comparison with the fresh model rank, liquid-list rank and gate reason, without overriding any decision. An existing position is not assumed from a selected candidate.

Fresh forward-looking ticker stories use the first normalized headline, publication and scoring time, with a 24-hour limit. Sources include [Alpaca](https://docs.alpaca.markets/us/reference/news-3), [Google News](https://news.google.com/) and [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm). Group triggers need consecutive timely reports under matching definitions, dated membership and increasing breadth. Sector groups require historical confidence. These aggregates can include the stock itself. A positive breadth delta or a new story is a review reason, not a bullish recommendation. The separate liquid view uses the latest available snapshot, prior-session price dates and excludes known ETFs. Unknown types can remain. Only 71 of 99 snapshots supported a dated list.

There were 1,053 Momentum reviews across 250 names, 1,028 HTF reviews across 317 and 1,390 Meta reviews across 480. These totals include more groups and a longer retention rule than the earlier 349 Momentum transitions. They measure observation coverage only. The replay has no order path or recurring scheduler. Forward validation needs new paper observations, fixed versions, independent rotations, matched controls and mature outcomes. No capital is reserved for a recheck.

**Next test.** Before changing ranking or limits, replay the same order queue with historical available buying power, positions, expiries and pending reservations at each decision. Compare existing ordering with a fixed-budget priority rule, including the positions displaced. Keep risk limits identical. The current fill journal alone cannot reconstruct that counterfactual. Preserve the registered hourly Colab comparison and the untouched Stage 3 window.

## Sources

Local measurements and methods are linked above. No external return estimates were used.

- XGBoost developers, [XGBoost GPU Support, 3.2 series](https://xgboost.readthedocs.io/en/release_3.2.0/gpu/index.html), undated. The installed version was 3.2.0.
- Alpaca, [Historical Bars](https://docs.alpaca.markets/us/reference/stockbars), [Retrieve Account Activities](https://docs.alpaca.markets/us/reference/getaccountactivities-2) and [Paper Trading](https://docs.alpaca.markets/us/docs/paper-trading), undated. Local exported histories and paper activity.
- Alpaca, [News](https://docs.alpaca.markets/us/reference/news-3), Google, [Google News](https://news.google.com/) and Federal Reserve Board, [RSS Feeds](https://www.federalreserve.gov/feeds/feeds.htm), rolling feeds. Individual publisher provenance incomplete.
- [Dec 15 source register](../swing_trees_2026-12-15/README.md#sources) for the reproduced context, rates, calendar and trend controls.
