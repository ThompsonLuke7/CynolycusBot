# Where the swing system loses the move

Dec 15, 2026 · Research only · [Experiment decisions and recent fixes](NEXT_TESTS.md) · [Original seven cases](../swing_capture_2026-12-15/README.md)

**Keep broad training. Test a liquid shortlist in parallel with the full list. Audit the highest ranks before deciding whether to retire Meta.** In these reduced models, the strongest scores found unusually large moves in both directions. Narrowing the pool diluted those extreme scores. Even an arbitrary smaller pool helped. That makes it dangerous to credit the whole improvement to liquidity or better recognition of leaders.

The existing pieces are connected in some places. The new [HTF and Momentum training unit](../../strategies/model_training/retrain/momentum_htf.py) learns two different tasks. [Meta @6](../../strategies/model_training/retrain/meta.py) still combines their ranks. **Fresh news and guidance are absent from that new stack even if Meta stays.** Existing historical narratives do not cover the required years consistently. A separate, timestamped news input is worth testing without making it a required stop on the way to a trade.

These are stock experiments on the corrected hourly export sampled at 16:00. I fitted small linear models to isolate mechanisms. The deployed models and the pending full retrain can behave differently. This is a test of the proposed design and its failure modes. A live post-fix win rate, best clock, optimal exit and options profits remain unknown.

## 1. What the list actually changes

The current shared file has 3,104 rows and **2,903 eligible**, including 1,766 without an asset type. The separately refreshed Dec 14 Momentum snapshot has 2,684 rows. The historical retrain export contains the largest **1,500** by lagged 20-session dollar volume at each decision, conditional on a prior adjusted close of at least 1 and available bars. There are 5,098 distinct security histories at the daily clock. Rebuilding past universes from today's 2,903 would bias the experiment.

I also checked the previous [Nov 25 example](snapshot.py). Its price-date filter left 2,818 eligible rows, only 1,086 explicitly classified as stocks. Allowing unknown types while still excluding labeled ETFs replaced 12 names in the 250. The number rising changed from 189 to 187. The 29 reaching +20% by Dec 3, HTF's seven, Meta's six and AMD's Meta watch rank of seven survived. Meta's narrow picks still finished down 0.53% by Dec 14. This is a sensitivity check on a known episode.

### Historical return per allocated slot

Every closing decision allocates up to ten equally weighted slots at the next regular open for 20 sessions. All filled slots pay 20 bp round trip. These overlapping averages measure selection. The portfolio check below occupies each slot for the full hold. **Selection** has 1,476 decisions from July 2019. **Replication** has 197 decisions from July 2025 through April 16, 2026. Returns end May 14. This internal holdout overlaps earlier research. No final sealed outcomes were used.

| Momentum competition or rule | Selection net | Replication net | Selection reached +20% | Replication reached +20% |
|---|---:|---:|---:|---:|
| All 1,500 | −0.05% | +0.46% | 16.42% | 16.55% |
| 250 by dollar volume | +0.29% | +1.29% | 11.54% | 16.09% |
| 250 equally likely names, exact expectation | +0.52% | +1.14% | 13.68% | 14.71% |
| 250 by equal ranks of liquidity, same-hour volume and five-session relative strength | +0.32% | +1.38% | 14.26% | 15.58% |
| Existing continuation screen across 1,500 | +0.32% | +3.00% | 8.14% | 14.16% |
| Existing screen intersected with liquid 250 | +0.61% | +3.69% | 7.04% | 17.21% |

**The primary comparison missed its evidence threshold.** Liquid versus full improved 20-session net returns by 0.34 percentage points in selection, 95% interval [−0.67, +1.25], minimum detectable effect (MDE) 1.40 pp. Four of six years improved. Replication gained 0.83 pp [−0.67, +2.09], MDE 2.01 pp. These intervals include meaningful harm. On the HTF pivot proxy the same differences were +0.41 pp [−0.04, +0.84], MDE 0.62, and +1.12 pp [−0.05, +2.26], MDE 1.66, at the common 20-day horizon. At HTF's own 10-day horizon they were +0.12 and +0.19 pp with MDE 0.32 and 1.24.

**Training and trading are separate decisions.** Training Momentum only on liquid names while still trading the same 250 changed returns by +0.06 then −0.78 pp, MDE 1.31 and 1.62. Pivot changed by −0.07 then +0.06 pp, MDE 0.13 and 0.29. These tests cannot establish a training gain. They keep the original broad labels and features. Expanding the historical parent from 1,500 toward 2,900 remains a separate rebuild.

**The strongest explanation to check next is how the model orders its top candidates.** The first random draw improved upon the full list. I then calculated the exact average over every possible random 250-name subset using inclusion probabilities. A stock must be sampled and have at most nine higher-scored names among the other 249. That selects a less extreme part of the same ranking. Liquidity differed from that expectation by **−0.23 then +0.15 pp**, MDE 0.92 and 2.52. In a separate July 2020 onward control matched by sector and beta quintile its advantage was +0.15 then +0.85 pp, MDE 0.98 and 2.07. These are exploratory checks.

| Full Momentum ordering | Selection net | Replication net | Selection +20% | Selection −5% before +10% |
|---|---:|---:|---:|---:|
| Ranks 1–10 | −0.05% | +0.46% | 16.42% | 52.86% |
| Ranks 11–60 | +0.65% | +1.32% | 13.20% | 50.01% |
| Ranks 61–250 | +0.60% | +1.34% | 11.30% | 48.24% |

The 11–60 row averages those names to diagnose the ordering. The top ten found more spectacular winners and still earned less. Momentum's top ten also trailed its shuffled-label twin by 0.65 and 1.25 pp, MDE 1.64 and 3.67. The pivot proxy beat its twin by 0.73 and 1.88 pp on its own 10-session horizon, MDE 1.54 and 2.72. Neither comparison establishes model skill. Check the same rank bands, calibration, downside and exposure on actual out-of-fold tree predictions before trusting a score floor or replacing a model.

### Filters, timing and downside

* **Do not remove all continuation checks to catch pivots.** The [current screen](../../strategies/momentum_expansion/inference/candidate_filter.py) reduced the fraction reaching −5% before +10% from 52.86% to 44.55% and from 50.81% to 40.00%. Changes were −8.31 and −10.81 pp, MDE 2.83 and 4.14. It sacrificed many large winners in selection. Its net advantage was +0.37 then +2.54 pp, MDE 1.57 and 2.41. These are applications of one live filter to a different scorer. A pivot needs its own chance to qualify.
* **The filter and watchlist interact.** Adding the 250 restriction *after* the screen increased net returns in five of six years and in replication by +0.29 and +0.69 pp overall, MDE 0.64 and 1.92. But early downside fell 2.22 pp in selection and **rose 6.04 pp** in replication, MDE 2.21 and 5.40. The largest sector averaged 46% of slots in replication versus 37% without narrowing. Rising headline returns conceal more concentrated risk.
* **Volume and price have different effects.** Removing only pooled dollar volume changed net by less than 0.01 and −0.06 pp, MDE 0.07 and 0.13. Requiring same-hour relative volume ≥1 instead changed it by +0.08 and +0.13 pp, MDE 0.21 and 0.91. The two gates admit different counts. The weekly 1,000 ceiling displaced 123 and 22 screened picks, counting repeats. Removing it added only 0.011 and 0.078 pp, MDE 0.033 and 0.230. It can block LLY while explaining little of average performance. The weekly test isolates the price bit using raw prices, separate from option affordability.
* **A longer hold is unresolved.** On identical Momentum picks, five, ten and twenty sessions earned −0.20%, −0.27%, −0.05% versus −0.14%, +0.04%, +0.46% in replication. Holding twenty versus ten gained 0.22 and 0.42 pp, MDE 1.60 and 2.73. Liquid Momentum gained 0.33 and 1.03 pp, MDE 1.17 and 2.73. Longer holds consume more capital-days. These numbers do not justify overriding stops or stretching intraday trades.
* **Rechecking by time alone is weakly identified.** Wait one full session, then refresh the ranking versus buy the same stale list at that later open with the same original exit. Momentum changed by −0.12 and +0.12 pp, MDE 0.21 and 0.46. Pivot changed by +0.02 and +0.10 pp, MDE 0.17 and 0.36. The next test rechecks only after a new group, catalyst or price event and measures actual latency.

## 2. Does the system need a different decision process?

[Routing comparison](routing.txt) starts July 2020 so every layer can train on earlier out-of-fold predictions. Numbers are 20-session net **differences versus Momentum** in percentage points. The same ten seats are shared. MDE columns show how much difference each period could detect.

| Allocation | Selection | MDE | Replication | MDE |
|---|---:|---:|---:|---:|
| First 250 by Momentum, then ten by pivot | +1.42 | 1.21 | +0.16 | 2.73 |
| Average the two percentile ranks | +1.26 | 0.93 | +0.35 | 2.04 |
| Five per model, distinct names | +0.20 | 0.60 | −0.41 | 1.77 |
| Linear approximation of Meta using out-of-fold ranks, agreement, liquidity, volatility and beta | +0.29 | 2.34 | +2.49 | 5.24 |

The sequential screen and joint ranking both helped during the earlier sample. Neither established a repeatable advantage in replication. The stack's best-looking period had 60.6% of slots in its largest sector on average. Adding three near-earnings flags to the stack changed net by +0.61 then approximately zero pp, MDE 0.91 and 4.29. The flags are calendar information. No comparison here measures headline interpretation or fundamental surprises.

**Suggested architecture to test.** Keep a watch record per security and setup. Have the independent models, group measurements, market risk and event evidence update it with their own timestamps. Re-evaluate after material new evidence. Record the reason if a candidate never gets a slot. Retain one owner for exposure, orders and reconciliation. A fresh signal may reopen consideration of an idea. It cannot bypass a hard risk limit or create a duplicate order. Outcomes enter later training only after maturity. This design can be tested by replay without reviving the [parked coordinator](../../docs/nervous_system/WHAT_WE_BUILT.md).

### Broad risk and local improvement

The current regime already includes more than index direction. I tested a hypothetical veto at five or more risk votes, then allowed exceptions for rising peer breadth. These were policy counterfactuals. The original trace did not show that this veto caused the observed misses.

* A blanket veto changed net by −0.38 and −0.55 pp across all dates, MDE 1.13 and 1.25. Three-session local improvement recovered +0.45 and +0.26 pp versus cash veto, MDE 1.04 and 0.63. Allowing exposure alone can create that difference.
* On the matched routing dates there were 244 defensive observations and just 26 in replication. On those dates rising peers versus random permission with identical eligible counts changed net by +0.21 and −1.68 pp, MDE 0.91 and 4.18. Only a few independent defensive episodes underpin those estimates. Rotation needs more evidence.
* A continuous score using 80% Momentum rank and 20% three-session breadth-change rank beat Momentum by +0.67 and +1.18 pp, MDE 1.21 and 1.26. This secondary result is a reason to test local leadership alongside the market state. It uses correlation sectors. It cannot establish a transfer of capital from AI into WMT.

## 3. Portfolio and measurement limits

The overlapping tests are useful for attribution. They do not represent daily reinvestment. In the separate ten-slot replay, enter a basket, hold 20 sessions, then replace the basket. The 20 different starting offsets produced the following results. The spread across start dates is substantial.

| Period and rule | Median cumulative net | 10th to 90th percentile cumulative net | Median maximum drawdown |
|---|---:|---:|---:|
| Selection, full Momentum | −49.6% | −75.0% to +47.5% | −76.1% |
| Selection, liquid 250 | −10.7% | −52.7% to +89.4% | −64.0% |
| Selection, screened | +15.7% | −42.3% to +39.6% | −48.4% |
| Replication, full Momentum | +10.7% | −29.3% to +29.9% | −25.1% |
| Replication, liquid 250 | +3.1% | −15.0% to +47.7% | −26.9% |
| Replication, screened | +34.2% | +13.6% to +60.7% | −13.9% |

The liquid list increased mean replication returns per signal while **reducing median portfolio return** across starts. There were only about ten cycles per replication offset. The offsets overlap and have slightly different first and last dates. This is an unhedged risk diagnostic, with no trade stops or live position constraints. None of these results meets the standard for changing trading.

### Audit trail

* [Frozen primary protocol](PROTOCOL.md), SHA-256 40b6a509467bc55a40e268f0cc957e9340ca09e519959a54784df9e589d9df86. [Routing extension](EXTENSION.md), price interactions, exact random comparison and endpoint sensitivities are exploratory. The study is based on feb19be4, export created Dec 14 07:24:50 UTC. The 2017–2026 annual files yielded 3,501,000 rows on 2,334 full closes. Checks include unique keys, as-of times, label maturity, path reconciliation, event join cardinality, fold counts and base rates. The first 2023 check matched 371,880 ten-day and 371,874 twenty-day available returns within 0.000001.
* [Builder](../../strategies/momentum_expansion/ablation/build_1h_clock.py) and local adjusted [Alpaca SIP bars](https://docs.alpaca.markets/us/reference/stockbars). Stock histories include stopped lives. Present-bar availability, adjustments, revised data, halts and delisting proceeds can still bias results. Raw prior-week prices in [price.py](price.py) matched 489 weekly dates. Exclude unverified lives, unavailable prices and sub-1 prices from both cap arms. Approximately 0.008% lacked a valid prior mark. No assumption of live SIP entitlement.
* Train annually on expanding histories from 2017 using [shared folds and within-date permutations](../../strategies/model_training/retrain/common.py), 21 prior full decisions purged. Six or seven annual evaluation folds depending on test. Drop the final 20-session path overlap at the selection boundary and before May 15, 2026. The primary comparison was frozen before the joint run and rerun for verification. Subsequent calculations are robustness checks on the same observations. No model selection on those results.
* [Daily run](experiment.py) uses 12 same-decision ranked inputs listed in FEATURES, missing features neutral at 0.5, intercept and least squares on binary targets. No tuning. Momentum targets the best fifth of 20-session excess returns within volatility decile. Pivot targets the all-row swing-low zone. Training prevalence about 20% and 21% at the close. Liquid-only training keeps full cross-sectional ranks. Ties use stable entity order. [Stack](extension.py) uses only earlier out-of-fold scores and joins 2,569,500 [Yahoo-derived calendar](https://finance.yahoo.com/calendar/earnings) rows without missing flags. It omits day-wide macro interactions. The simple trend comparator ranks close at t−21 divided by close at t−252, inspired by [French's months 2–12](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html). It is a long-only screen. It earned 1.09% and 5.81% but had early loss rates of 60% and 56%. Its difference versus Momentum had MDE 2.75 and 10.99 pp.
* Peer breadth uses the latest exported context, ordinarily prior-session 20:00 ET, with the builder's stale limit. Measure the change in above-SMA20 share among continuing members of the current exposure sector with both observations, excluding self and requiring ten peers. Missing changes default to neutral in the continuous score and give no veto relief. Half-days lack 16:00 scores. Exact lags with no prior full-close row are unavailable. No missing sector weak-count features from checklist #51 were used.
* No outcome filter before selection. A missing entry leaves cash. A filled position missing any of its 20 closes gets a flat gross path and pays costs, even for shorter-path comparisons. This simplification can hide losses. It affects 177/14,727 full Momentum fills and 89/14,749 liquid fills in selection, 22/1,965 and 3/1,970 later. Using the export's available end return including clamped stopped lives changes the primary spread to +0.25 and +0.74 pp. Assigning a full capital loss to every incomplete path gives +0.93 and +1.79 pp. See export and stress rows for MDE. Reached +20% and −5% before +10% use gross closes per allocated slot. A name may satisfy both. No intraday threshold fill is assumed. Delayed comparisons drop dates preceding short sessions and retain cash if the name leaves the panel. No price interpolation.
* Share fractions, 10% per slot, no leverage, zero idle return, 20 bp all-in illustrative cost charged once. No separate spread or impact model. Benchmark excess subtracts each date's median exported SPY return. Confidence intervals use paired circular blocks of 40 decision dates and 2,000 draws with seed 42. Approximate two-sided 5% MDE at 80% power is 2.8 bootstrap standard errors. Conditional tests resample all dates and exclude draws with no defensive dates. Few blocks, reused dates, repeated names and unadjusted multiple comparisons preclude strong inference. No CAGR or Sharpe inferred from overlapping trades.

### Reproduce

From the repository root with the Dec 14 caches and Meta @6 kit mounted, run each script below using the same environment. They print results and do not modify trading state.

~~~bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for study in snapshot experiment extension price tails; do
  .venv/bin/python research/swing_alignment_2026-12-15/${study}.py
done
.venv/bin/python -m pytest -q research/swing_alignment_2026-12-15/test_alignment.py
~~~

[Daily outputs](daily.txt) · [Routing](routing.txt) · [Weekly price and gate interactions](caps.txt) · [Exact random and rank bands](tails.txt) · [Next tests and module decisions](NEXT_TESTS.md). Raw rates in outputs are decimals. In paired rows read estimate, lower, upper, MDE and annual differences. The wait and refresh rows end with sample and unavailable-name counts. In tails the first number is the arm mean followed by the paired comparison to expected random. The archive contains no broker activity.

## Sources

* Alpaca, [Historical Bars](https://docs.alpaca.markets/us/reference/stockbars), undated. Local SIP adjusted session bars, daily raw Dec 1 manifest and the Dec 14 local hourly export. The Nov 25 sensitivity uses local shared bars, universe snapshot and decision archives from the [previous audit](../swing_capture_2026-12-15/README.md).
* Yahoo Finance, [Earnings Calendar](https://finance.yahoo.com/calendar/earnings), rolling. Local calendar-derived flags from Meta @6. Individual historical announcement vintages are incomplete.
* Kenneth R. French, [Detail for Daily Momentum Factor](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_mom_factor_daily.html), undated. Horizon inspiration only. All remaining methods and tests are local to this repository.
