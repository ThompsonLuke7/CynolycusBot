# Swing coordination experiments

December 17, 2026

The watch audit recovered **39 already-selected candidates with fresh evidence** that the old review count missed. The capacity audit reproduced the sequence of **168 linked buys**, but historical account evidence was insufficient to reorder a single batch credibly. A new closing-clock XGBoost qualifier increased the number of large movers it found and increased early losses. The two net-return comparisons were inconclusive.

| Experiment | Status | Result |
|---|---|---|
| 1. Watch transitions | Historical audit complete | 581 fresh selections, 352 previously watched, 39 with an update |
| 2. A and capacity priority | Historical sequence and synthetic allocation tested | 124 broker rejections, 43 filled, one unfilled in the frozen journal. Zero replayable historical capacity snapshots. |
| 3. B and event timing | Archived timing diagnostic and strict worker tests complete | 3,509 updates by scoring-time proxy, zero verified historical proposals |
| 4. C and deterministic recheck | Historical decision diagnostic complete | 34 existing selections in each matched arm. The eligible tie-break could alter zero archived selections. |
| 5. D and XGBoost qualification | Six expanding pre-seal closing folds tested | More large movers and early losses. Net advantage varied by period. |
| 6. E and language interpretation | Cached extraction audited | 14 of 14 matched target directions. Trade qualification and tool selection still require a prospective test. |
| 7. F and combined qualification | Point-in-time input audit complete | Zero eligible cached language outputs for the combined fit |

## 1. Record both sides of the watch transition

**Hypothesis.** Clearing a watch at selection hides information needed to compare opportunities with and without fresh evidence.

**Variables.** Replayed the 99 immutable scheduled passes from Nov 17 to Dec 16 for Momentum, HTF and Meta. Used the same model versions, raw scores and existing three-session watch rule. Changes in the archive are keyed by module, run ID, ticker and model hash. Ticker is the security identifier in these short historical windows. The second ledger preserves all archived gates, nulls for gates absent from a module, selection, inference timestamps, decision and the planned 20-session maturity clock. Local plans join on decision ID and ticker. Broker attempts additionally preserve registered order or rejection ID, observed fill, and broker submission time where available. Closed-trade rows require the exact entry order ID. Historical local plans predate a reliable record timestamp, so their disposition is preserved as retrospective lineage.

**Outcomes.** The prior watch actions and trigger IDs reproduced across all fresh rows. The output holds 277,510 candidates, 235,022 with fresh scores, and 14 distinct archived gate columns across the three modules. Of 581 fresh selections, 352 had an active watch and 39 had a qualifying update at decision time. Among fresh unselected rows there were 3,471 updates, 30,040 watched without an update, and 200,930 outside an active watch. Exact keys linked 562 candidate rows to local plan audits and 168 rows to the scoped buy journal. Zero exits could be linked back to this sample via an entry order ID in the closed-trade ledger. Outcome maturity is a calendar timestamp, with actual outcome data kept separately. The output tags 129 unfunded selections retrospectively. Timestamped dispositions supported 503 active unfunded candidate-pass observations at later cutoffs, ending on acceptance, watch expiry or a model change. Legacy local skips without a recorded clock carry retrospective status only. Forward changes add the local plan record time and preserve broker submission time in the order journal when returned.

## 2. Reconstruct capacity and validate Arm A

**Hypothesis.** When several already-eligible orders compete for the same capital at the same cutoff, a fixed priority could use the same buying power differently. A historical comparison requires reproducing the observed baseline.

**Variables.** Hold instruments, quantities, prices, limits and available slots fixed. The capture interface accepts observed account buying power for stock and options, positions, open orders with reservations, ownership, configured risk limits, each candidate's cost and when the plan became available. It checks that each input was captured inside the same observation window and gives the batch a content hash. Replay uses broker residuals with explicit reservations recorded as already reflected in those residuals. The simulator applies a conservative shared-dollar constraint and accepts prevalidated eligibility and residual slot count. A fixed priority sorts only the already-available plans. The recorded arrival order must reproduce the accepted IDs before any displacement is reported.

**Outcomes.** The Dec 1–16 paper journal matched 168 decisions. The order sequence was 124 buying-power rejections, 43 fills and one accepted order without a recorded fill at the freeze. The nearest preceding account snapshot was 151–1,121 minutes old at journal registration or rejection, with a median of 782 minutes. Zero snapshots had options buying power, observed reservations or exact decision-batch provenance. Historical attempts were labeled unreplayable for capacity. A two-plan fixture reproduced arrival-order acceptance and then displaced the 600-dollar stock entry with the higher-priority 450-dollar option entry under an unchanged budget and one slot. A mismatched baseline suppressed comparison. A plan arriving even one second after the cutoff was excluded through input validation. The fixture establishes allocation behavior under its stated rules. Actual broker margin and reservation changes still need observation and parity.

The scheduled paper runners now attach a [passive capacity observation](../../core/paper_capacity_probe.py) to their existing order-plan audit. It records stock and options power, positions and open orders when those endpoints were already read within the decision scope, plus local request times, the module's ownership, target notional and estimated plan cost. A mocked end-to-end run verified it adds no broker requests. The observation explicitly marks reservations unknown and preserves the read times so research can reject an unsuitable snapshot. Actual reservation evidence, pending-open coverage and same-cutoff reconstruction across modules remain open. A later HTF plan cannot displace a previously committed Meta slot in the comparison used here.

## 3. Reassess only on new information and test Arm B

**Hypothesis.** A new external fact may provide an earlier alert, while scheduled model inference can still wait for its normal completed bar and data readiness.

**Variables.** Compared legacy publication and scoring proxies with the strict event interface. It preserves source, ID, revision, security or dated group membership, occurrence, receipt, score time, first actual observation of the published source, expiry and input hash. A read-only worker checks visibility at inference start and determines whether the watch, model and event are still valid. A run can produce a single advisory proposal per candidate, and replay of the same frozen inputs returns the same ID. Latest visible revision wins. A future revision cannot affect the previous cutoff. The new news adapter records the scoring pipeline's batch receipt time and captures visibility after reading the published ledger. Existing historical scores alone supply neither that receipt nor a durable visibility observation.

**Outcomes.** Before the inference cutoff, 3,509 candidate-passes had a qualifying update by the historical proxy, spanning 2,626 ticker and bar-end pairs. The median calendar lead from proxy notification to scheduled decision was 928 minutes. The 10th and 90th percentiles were 263 and 3,817 minutes. Overnight and weekend time is included. One additional update passed the looser decision-time test only. Strict historical replay produced zero verified proposals because the contemporaneous receipt journal is unavailable. Tests cover duplicate and conflicting revisions, expiry, half-day boundaries, missing observations, a failed write and recovery, restart determinism, and a model version change. The strict worker consumes local inputs and has no execution dependency or exit callback.

**NVDA fixture.** A 10:12 flow observation visible at 10:13 gave a hypothetical alert window ending at 11:12. The existing detector test confirms that crossing VWAP arms the setup and that a subsequent confirmed hold has separate requirements. On the tested 13:00 half-day swing anchor, the intraday watch had expired. The worker rejected an anchor after the half-day close. This tests causal clocks and expiry. Directional options-flow evidence awaits its own capture and outcome study.

## 4. Arm C and one deterministic recheck

**Hypothesis.** A new evidence flag could identify more actionable candidates than an equally sized random recheck and could break ties among eligible candidates.

**Variables.** On fresh, already-watched rows, matched proxy-update and no-update rows without replacement within module, run, archive eligibility and raw-score decile. Seed 20261217. Compared observed selections. Separately counted ties in eligible archived rank and raw score that crossed the selected boundary. The strict event version remains tied to the next valid decision for the same model.

**Outcomes.** Each matched group contained 3,354 candidates and 34 existing selections. That is descriptive overlap with the old policy. It cannot identify what an additional recheck would cause. Zero archived eligible rank-and-score ties crossed the selection cutoff, so the proposed tie-break changed zero choices on this sample. There is no economic MDE for this diagnostic because it did not generate a portfolio comparison. Test the recheck alone first on fresh evidence, with the same alert budget and a matched random control. Use realized displacement only after Experiment 2 can certify an entry batch.

## 5. Arm D and a fixed-horizon XGBoost qualifier

**Hypothesis.** A separate net-return qualifier fed with out-of-fold Momentum and HTF ranks plus structured facts improves 20-session net stock returns at a fixed selection count.

**Variables.** Six expanding July folds from the archived @2/@6 closing scores, 21 decision sessions purged and each training label's exit strictly before its fold. Fixed seven inputs are the two base percentiles, lagged average dollar volume, ATR percentage, five-session relative strength, regime votes, and the above-SMA20 indicator. Fixed model uses 64 histogram trees, depth three, learning rate 0.05 and seed 20261217. Target is exported 20-session return net of 20 bp. Held ten equal allocation slots per decision, next-session open and the original evaluator's missing-entry and incomplete-path conventions. Compared the qualifier, simple base blend and existing Meta quality score, all on the same broad pool and again on the same liquid 250. Structured **market context** was available for this pilot. Full Arm D on event-triggered candidates needs the strict event archive and mature outcomes on the same cohort.

**Outcomes.** The earlier sample was 1,226 dates from July 2020 through May 2025. The later sample was the already examined 197-date July 2025–April 2026 slice with exits through May 14. These are overlapping 20-session allocations. The return measure is a mean per slot, so shared-capital portfolio P&L still requires the separate execution replay. Paired 40-session block bootstrap yields the following deltas versus the base blend in percentage points. MDE is the approximate 80%-power threshold from the same bootstrap.

| Period and pool | Blend net | Qualifier net | Qualifier − blend | 95% interval | MDE | +20% hit blend → qualifier | Early loss blend → qualifier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier, all | +0.51% | −2.53% | −3.04 | −5.99 to +0.46 | 4.56 | 16.39% → 29.14% | 53.78% → 66.68% |
| Earlier, liquid | +0.78% | −0.15% | −0.93 | −3.21 to +1.38 | 3.27 | 11.37% → 24.67% | 47.25% → 58.21% |
| Later, all | +3.31% | +4.89% | +1.58 | −3.64 to +5.90 | 6.90 | 20.00% → 33.10% | 47.92% → 54.77% |
| Later, liquid | +2.34% | +4.23% | +1.89 | −1.80 to +5.23 | 5.04 | 17.36% → 28.32% | 48.22% → 55.08% |

The model put more weight on high-dispersion opportunities. Early loss means a 5% decline before a 10% gain under the inherited daily-close path rule. All four intervals cover zero and the MDEs are large. Keep this as an exploratory comparison. A next variant should test a downside-aware ranking or train within comparable volatility cohorts, then check it on a newly accrued sample. The full @3/@7 hourly retrain remains a separate baseline.

## 6. Arm E and read-only language interpretation

**Hypothesis.** A language model can recover source-backed guidance changes or conflicts that would be missed by the current document rule.

**Variables.** Rechecked the 20 cached Claude outputs and 14 outcome-blind target claims from the existing filing audit. Compared the saved selected claim against the frozen direction label and checked literal quote flags. The rule assigns a document-level label, so its comparison to a single metric is descriptive. Only the existing fixed-document responses were available. A tool-selection variant needs contemporaneous prompts and scored decisions for the same candidate set.

**Outcomes.** The audit reproduced 14/14 matched target directions, 10/14 literal target quotes, and an agreement count of 7/14 for the document rule. Across all 154 claims, 123 had exact quotes. The prior whitespace-tolerant audit and manual review found ambiguous spans and attribution errors. The 14 references are selected, match one claim per reviewed document and cannot support a market-wide accuracy estimate or an economic MDE. A full E test requires a prospective read-only run returning support, conflict or unknown with dated source IDs and claim spans. Compare fixed inputs with optional local retrieval under the same time and cost budget and have separate reviewers adjudicate both.

## 7. Arm F and combined qualification

**Hypothesis.** Versioned language evidence improves the same XGBoost qualification decision beyond prices, structured context and existing catalyst fields.

**Variables.** Require a common event identity and a scored and observed time no later than the decision's inference cutoff. Compare frozen D vs D-plus-text and D-plus-calendar/catalyst controls on the same sample and budget. Preserve explicit missing-input states.

**Outcomes.** Zero of 20 reviewed language outputs pass the input coverage check. Their filing references exist, while their historical scoring and first visibility times do not. A combined historical fit or economic MDE is therefore unavailable. Future observations need enough exact event links to compute signal coverage by source and module before registering a fresh paired comparison. Separately register the decision rule and timeline for evaluating 126 completed paper sessions followed by 126 untouched sessions after parity, with the longest label matured. Stage 3 stays sealed. Paper-audit data after that cutoff were used only to reconstruct decisions and dispositions.

## What would have happened to the original swing names?

| Name | Result using recorded evidence |
|---|---|
| **MU** | November 25 HTF pivot filled and exited December 1 in the existing audit. It had a November 24 review, with no further update at selection. December 11, 14 and 16 Momentum selections had fresh proxy evidence. The first was rejected for buying power and the other two were skipped locally. A priority reallocation remains unverified. |
| **AMD** | Earlier 30m partial capture. Its December 2 Momentum recheck stayed gated. No sustained November catch was established. |
| **APP** | Prior earnings swing missed. The archived December 2 recheck arrived after the gap. |
| **AAPL, LLY, GE** | Their motivating windows predate usable watch coverage. The earlier audit found a short-expiry AAPL entry, LLY price ceiling and veto, and a late gated GE signal. |
| **WMT** | The tail of the rotation is covered. No qualifying recheck or sustained catch was established. |

The cases are diagnostic and were chosen after the moves. The new ledger's exact exit join is narrower than the earlier case audit.

## Reproduction

From the repository root, with the existing local watch and model artifacts, choose a fresh output directory for each run.

```bash
.venv/bin/python -m scripts.decision_state.coordination_replay --end 2026-12-16 --lineage-asof 2026-12-17T05:00:00Z --out Data/research/swing_coordination_20261217/reproduction
.venv/bin/python research/swing_coordination_2026-12-17/qualifier.py
.venv/bin/python research/swing_coordination_2026-12-17/text_coverage.py
.venv/bin/python -m pytest -q core/tests/test_coordination_replay.py core/tests/test_swing_watch.py core/tests/test_decision_order_link.py core/tests/test_entry_clock_and_dispositions.py core/tests/test_broker_equity_snapshot.py core/tests/test_broker_fill_reconciliation.py core/tests/test_decision_state_archive.py signals/news/tests/test_intraday_catalyst_poll.py strategies/intraday_structure/tests/test_detectors.py
```

The original 99 watch inputs use the file digest documented in the design audit. The replay writes separate immutable `watch.parquet` and `capacity_coverage.parquet`. For forward news observations, the [observer](../../scripts/decision_state/watch_events.py) takes `--ledger` and `--out`. Point the replay at that output directory with `--events`. The [capacity interface](../../scripts/decision_state/capacity_replay.py) accepts a JSON object containing the observed `snapshot` inputs and `accepted_in_order` IDs. It emits the hashed capture and parity result. No services were started for these experiments.

- [Historical replay output](final_replay_results.txt) and [qualifier output](qualifier_results.txt).
- [Implementation and failure fixtures](../../core/tests/test_coordination_replay.py).
- [Previously inspected closing-score experiment and frozen inputs](../swing_verification_2026-12-16/REPRODUCE.md).

## Sources

No new external information was fetched. The audit used local decision and paper-order records plus frozen point-in-time data. Upstream market and news data, data tier, and limitations are documented in the original study. [Swing verification sources](../swing_verification_2026-12-16/README.md#sources).

Cached filing extraction inputs came from SEC exhibits and prior Claude responses. Model, filing accession, hashes, and prior verification are documented with the cached audit. [Guidance audit sources](../earnings_ml_2026-12-04/label_audit/README.md#sources).

The anchor study keeps its own options-flow data boundary and setup definition. [Options-flow registration](../options_flow_unusual_2026-12-08/PREREGISTRATION.md) · [VWAP detector](../../strategies/intraday_structure/detectors/vwap_reclaim.py).
