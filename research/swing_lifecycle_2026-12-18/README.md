# Swing case list and trade lifecycle

December 18, 2026

[Fixed case list](cases.csv) · [Reproduce stock comparisons](measure_cases.py) · [Prior swing audit](../swing_capture_2026-12-15/README.md)

## What we aim to catch

The case list contains **17 episodes across MU, AMD, APP, AAPL, LLY, GE, WMT and RBLX**. It freezes the original nine chart windows and records the three December MU attempts separately. Five RBLX legs were corrected on December 21 to match the user’s chart annotations. The list is a regression set for explaining selection, delays, capacity and exits. All chart windows were chosen with hindsight. This set is separate from the sealed model test and cannot qualify a strategy or select its parameters.

| Case | Setup to review | Actual evidence |
|---|---|---|
| MU Nov 25–Dec 3 | HTF pivot | HTF caught the pivot. One call bought Nov 25 at 59.40 and sold Dec 1 at 109.45, **+84.3% and +5,005 dollars before fees**. |
| AMD Sep 3–Oct 6 | Pivot and continuation | Partial capture by 30m near the latter part of the swing. |
| AMD Nov 5–12 and Nov 25–Dec 3 | Two separate pivots | No sustained long verified. The December 2 Momentum recheck remained gated. |
| APP Oct 30–Dec 11 | Earnings and continuation | No sustained run verified. Evaluate pre-release exposure and the post-release leg separately. The Nov 5 open still left **28.21%** to the fixed endpoint. |
| AAPL Jun 25–Jul 28 | Pivot | 30m recorded the June 25 long with a next-day call expiry. Sustained participation and its realized result remain unverified. |
| LLY Oct 2–Nov 13 | Continuation | Momentum's price ceiling and a separate 30m veto affected eligibility. No sustained catch found. |
| GE Oct 23–Nov 11 | Pivot | Late 30m signal was gated. No sustained catch found. |
| WMT Oct 5–Nov 27 | Rotation | No sustained catch found. Keep the XLP-relative move alongside broad market and AI comparisons. |
| MU Dec 11, 14 and 16 | Three blocked Momentum entries | Dec 11 share attempt rejected by the broker. Later two call plans skipped locally. See underlying benchmarks below. |
| RBLX Jul 30–Sep 16; Sep 16–Nov 2; Nov 2–11; Nov 11–17; Nov 17–Dec 21 | Rally; decline into earnings; post-earnings rebound; pullback; rally | User-identified chart legs; feasible decisions, release timing and capture **not yet audited**. The Dec 21 endpoint is still forming and unavailable as a final close in the local cache. |

### RBLX follow-up scope

These dates are hindsight chart landmarks, not known entry or exit signals. Evaluate the July 30–September 16 upward momentum swing, September 16–November 2 decline, November 2–11 rebound after the earnings-related selloff, November 11–17 pullback and November 17–December 21 rally as separate paths. Verify the report timestamp and which portion of the November 2 move occurred after the release before attributing it. The November 17–December 21 endpoint remains pending a completed, available daily bar; the measurement script reports it as unavailable rather than substituting an earlier close.

The July 30 close was 48.67, before the July 31 gap; July 31 opened at 38.88 and traded to 33.88, while September 16 closed at 47.43 in the local daily bars. Thus the script’s July 30-to-September 16 close return includes the initial gap and is not a measure of the rebound from the low. The low is a hindsight landmark, not an executable entry; assess the first qualifying post-gap signal separately.

The May–June choppy consolidation is **not** a unidirectional momentum swing. It is a separate regime diagnostic: evaluate whether the momentum and HTF modules avoid repeated whipsaws, and whether shorter-horizon reversal or intraday setups actually fire and survive costs; do not assume the modules can profit from every oscillation. A flat or reduced-exposure outcome can be appropriate. Assess the entire period including failed setups and both directions, not only visually attractive reversals.

The chart also shows a prolonged decline from approximately November 2025 through April 2026. Track this as a pending additional case: the existing measurement script starts its SIP cache on May 1, 2026, so it cannot benchmark that earlier leg without separately validating an appropriate daily price source. Use dated signals to review short eligibility, first feasible decision, capacity and exits; do not score an entry at the hindsight peak.

For each episode, compare Momentum/HTF, 30m swing and any relevant intraday scanner decisions against their own clocks, then trace paper orders and fills. Research scanner replay emitted SHORT May 1 at 09:30 and LONG Dec 8 at 09:48 ([output](../in_play_scanner_2026-12-08/outputs/emissions.csv)); these do not establish deployed historical signals or profitability. QQQ is a broad growth-market comparator, not a matched gaming-industry peer. No new external sources were used.

## Measure the gap in three steps

1. **Chart opportunity.** Record start and end, direction, peer-relative move, and favorable and adverse excursion on a fixed path. The absolute low and high are hindsight landmarks. They describe the size and shape of the move.
2. **First feasible strategy opportunity.** Freeze the model, strategy configuration and decision clock. For HTF, measure from the first qualifying completed pivot decision and use a 10-session comparison, consistent with the retrain's evaluation horizon. For Momentum, start at the first qualifying continuation decision and use the 20-session comparison. Record the earliest eligible entry, ensuing path and any earlier price move. A confirmed pivot cannot assume an entry on the original low. An intraday setup should be scored on its own planned session horizon. For ensembles and dealer strategies, use their own dated target and expiry rules. Missing models, inputs, thresholds or signals leave the anchor unknown. For exits, compare predeclared fixed holds or changes in invalidation across all eligible episodes with a matched risk and capital budget.
3. **Actual capture.** Follow decision ID through gates, planned instrument, capacity, submission, fill, trims and exit. Report delay from the first feasible decision to fill. Separate missed selection, blocked capacity, adverse moves and gains left after the exit. Use quantity-weighted realized proceeds for trims. For a hypothetical extension, match the contract and quantify only from timely bid/ask evidence. Keep stock path estimates separate from option P&L.

Use both detection and economics. The predeclared swing evaluation counts the first +20% close within 20 sessions of the eligible next open. A strategy also needs paired net portfolio returns under the same constraints, including idle cash and trades displaced. A higher share of chart winners is useful diagnostic evidence and can coexist with worse realized returns. [Existing evaluation boundaries](../swing_alignment_2026-12-15/NEXT_TESTS.md).

### MU shows why the stages matter

The first 14:37 ET HTF decision led to a 14:42:52 ET fill on Nov 25. The close-to-close chart rose **26.59%** by Dec 3. The Nov 27 regular open, following the actual decision date, still left **20.79%** to the same endpoint. From the Dec 1 open, the day the option was sold, the underlying rose **7.56%** to that endpoint. Those are stock benchmarks. The actual option sold at 09:37 ET on Dec 1.

The policy intended a small trim. Its one-contract minimum made the trim a full exit. A direct next comparison is the **same one-contract entry with the existing exit versus a predeclared hold rule that delays profit-taking while preserving the stop, expiry controls and exposure**. Compare on winners and losers. The Nov 25 option outcome after the actual exit remains unknown unless the same contract's timely marks and executable bid are available. Increasing size just to create a runner would change the risk comparison.

| Momentum decision | Earliest next regular open used as a common price benchmark | MU stock return through Dec 17 close | Recorded action |
|---|---|---:|---|
| Dec 11 | Dec 14 | +12.36% | Share order refused |
| Dec 14 | Dec 15 | +13.52% | Option skipped |
| Dec 16 | Dec 17 | +5.29% | Option skipped |

These comparisons are illustrative and overlap. A same-day order might have executed earlier than the benchmark. All three underlying comparisons are positive. Profit on the skipped calls and the opportunity cost of using the same buying power elsewhere remain unmeasured.

## The lifecycle gap we fixed

The existing system already records ranked candidates, local actions, the broker order registry and fill journal, and closed trades. The connecting key was lost in the shared swing engine. Once the entry settled, it cleared the pending order ID from managed state. Later trims and exits could carry times and prices but lacked the original order ID. The legacy audit found **zero exact entry-to-exit joins** in the Dec 1–16 sample. It could still reconstruct individual cases with other evidence.

The engine now persists the opening order and originating decision as position lineage. When the pending handle clears, subsequent trims, full exits and recoveries can keep the opening ID. Legacy positions retain their original behavior and missing IDs stay unknown. The tests exercise one entry, settlement, trim and final exit with the same opening identity. [Shared execution](../../core/live_4h_exec.py) · [Exit recovery](../../core/order_reconciliation.py).

The paper-only capacity probe also covers the pending-open path. It uses observations already made by the runner and records the queued decision, flush run, quantity, route and disposition. The local option prefilter now records the exact remaining budget and planned cost at each step of its existing allocation. The archived broker refusal bodies add concrete cost and available-power evidence at rejection. Each of the 124 matched buying-power rejections reported cost basis. The responses reported stock buying power in 112 cases and options buying power in 12. The responses cover one side of the account state at a refusal. A complete same-cutoff snapshot with planned competitors and verified working-order reservations is still needed to replay historical reallocation. [Paper capacity probe](../../core/paper_capacity_probe.py) · [Previous capacity audit](../swing_coordination_2026-12-17/README.md).

The catalyst poller now journals fresh news after atomic publication. The nightly job builds a read-only daily watch after the readiness stamp. The first smoke run on Dec 17's archived decisions gave **14,007 rows across five passes**, with zero strict proposals because the new publication journal had yet to capture observations. The new runner instrumentation has been exercised in tests. A new paper pass using the changed code is needed to confirm real end-to-end coverage. [News journal](../../scripts/decision_state/watch_events.py) · [Nightly watch](../../scripts/decision_state/forward_watch.py).

## Reproduction

From the repository root, with the original local bar and archive artifacts:

```bash
PYTHONPATH=. .venv/bin/python research/swing_lifecycle_2026-12-18/measure_cases.py
.venv/bin/python -m scripts.decision_state.forward_watch --day 2026-12-17 --out Data/research/swing_watch_forward_reproduce
```

The forward watch becomes an immutable file per session. It contains the archived decisions, proposals and lifecycle evidence available when captured. An exit after the session file was collected stays in the broker and closed-trade ledgers. Use a new lineage freeze for a later lifecycle audit.

101 focused tests passed. The nightly script passed Bash syntax validation and the second shadow run found the existing session file. The historical coordination replay reproduced the 168 linked attempts while exposing the refusal capacity fields.

## Sources

No new external data were fetched. The chart cases and stock bars use the local SIP research bars and shared daily cache. The fill and rejection analysis uses the existing paper journals. [Original swing sources and limitations](../swing_capture_2026-12-15/README.md#sources) · [Paper verification sources](../swing_verification_2026-12-16/README.md#sources).
