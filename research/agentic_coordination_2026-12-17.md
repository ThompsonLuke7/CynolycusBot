# Should CynolycusBot use an AI coordinator?

December 17, 2026 · Research decision and implementation notes · [Reproduce the audit](#reproduce-the-audit)

**Keep the existing models and direct risk path. Make the first coordinator a read-only record of what changed, which decisions it could affect and what prevented a fill.** The best initial use for a language model is extracting a verifiable change from a new filing or story. The system can already recognize a price pattern, monitor a watch and apply limits without asking a model to reason about them.

The brainstorm proposes two improvements worth testing separately. Earlier notification may buy time. Better interpretation may improve a choice. A third possibility matters here. **We may already have chosen the stock and lacked capital to trade it.** No amount of faster analysis resolves that without displacing another use of capital.

## What the watch replay showed

I checked the [watch replay](../scripts/decision_state/swing_watch.py) against its 99 saved snapshots from Nov 17 through Dec 16. These cover 277,510 candidate rows across the three scheduled modules. This audit reads recorded evidence and decisions only. It measures workload and observability. It neither scores future returns nor evaluates a language model.

| Module | Group only | Story only | Both | Total reviews | Fresh selections | Of those, already watched with new evidence |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 735 | 219 | 99 | 1,053 | 61 | 4 |
| HTF pivot | 611 | 305 | 112 | 1,028 | 316 | 19 |
| Meta | 872 | 409 | 109 | 1,390 | 204 | 16 |
| **Total** | **2,218** | **933** | **320** | **3,471** | **581** | **39** |

Three findings change the implementation order.

1. **Separate the evidence flag from the decision.** In `transition()`, selection clears the watch before the new-evidence check. This correctly ends monitoring. It also makes every recorded review an unselected row by construction. I ran the same check on a copy with selection temporarily masked, then applied the original transition to the real replay state. Of 581 fresh scored selections, 352 had an active prior watch. Of those, 39 had a qualifying update, comprising 24 story-only, 12 group-only and 3 mixed. Those 39 were already selected. They are neither additional trades nor evidence that the update caused the selection. A review-only sample would omit exactly these cases.
2. **Process shared evidence once.** The 3,471 reviews covered 598 tickers on 19 dates and 2,610 distinct ticker/bar-end pairs. Just 93 group/date keys produced 5,468 links to reviews. The Dec 8 XLK key reached 162 distinct tickers. The 1,657 story links used 1,052 record IDs, which may include different accounts of the same event. Cache one versioned interpretation per source item and distribute references. Keep each module’s time, gates and horizon separate. A shared bar end does not imply simultaneous availability.
3. **Preserve the reason a candidate stopped.** The most frequent first gates among reviews were Momentum’s `candidate_filter` (927), HTF’s `liquidity_floor` (559) and Meta’s `combo_floor` (812). A first failure can hide more failures. Separately, the [Dec 1–16 paper audit](./swing_verification_2026-12-16/README.md#4-timing-capital-and-exits) found 124 buying-power rejections in 168 linked buy attempts, excluding local skips. That denominator differs from the table. Test whether better use of the same budget would help before adding another trade veto.

### Would this have caught the seven moves?

[Paper case records](./swing_capture_2026-12-15/README.md) and [prior replay](./swing_verification_2026-12-16/README.md#3-would-the-system-have-caught-the-seven-moves) establish the baseline. These are diagnostic cases chosen in hindsight. The archive starts too late for several windows.

| Name | Evidence and design implication |
|---|---|
| MU | **HTF caught the Nov 25 pivot** and exited Dec 1. A Nov 24 story prompted a shadow review. At the actual Nov 25 selection the existing watch had **no further qualifying update**. Requiring fresh confirmation at entry would exclude this catch. On Dec 11, 14 and 16 Momentum selected MU with fresh evidence on all three days. Buying power blocked all three, once at the broker and twice locally. |
| AMD | Partial September capture by 30m, no sustained November capture found. The Dec 2 recheck was still gated. Record whether the gate later clears before watch expiry. |
| APP | Earnings swing missed. The first archived recheck came Dec 2. Separate pre-release attention from post-release drift and never award a later alert the earlier gap. |
| AAPL | A June signal with a next-day expiry does not establish month-long participation. Audit instrument and exit horizon. |
| LLY | No sustained catch verified. Log the price ceiling and separate 30m veto before testing any policy change. |
| GE | Late gated 30m signal, no verified sustained catch. Measure remaining upside from first executable time. |
| WMT | No sustained rotation trade found. Only the tail is covered. Test relative strength of potential recipient groups excluding the stock itself. Co-movement cannot identify the destination of funds. |

## What already exists and where the loop breaks

| Brainstorm layer | Current implementation | Decision |
|---|---|---|
| Perception | [Catalyst poller](../scripts/intraday_catalyst_poll.py), [live flow reader](../UI/amethyst_live_flow.py), [nightly flow](../signals/options_flow/daily_flow.py), [group evidence](../signals/group_state/watch_evidence.py) and [broad regime](../signals/market_regime/regime_vote.py) | Keep separate clocks. A broad risk warning and improving semiconductor participation can coexist. Preserve both. A rising breadth reading can still be weak. |
| Communication | [Decision archive](../core/decision_state_archive.py) is usable now. The parked [typed events](../core/nervous_system/orchestration/events.py) and [outbox](../core/nervous_system/orchestration/outbox.py) cover decisions, jobs and orders. | Reuse content IDs and idempotent handling. The outbox does not supply a current stream of market triggers. Start from immutable files. |
| Intelligence | [Momentum and HTF](../strategies/model_training/retrain/momentum_htf.py), [Meta](../strategies/model_training/retrain/meta.py), [VWAP detector](../strategies/intraday_structure/detectors/vwap_reclaim.py) and [guidance extraction](./earnings_ml_2026-12-04/README.md) | Momentum and Meta quality share L2, and Meta uses base predictions. Do not count them as independent votes. HTF asks a different pivot question. The new kit leaves general news out. An independent evidence record can serve either base model. |
| Coordination | [Swing watch](../scripts/decision_state/swing_watch.py) retains top-decile rejections for three following sessions, refreshed on repeat qualification. It checks evidence at fresh scheduled passes. [Context packet](../core/nervous_system/context/packet.py) is an audit view. | The watch runs offline. A headline arriving between passes cannot wake it today. A stock outside the watch also needs a separate discovery test. Never treat the packet as a new predictive feature. |
| Execution and feedback | [Scheduled engine](../core/live_4h_exec.py), [risk checks](../core/live_risk_pass.py), [broker snapshots](../core/broker_equity_snapshot.py) and [outcomes](../core/decision_state_outcomes.py) | Keep exits independent. Account snapshots include general buying power. Verify option capacity, pending reservations and exact pre-decision timing separately before replaying a displaced order. |

The [previous coordinator](../docs/nervous_system/WHAT_WE_BUILT.md) ran with Meta in paper until Nov 30. Five database outages held orders including exits, the multiplier was constant, and execution and outcome records were disconnected. Leave it parked. Its documented recovery-ID mismatch, exit isolation and fill reconciliation remain separate work. An advisory outage must only cost us a research observation.

## First implementation to test

**1. Record both sides of the watch transition.** In a separate research output keyed by module, run ID, security and model hash, record `watched_before`, `new_evidence_ids`, `watch_after`, raw score, rank, every available gate and selection. Compute evidence before clearing a selection. Include non-selected, selected and no-update controls. Link subsequent local skip, submission, rejection, fill and exit by recorded IDs. A selected but unfunded idea can remain under observation separately until expiry. Never resubmit on an evidence update.

**2. Reconstruct capacity.** At each proposed entry capture a local reference to the pre-order portfolio, available stock and options buying power, open orders, reserved amounts, ownership, risk limits and plan cost. Check the baseline replay against the actual order sequence. Missing observations make that decision unreplayable. Compare current arrival order with a fixed priority among candidates already available at the same cutoff, showing the displaced trades. A later HTF decision cannot compete for an earlier Meta slot unless the experiment explicitly charges the cost of waiting. Do this independently of AI.

**3. Reassess only on new information.** Reuse the [scheduled passes](../README.md) as anchors. Store event ID, revision, source, security or dated group, occurrence, receipt, scoring, durable visibility, expiry and input hash. Freeze inputs at the consumer cutoff. The current news poller stamps `scored_at` before the file becomes visible. This replay checks readiness at decision time. One review had all its triggers arrive by that proxy after inference began. Require actual visibility before using a fact as model input. Log model start, decision, submission, fill and outcome maturity separately.

A deterministic worker can deduplicate events, check membership, expiry and model version, and schedule one bounded recheck. Record unknown coverage explicitly. Only a new external fact or valid completed bar may advance state. A review cannot trigger another review of itself. Test restarts, late revisions, half-days, duplicates, stale data, missing sources and storage failure. Require no duplicate proposals or delayed exits. No scheduler, orders or new service were enabled here.

**NVDA example from the brainstorm.** At 10:12 ET a volume burst can justify watching a subscribed contract if capture quality passes. The [reader](../UI/amethyst_live_flow.py) estimates side and may combine several trades. Tomorrow’s open interest cannot confirm today’s event at 10:12. Respect the [flow study’s existing boundaries](./options_flow_unusual_2026-12-08/PREREGISTRATION.md). At 10:27 a [VWAP reclaim](../strategies/intraday_structure/detectors/vwap_reclaim.py) only arms the setup. A confirmed hold also checks duration, relative strength, volume and market support. Expire the illustrative watch at 11:12 or session close, whichever comes first. Keep the previous completed swing score timestamped. Do not score a partial four-hour bar or turn an intraday alert into a swing entry. Compare first notification time with first permitted action time.

## How to tell whether reasoning helps

Proposed comparisons, pending registration. Keep the [existing study boundaries](./swing_alignment_2026-12-15/NEXT_TESTS.md), [hourly retrain](./retraining_plan_2026-11-30.md) and direct baseline intact. The [94 closing fits](./swing_verification_2026-12-16/README.md) do not substitute for the full hourly kit. Keep broad training and report the liquid shortlist separately. Do not revive 30m entries or lower the Meta threshold to manufacture candidates.

| Arm | Change under test | Comparison |
|---|---|---|
| A | Scheduled decisions with recorded controls and costs | Reproduce actual ordering first |
| B | Timestamped event alerts on the same watched names, unchanged execution | B vs A measures notice time and coverage. Identical orders should give identical returns. Test discovery outside the watch separately. |
| C | B plus one deterministic recheck at the next valid decision. Within already eligible tied priorities, prefer a newly confirmed setup. | C vs B isolates the combined rule. Run the recheck alone first. Include a matched random recheck with the same budget. |
| D | B plus a frozen XGBoost qualifier using prior out-of-fold scores and structured facts | Compare with B and C at equal selection counts. Predict net utility at a fixed horizon. Avoid training on filled winners and losers alone. |
| E | B plus one read-only language model assigning evidence-backed support, conflict or unknown | Compare with C and D using the same opportunities and cutoff. Compare fixed inputs with optional tool selection to price the value of investigation. |
| F | D plus E’s frozen structured fields | F vs D isolates whether text adds information. Compare with a simple calendar and existing catalyst-family features. |

**Optional / Outside Roadmap** — New agent infrastructure and automated research. Start E with one specific question such as whether management changed guidance, for which period, and why. Compare with [existing extraction](./earnings_ml_2026-12-04/README.md) on independently labeled, blinded passages. Require exact supporting spans, source IDs, polarity, horizon, missing fields and abstention. Treat text as untrusted. Restrict tools to time-filtered local reads, with fixed request, token and time budgets. No broker credentials, shell, unrestricted web, policy changes or self-modifying prompts. Cache inputs, outputs, model and prompt versions, cost and latency. Invalid, stale or timed-out outputs abstain. Historical language-model results are plumbing checks because model training may include later facts. Judge predictive value prospectively.

For `find_similar_setups`, return the dated cohort definition, sample count, dispersion and conditional outcomes only for previously matured, permitted observations. Match on horizon, liquidity, volatility and broad regime. Exclude overlapping episodes for the same security and report concentration. Abstain on sparse support. A research assistant could propose one hypothesis per review cycle with a logged trial budget, placebo, stopping rule and approval before promotion. Keep final labels inaccessible. Defer a new bus, agent network and revival of the old gateway.

**Evaluation contract**

- Use identical point-in-time candidates, feed and model versions, available capital, reservations, position limits, sizing, execution delay, spreads, fees, exits and instrument rules. Charge inference cost and measured latency. Where order reconstruction fails, label the comparison as detection only. Require synchronized quote coverage, freshness and underlying tracking before any hypothetical option P&L per the [prior retraction](./options_experiment/10_RETRACTION_option_pnl_invalid.md).
- Measure detection separately from profit. Use the [existing swing definition](./swing_alignment_2026-12-15/NEXT_TESTS.md) of a +20% close within 20 sessions from an eligible next open. Report first alert and fill before +6.67%, false alerts per day and missed winners. Primary economic comparison is paired daily net portfolio return including idle cash and displaced trades. Also report expectancy, loss avoided, profitable opportunities vetoed, drawdown, turnover, exposure, concentration, tail latency and cost.
- Preserve annual folds, actual label maturity and the 21-session embargo. Keep Stage 3 sealed. After parity use 126 new complete paper sessions and the next 126 untouched, waiting for maturity. Freeze one primary comparison before evaluation. Use paired session blocks covering overlapping holds, report uncertainty and 80%-power minimum detectable effects, and examine independent groups and regimes. The 19 review dates above are workload evidence only.
- Test shuffled event times, stale news and breadth excluding the candidate. If B buys time without changing executable timing, test data readiness. If C only reshuffles risk, return to allocation. If E extracts reliable facts but F cannot improve on D within detectable bounds, keep extraction for audit and test downside warnings separately. No promotion on win rate alone.

## What the external evidence supports

[Hua et al.](https://arxiv.org/abs/2608.31041) identify gaps between signal research and full portfolio workflows. [NautilusTrader](https://nautilustrader.io/docs/latest/concepts/architecture/) illustrates message routing and [QFinZero](https://aclanthology.org/2026.acl-demo.7/) provides a precedent for time-aligned tool records and replay. These are design references. [AI-Trader](https://arxiv.org/abs/2512.10971) reports weak risk management among many tested agents. [HKU’s six-week comparison](https://www.hkubs.hku.hk/media/press-release/testing-ai-in-the-real-world-hku-business-school-released-ai-agents-trading-performance/) describes substantial variation across agents in a different market setting. Neither evaluates this repo’s incremental trade qualification. I excluded the brainstorm’s adoption percentages and informal stock and option win rates from the decision. They lack a matched strategy, period and denominator here.

## Reproduce the audit

Run the block below with `.venv/bin/python` from the repository root using the original local [watch partitions](./swing_verification_2026-12-16/REPRODUCE.md) under `Data/research/swing_watch_v1`. Python 3.12, pandas 2.3.2. Deterministic, no sampling or new data download. The combined SHA-256 of the ordered file digests was `6fe00dc8690651ee654b49a17f91f783c2fb87cca24f3a49e1936346e4bfc5b4`. A different vintage requires separate reporting. The probe uses the existing transition logic, including its freshness and expiry assumptions. It verifies behavior against the archive and cannot independently establish feed completeness.

<details>
<summary>Read-only replay and checks</summary>

```python
import json, hashlib
import pandas as pd
from core.decision_state_archive import list_partitions
from scripts.decision_state.swing_watch import MODULES, ROOT

files = sorted(p for m in MODULES for p in list_partitions(
    root=ROOT, module=m, start="2026-11-17", end="2026-12-16"))
print(len(files), hashlib.sha256(b"".join(
    hashlib.sha256(p.read_bytes()).digest() for p in files)).hexdigest())
x = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
assert not x.duplicated(["module","run_id","ticker"]).any()
r = x[x.watch.eq("review")].copy()
assert r.fresh.all() and not r.selected.any() and r.score.notna().all()
events = []
for i, row in r.iterrows():
    keys = json.loads(row.triggers)
    facts = [e for e in json.loads(row.evidence) if e["key"] in keys]
    assert keys and len(facts) == len(set(keys)) == len(keys)
    for e in facts:
        ready = pd.Timestamp(e["ready"])
        assert ready <= row.decision_ts
        events.append((i, row.ticker, e["kind"], e["key"], ready))
f = pd.DataFrame(events, columns=["i","ticker","kind","key","ready"])
r["cause"] = f.groupby("i").kind.agg(lambda v: "+".join(sorted(set(v))))
print(len(x), len(r), r.ticker.nunique(), r.endpoint.dt.date.nunique())
print(pd.crosstab(r.module, r.cause))
print(pd.crosstab(r.module, r.action))
print(f.groupby("kind").agg(links=("i","size"), keys=("key","nunique")))
print("Ticker and endpoint pairs", r.groupby(["ticker","endpoint"]).ngroups)
print("Largest group fan-out", f[f.kind.eq("group")].groupby("key").ticker.nunique().nlargest(3))
print("Story ticker and key pairs", f[f.kind.eq("story")].groupby(["ticker","key"]).ngroups)
print(r.groupby("module").gate_reason.value_counts().groupby(level=0).head(3))
assert r.inference_start.notna().all()
t = f.join(r[["inference_start"]],on="i")
late = t.ready.gt(t.inference_start)
print("All triggers after inference began", late.groupby(t.i).all().sum())

from scripts.decision_state.swing_watch import transition, ET
state, counts = {}, []
v = x[x.fresh & x.score.notna()].sort_values("decision_ts")
assert not v.duplicated(["module","ticker","decision_ts"]).any()
for row in v.itertuples():
    k = row.module, row.ticker
    prior = state.get(k)
    facts = json.loads(row.evidence) if prior or row.selected else []
    now = row.decision_ts.tz_convert(ET)
    if row.selected:
        assert all(pd.Timestamp(e["ready"]) <= now for e in facts)
        # Probe only. The real selected transition below still clears the watch.
        _, label, keys = transition(prior, row._replace(selected=False), facts, now)
        kinds = sorted({e["kind"] for e in facts if e["key"] in keys})
        counts.append((row.module,row.ticker,now.date(),label,"+".join(kinds)))
    state[k], action, triggers = transition(prior, row, facts, now)
    assert action == row.watch and triggers == json.loads(row.triggers)
s = pd.DataFrame(counts,columns=["module","ticker","date","label","kind"])
print(pd.crosstab(s.module,s.label))
print(s[s.ticker.eq("MU")].to_string(index=False))
print(s[s.label.eq("review")].groupby("kind").size())
assert len(s) == 581 and s.label.isin(["retained","review"]).sum() == 352
assert s.label.eq("review").sum() == 39 and len(r) == 3471
```

</details>

## Sources

User-supplied brainstorm, received Dec 17, 2026, private attachment. Internal code, recorded studies and reproducibility details are linked above. No new vendor data were fetched.

- Fengrui Hua et al., [Agentic Quantitative Trading: A Survey of Workflows, Systems, and Evaluation](https://arxiv.org/abs/2608.31041), August 31, 2026, preprint.
- Haochen Luo et al., [QFinZero: A Unified Financial Toolchain for LLM-Based Trading Agents](https://aclanthology.org/2026.acl-demo.7/), ACL System Demonstrations, July 2026.
- Tianyu Fan et al., [AI-Trader: Benchmarking Autonomous Agents in Real-Time Financial Markets](https://arxiv.org/abs/2512.10971), December 1, 2025, preprint.
- HKU Business School, [Testing AI in the Real World – HKU Business School Released AI Agents’ Trading Performance](https://www.hkubs.hku.hk/media/press-release/testing-ai-in-the-real-world-hku-business-school-released-ai-agents-trading-performance/), July 14, 2026, press release.
- NautilusTrader, [Architecture](https://nautilustrader.io/docs/latest/concepts/architecture/), rolling documentation, publication date unavailable.
- Upstream sources for the existing local replay and cited paper audit include Alpaca [News](https://docs.alpaca.markets/us/reference/news-3) and [Account Activities](https://docs.alpaca.markets/us/reference/getaccountactivities-2), [Google News](https://news.google.com/) and Federal Reserve Board [RSS](https://www.federalreserve.gov/feeds/feeds.htm), rolling feeds or undated documentation. See the [original source register](./swing_verification_2026-12-16/README.md#sources) for coverage and provenance limits.
