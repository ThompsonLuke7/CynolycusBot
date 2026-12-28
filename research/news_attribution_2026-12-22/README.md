# News ticker attribution: evaluation and the issuer-subject policy (2026-12-22)

**Question.** The news library on the combined server showed many stories attached to
tickers that were only mentioned in passing. How much of the collected news is about
the company it is filed under, and does unrelated news reach trading decisions?

**Verdict.**
- Before this change, about **two thirds of company-tagged news was unrelated** to the
  tagged company: 63-67% in four independent blind samples. The old filter
  (`ticker_relevance`, 2026-12-10) removed almost none of it (59-64% unrelated kept). It
  did not run in the library at all.
- The new policy (`signals/news/subject.py`, issuer-subject@8) counts a news item for a
  ticker only when the **headline names the company as its subject or as a principal
  party**. On the freshest blind sample, scored once with rules frozen before labeling
  (@7), **14% of kept items were still unrelated** (90% range 4-18% at @8). The policy
  **dropped 4% of real company news**.
- The filter is now applied at every place news enters a decision or a display. For the
  live Meta Ranker, filtering changes about half of each top 10 but leaves its overall
  ranking quality unchanged: see [Effect on the live Meta Ranker](#effect-on-the-live-meta-ranker).
- Side finding: the Meta news features have a point-in-time gap. Late-collected articles
  are backfilled into past days, so training saw more news than live decisions could.

Labels are a single reviewer's judgment (Claude, blind to the classifier's verdict), so read
the accuracy as "about 1 in 7 kept items is still noise", not as an exact number.

## What was collected (inventory)

`inventory.py` reads every row of `signals/news/data/processed/news_records.parquet` plus
the live intraday ledger: 1,768,207 rows, snapshot 2026-12-22 01:31 ET (`inventory.json`).

| Source | Rows (all) | First | Last | Kept now, last 30 days |
|---|---|---|---|---|
| google_news_rss | 1,061,542 | 2023-01-02 | 2026-12-22 | 34.5% |
| finnhub | 514,694 | 2023-01-12 | 2026-12-21 | 41.2% |
| yfinance | 127,393 | 2024-08-30 | **2026-10-01 (stopped)** | — |
| SEC forms (4, 8-K, 6-K, 10-Q/K, 424B, S-x, 13D, …) | ~52,000 | 2023-01-03 | 2026-12-21 | 100% |
| clinicaltrials | 6,268 | 2023-01-04 | **2026-06-03 (stale)** | — |
| alpaca_news | 5,580 | 2026-12-09 (in this store) | 2026-12-21 | 96.9% |
| finra_short_spike / cboe_options_flow | 647 / 316 | — | **2026-05-22 / 2026-06-01 (stale)** | — |
| fed_rss | 62 | 2026-04-24 | 2026-12-17 | 0% (market context, by rule) |

Last 30 days under @8 (`current_shares.py` → `current_shares.json`): 351,434 rows, **39.4% kept**.
Why the rest was rejected:
- **Google News:** 46% are quote, chart or option-chain pages (for example "AAL Dec 2026 12.500 call … interactive stock chart – Yahoo
  Finance") and 17% have no subject evidence.
- **Finnhub:** 51% have no subject evidence. Finnhub tags every company an article mentions.

Google is queried as `"{ticker}" stock`, so the symbol appears in every hit by
construction. That's why a symbol match alone proves nothing.

## The policy (issuer-subject@8)

A (ticker, record) pair counts only if:
- **Structured sources** count automatically. These are SEC filings, FINRA short spikes,
  CBOE/yfinance options flow and earnings-call transcripts. clinicaltrials counts only when
  the trial's lead sponsor resolves to the ticker.
- **News sources** (Google, Finnhub, Alpaca, yfinance) need the **headline** to name the
  company, by registered name, a curated alias or a guarded symbol, as the subject of the
  main clause or a principal party (acquirer, target, named partner, rated company). The
  body, URL and provider tags never count.

Rejection reasons (`subject_reason`):
- `reference_page`: quote, forecast or chart pages.
- `roundup`: lists, "stocks to watch", Zacks blog highlights, fund letters.
- `secondary_mention`: supplier, venue, backer, or an executive appointed elsewhere.
- `research_provider`: a broker's call on another company, or its macro outlook.
- `comparison_reference`.
- `foreign_listing` / `foreign_symbol`.
- `fund_vehicle`: for example Eaton Vance trusts under ETN, BlackRock funds under BLK.
- `market_context`.
- `no_subject_evidence`.

Name matching handles:
- punctuation ("T. Rowe", "M/I Homes");
- two-word names ("Southern Company", "HP Inc");
- brands shared with a different registered issuer ("Apollo Medical" vs APO);
- lowercase common words ("flex" vs Flex Ltd, but "lululemon" kept);
- legal-form symbols that collide with company suffixes ("AG", "SE", "SA", "PLC"…).

Rule versions:
- @4 was the Codex draft from 2026-12-21.
- @5-@8 are this session's revisions.

Every revision was frozen by sha256 (`frozen_rules*.sha256`) before the next fresh sample
was drawn and labeled.

## Method

- **Sampling.** Each round is a fresh random sample from the last 30 days, stratified by
  source (Google, Finnhub, Alpaca) × kept/rejected under @4. A round never reuses an earlier
  record or any record Codex labeled (`sample.py`, `confirm_sample.py`). All estimates are
  reweighted by stratum size, so they describe the population, not the sample (`score.py`).
- **Labels.** `LABEL_RULES.md` was fixed before any labeling:
  - 1 = the company is the main subject or a principal party.
  - 0 = it is incidental, a peer, a broker covering someone else, a roundup, a different
    company, a quote page, or a fund.
  - ? = can't tell (excluded).
  Labels come from ticker, name, headline and snippet only, without the classifier's verdict.
- **Rounds.**
  - dev: rules were tuned on it.
  - test: scored once at @5, then used for tuning.
  - confirm: scored once at @6, then used for tuning.
  - final: scored once at @7, then one fix (@8, legal-suffix symbols).
  Only the first score on each round is out-of-sample.

Codex's own labels (`../news_attribution_2026-12-21/`) were scored too. @4 looks
near-perfect on them, but they were labeled while writing @4, so they are in-sample and
are not used here.

## Results

"Unrelated kept" = share of kept items that are not about the company (lower is better).
"Real news dropped" = share of real company news the filter removed (lower is better).

Out-of-sample: each round's first score, with rules frozen before that round was drawn.

| Round (labeled n) | No filter: unrelated | Old filter (12-10): unrelated / dropped | New policy: unrelated / dropped |
|---|---|---|---|
| test (208) | 65.9% | 62.8% / 1.9% | **11.2% / 7.5%** (@5) |
| confirm (177) | 62.8% | 60.5% / 0.0% | **13.4% / 13.4%** (@6) |
| final (177) | 66.6% | 64.5% / 1.5% | **14.1% / 4.3%** (@7) |

Final round by source (@7):

| Source | Unrelated kept | Real news dropped |
|---|---|---|
| Alpaca | 13% | 0.4% |
| Finnhub | 10% | 9.5% |
| Google | 17% | 0% |

Current code (@8) on all rounds (`results_*.csv`, `bootstrap_ci.csv`; in-sample except final,
which saw one fix):

| Round | Unrelated kept (90% range) | Real news dropped (90% range) |
|---|---|---|
| dev | 0.0% | 1.8% |
| test | 1.8% (0.0-5.1) | 1.9% (0.0-5.6) |
| confirm | 0.1% (0.0-0.4) | 3.8% (0.0-10.6) |
| final | 10.7% (4.3-17.5) | 4.3% (0.0-8.7) |

The in-sample rows show the rules fit what they were tuned on. The **final-round numbers
are the ones to believe**: about 1 in 7-10 kept items is still unrelated, and about 1 in 25
real stories is dropped.

The remaining false keeps on the final round:
- quote pages that name the right company;
- venue, advisor and comparison mentions phrased like news ("X joins Y's platform");
- two "AG" symbol collisions (fixed in @8).

## Where the policy now applies

There are two layers:
- **New collections are screened before storage.** This covers the nightly
  `collect_company_news` and the intraday poll. Rejected rows are archived in full, with
  reason and policy version, under `attribution_rejections/` next to the store, so a later
  rule change can re-screen them.
- **Every consumer also re-applies the current policy when it reads.** Records stored
  before 2026-12-22 are left as they were, and readers filter them.

Live decision paths:
- `signals/meta_context/build_news_signal.py`: Meta Ranker news features (all three build
  modes, including `--from-cache`).
- `strategies/multi_ticker_swing/live/catalyst_signal.py`: 30m swing news (that module is
  exits-only since 11-27).
- `scripts/intraday_catalyst_poll.py`: live ledger screening.
- `strategies/intraday_structure/candidate_sources.py` and `decision_context.py`.
- `core/shared_universe/discovery.py` (catalyst discovery).
- `core/swing_watchlist/scan.py` and `signals/group_state/watch_evidence.py` (Swing
  Watchlist).

Displays and research:
- `UI/news_library.py`: the library index is filtered, stamped with the policy version, and
  rebuilt when `subject.py` changes.
- The dynamic themes (`themes/dynamic_theme/stages/step01_build_documents.py`,
  `step02_embed.py`).
- `signals/news/pipeline.py`: collection screening, CSV import, and relation tags in
  `relations.py`.
- `signals/news/live_scoring.py` (CLI only).

Not wired, by design:
- `signals/group_state/context.py`: the group-state shadow, which doesn't trade and has a
  pre-registered series that must not change mid-test.
- `signals/catalysts/pipeline.news_to_catalysts`: CLI-only nervous-system adapter; its
  relation tags now mark non-issuer rows.

## Effect on the live Meta Ranker

The live Meta Ranker (quality and upside bundles, trained on data to 2026-05-14) reads 16
`news_*` features from `news_catalyst_signal.parquet`. News is about 7.5% of model importance.
Meta is trading live (entries open). The next nightly `build_news_signal` run publishes the
filtered features automatically.

`meta_input_shift.py` (`meta_input_shift.json`) rebuilds the signal twice from the same
per-record cache, unfiltered and filtered, so record membership is the only difference. The
unfiltered rebuild reproduces the live file (99.99% of ticker-days identical).

Effect on the stored signal:

| | Unfiltered | Filtered |
|---|---|---|
| News records counted (all history) | 1,701,374 | 53% of that |
| Ticker-days with any news | 337,559 | 270,125 (20% lose all news) |
| Correlation of the day's top catalyst score, on days kept | — | 0.98 |

Effect on Meta's picks, last 60 decisions (2026-11-27..12-21, about 2,800 candidates each):
- The overall ranking barely moves (median Spearman 0.998).
- **About half of the top 10 changes** (mean overlap 54%, worst 10%).
- The top of Meta's list is very sensitive to the news inputs. Re-joining today's
  *unfiltered* file instead of the values stored at decision time changes 42% of the top
  10 by itself (see the point-in-time finding below).

Does filtering make Meta rank better or worse? `meta_ic_check.py` (`meta_ic_check.json`)
covers 164 decisions over 82 trading days, 2026-05-15..09-11. That window is after training
and before the sealed Oct-Nov test, and its 25-bar labels end by about 09-30.

| Metric (per decision, averaged) | Unfiltered | Filtered | Filtered − unfiltered (90% range) |
|---|---|---|---|
| Rank corr. with 25-bar close return | −0.0595 | −0.0595 | 0.0000 (−0.0001..0.0001) |
| Rank corr. with 25-bar max return | +0.2685 | +0.2686 | 0.0000 |
| Rank corr. with trade_quality | −0.0521 | −0.0520 | +0.0001 |
| Top-10 mean 25-bar close return | −0.88% | −0.32% | +0.56 pp (+0.03..+1.08) |
| All candidates' mean 25-bar close return | +0.27% | +0.27% | — |

**Verdict: filtering does not hurt Meta.**
- The ranking-wide numbers are identical.
- The top 10 did a little better with filtered news. That's **Can't tell yet**, though:
  consecutive 25-bar windows overlap, so the 82 days hold only about 7 independent windows.
  The day-block interval above is too narrow. Adjusted for the overlap (×√12.5), it is
  about ±1.9 pp. Telling a +0.5 pp top-10 difference from chance would need about 14× more
  data, roughly 4-5 years of decisions.
- Both versions of Meta's top 10 lost money against the average candidate in this window.
  That matches the 2026-11-03 account post-mortem, and filtering doesn't change it.

**Point-in-time finding (existing, not fixed here).** `news_catalyst_signal` groups records
by publication time, not by when they were collected:
- Comparing the news counts stored in the Meta matrix at decision time with a re-join of
  today's file, 18-64% of rows per week differ in the weeks checked (Sep-Dec 2026). The
  change is mostly upward: articles about day D-1 arrive after the decision and are
  backfilled into D-1.
- So the training matrix saw more complete news than any live decision could.
- The pending retrain kit has no news features, so this matters only while the current
  Meta bundles stay live.
- Next step: aggregate by `available_at`/`observed_at` (as-of decision time), then retrain or
  drop the news block.

Data note: `meta_ranker_matrix.parquet` also holds stray off-clock rows (11:00-16:00 ET, 1-6
tickers each). They are excluded from the checks above.

## Limitations

- **One labeler.** Some calls are judgment calls, for example a supplier named in a
  customer's headline. A second reviewer would tighten the error bars.
- **Small strata.** About 30 labels per source × kept/rejected per round, so each number
  carries a ±5-10 point range.
- **Weighting.** Google dominates the population weights (about 60% of rows).
- **Only the last 30 days were sampled.** Older history (2023-2025, when yfinance was a
  source) was not labeled. The policy is the same, but its error rate there is unmeasured.
- **Headline-only evidence.** A real story whose headline never names the company (common
  in Finnhub's peer-tagged items) is dropped. That's deliberate: dropping a little real
  news costs less than trading on noise.
- **Stale sources, not fixed here.** yfinance stopped on 10-01, clinicaltrials on 06-03,
  and FINRA/CBOE in May/June. Alpaca's archive starts in spring 2026.

## Reproduce

```
.venv/bin/python research/news_attribution_2026-12-22/inventory.py          # ~15 min (old classifier is slow)
.venv/bin/python research/news_attribution_2026-12-22/score.py final        # any of dev/test/confirm/final
.venv/bin/python research/news_attribution_2026-12-22/bootstrap_ci.py
.venv/bin/python research/news_attribution_2026-12-22/current_shares.py
.venv/bin/python research/news_attribution_2026-12-22/meta_input_shift.py <scratch dir>   # ~10 min
.venv/bin/python research/news_attribution_2026-12-22/meta_ic_check.py <same scratch dir>
.venv/bin/python -m pytest -q signals/news/tests/test_subject.py
```

Sample keys and labeled CSVs are local data (git-ignored). The labels (`labels_*.txt`) and
scripts are versioned.

## Sources

No external papers, articles or documentation were used. The rules come from reading the
collected headlines. Data sources (all local stores, pulled by the project's collectors):
- Google News RSS search results;
- Finnhub company-news API;
- Alpaca news API;
- SEC EDGAR filing index;
- ClinicalTrials.gov API;
- FINRA short-sale volume;
- CBOE options flow;
- Federal Reserve press-release RSS;
- the registered-name map in `signals/news/ticker_relevance.py`.

Snapshot: 2026-12-22 01:31 ET.
