# Outcome-blind guidance extraction audit — December 7, 2026

## Sample and references

Selected 20 records from the 2018–2022 training-period release panel. The sample uses seed 131 and four events from each existing rule output: raised, lowered, mixed, reaffirmed and no revision detected. Selection used ticker, report time, source and the rule's stratum. Price outcomes were not used. This deliberately stratified sample does not estimate whole-market class frequencies.

Fourteen target claims in 14 releases were manually annotated from source text and frozen in [reference.json](reference.json) before Claude ran. The other six documents were sent to Claude but are not scored against a reference. Each reference identifies a metric, revision type and literal supporting text. This is an initial single-reviewer sample. The reviewer knew the rule-output stratum and the full releases. There is no independent second reviewer or exhaustive inventory of all claims.

Claude received each full decoded SEC exhibit, with no ticker, reference labels, stock prices or price outcomes in the prompt. It returned metric, period, accounting basis, old/new forecasts, revision, reason, duration and evidence quotes. Predictions were saved separately per report with source text SHA-256, model and token usage. Claude's labels are candidate annotations. The [extraction code](02_claude_extract.py) calls a paid API.

## Results

The manual review matched one target metric per frozen reference. Claude classified 14/14 target directions correctly. The unadjusted Wilson 95% interval is 78.5%–100%; it assumes independent cases and does not correct for the nonrandom strata or the single reviewer. The sample cannot measure claim-level recall across each document, identify false positives, validate all values or establish generalization. The existing mechanical rule returns one document label, so it cannot fairly represent multiple metric-level revisions in this comparison. Its outputs are retained in [review.json](review.json).

Across all 20 documents, Claude produced 154 claims and 29 nonempty reasons. The claim quote was byte-for-byte present in 123 of 154. A mechanical whitespace-tolerant search matched all 154 to the original decoded filing, with 145 unique and nine ambiguous matches. All 29 reason quotations matched after whitespace normalization, with 28 unique. Span matches show the model supplied words from the source. They do not prove those words support its classification. Matches and zero-based offsets are saved in [evidence_spans.json](evidence_spans.json); the source hash guards against a different version. The reusable [evidence_spans.py](../../../signals/events/forward_guidance/features/evidence_spans.py) retains all matches and rejects invented quotes.

Among six target claims with a manually recorded reason, four Claude summaries captured the specified reason and two were incomplete. ANGO identified macroeconomic margin pressure but omitted the stated labor and inflation details in the reason summary. TTC included demand and cost pressures but omitted the productivity initiatives recorded by the reviewer. This is a qualitative inspection of six examples, not an estimate of reason-classification accuracy. Unknown or partial reasons remain reviewable rather than being treated as labels.

The 20 requests used 398,685 input tokens and 45,942 output tokens. All responses ended normally. The original API call was unavailable in the sandbox and succeeded with the approved network override. Historical labels were not evaluated against market returns here.

## Second-pass source review

A separate Claude call inspected each candidate claim with the complete, hash-verified source. It screened 154 claims, classifying 150 as supported and four as uncertain. For the 29 stated reasons, it marked 26 supported, two uncertain and one unsupported. These are same-model screening judgments and do not independently establish accuracy. Codex manually inspected the seven claims flagged on any dimension against the source in [manual_flag_review.json](manual_flag_review.json). Independent human annotation and exhaustive review of the remaining candidates are still outstanding.

The review identified three instances where a general corporate headline was treated as the reason for an individual CDP forecast. Its Nareit FFO range moved from $1.73–$1.77 to $1.74–$1.76, keeping the midpoint at $1.75. The initial candidate called it mixed. The mechanistic range helper now identifies it as narrowed and calculates the separate midpoint change. For GOLF, the release withdrew all guidance but the original candidate added an unsupported list of specific metrics. Two LUMN reconciliation components need abstention because the release says the GAAP component ranges should not be understood as guidance. The reviewer also incorrectly flagged FCX's four-year forecast horizon as evidence of the duration of a stated reason; its reason duration is unstated.

A second extraction of the four flagged releases returned source-backed corrections or abstentions consistent with those seven manual decisions. This is an iterative test on cases selected for errors, not an independent quality estimate. One first response had malformed JSON and was retried. The semantic screening used 411,335 input and 27,066 output tokens. Valid correction responses used 140,630 input and 4,451 output tokens. Token usage for the malformed response was not captured.

The [outcome-blind review queue](review_queue.csv) contains all 154 candidate claims, model screening, original source links and span offsets. Each row is marked `unreviewed` by a human; model screening and Codex's manual source inspection are not independent human labels. The seven manual decisions and corrected model responses are preserved without replacing the original predictions. Historical documents must be available by the decision timestamp before their text can be used as market features.

## FinCall-Surprise feasibility

The public [FinCall-Surprise repository](https://github.com/Tizzzzy/FinCall-Surprise) contains 2,688 transcript records from 2019–2021. The [paper](https://aclanthology.org/2026.acl-long.610.pdf) and repository state Apache-2.0, and the paper identifies several upstream sources including Seeking Alpha, EarningsCast and Bloomberg. Upstream rights require review before redistributing text.

The existing mechanical extractor was run across the downloaded text. It identified revision language in 741 records and candidate reason language in 798; these are unreviewed keyword matches, not correct-label counts. It found no explicitly tagged temporary or persistent guidance cut. Among the 2,688 texts, a date appeared within the first 1,000 characters in 279, and an earnings-related word appeared in the first 1,500 characters in 2,187. Sample records include merger, clinical-trial and investor-day events. The JSON records have no issuer ticker, event date or transcript publication timestamp. A scan of the local news archive found zero same-year earnings/transcript headline URLs sharing an apparent call ID. No transcript was matched to a market decision or imported into the price model.

## Next testable variant

Construct a larger human-reviewed corpus with independent second review and a held-out issuer/time split. Include all claims for each sampled document, including initial, unchanged, mixed and no-guidance cases. Annotate metric, period, accounting basis, numeric old/new bounds, reason spans and duration, and review the nine ambiguous source matches. Add comparable preceding releases only when their availability predates the decision. Measure claim-level precision and recall, range accuracy, supported-reason precision and recall, reason completeness, source-span uniqueness and abstention with confidence intervals. Use the reviewed examples to train and evaluate a supervised model, then assess incremental price prediction against the price-only baseline on a fresh prospective period. Fourteen reviewed target claims are insufficient to train and independently evaluate the requested classifier.

For FinCall, the next test is a separately reviewed issuer/event linkage sample using exact primary-source announcements and a confirmed text publication or observed timestamp. Its EPS-surprise labels must remain separate from our recovery labels. If these identifiers cannot be established, use it only for language extraction evaluation where redistribution rights permit.

## Sources

- Shu et al., [FinCall-Surprise repository](https://github.com/Tizzzzy/FinCall-Surprise), revision 36bb82d2298fe61de9d127c14ebda2c7be454136, and [ACL 2026 paper](https://aclanthology.org/2026.acl-long.610.pdf), 2026.
- SEC, earnings release exhibits identified by source URL and accession in [reference.json](reference.json), acceptance timestamps from the local SEC exhibit manifest. Source documents are cached under `Data/raw/sec_earnings_releases`.
- Anthropic, [Claude Messages API](https://platform.claude.com/docs/en/api/messages), accessed December 7, 2026. Model, input and output token counts are stored per prediction.
- NIST, [Confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm), Engineering Statistics Handbook, accessed December 7, 2026.
