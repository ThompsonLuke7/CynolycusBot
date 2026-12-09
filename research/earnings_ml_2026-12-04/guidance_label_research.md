# Guidance extraction and label research — December 4, 2026

## Sources and candidates

- [FinQA](https://github.com/czyssrs/FinQA), Chen et al. (2021), provides expert-annotated numerical questions, evidence and reasoning over financial text and tables. Useful for table-grounded extraction; its labels are not a ready-made guidance revision dataset.
- [Earnings Call Intelligence Platform](https://github.com/Noel-Ann-Roy/Earnings-Call-Intelligence-Platform) describes forward-looking sentence extraction, FinBERT and topic modeling. No repository license was found on the inspected page; accuracy and applicability have not been independently validated.
- [Earnings Call Intelligence](https://github.com/Sonith-Bingi/earnings-call-intelligence) describes deterministic text features and LLM-based guidance extraction. Its reported results are author claims, not reproduced here. No repository license was found on the inspected page.
- [defeat-beta analyst extraction template](https://github.com/defeat-beta/defeatbeta-api/blob/main/skills/defeatbeta-analyst/references/analysis-templates.md) provides a structured extraction workflow with source paragraphs. Its underlying transcript coverage and point-in-time availability need verification.
- [FinCall-Surprise](https://aclanthology.org/2026.acl-long.610.pdf), Shu et al. (2026), describes 2,688 calls with transcripts, audio and slides. It is a potential transcript benchmark, contingent on upstream rights and publication-time verification.
- [FinBERT model card](https://huggingface.co/ProsusAI/finbert), ProsusAI, describes a positive, negative and neutral sentiment model. It does not natively identify a revision, the metric or the reason. Weights carry a noncommercial license.
- [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) describes structured input and output for Claude. An Anthropic API key and Claude executable are configured locally; entitlement, model, rate limits, budget and API execution have not been verified.

## Guidance examples

- Vital Farms, August 7, 2025, raised 2025 revenue to at least $770 million and adjusted EBITDA to at least $110 million. Management attributed the increase to consumer demand and pricing actions. [SEC release](https://www.sec.gov/Archives/edgar/data/1579733/000095017025104561/vitl-ex99_1.htm).
- CAE, November 11, 2026, raised adjusted EPS from $1.21–$1.28 to $1.28–$1.35. It cited the operating outlook, lower financing expense and lower taxes. [SEC release](https://www.sec.gov/Archives/edgar/data/1173382/000117338226000046/cae_q2fy27xex1xpressrelease.htm).
- Honeywell, 2025 Q2, put adjusted EPS in a table from $10.20–$10.50 previously to $10.45–$10.65. The revision follows from comparing table columns. [SEC release](https://www.sec.gov/Archives/edgar/data/773840/000077384025000062/exhibit99-q22025earningsre.htm).
- PVH, 2025 Q3, narrowed non-GAAP EPS from $10.75–$11.00 to $10.85–$11.00. The lower bound and midpoint increased while the upper bound remained unchanged. [SEC release](https://www.sec.gov/Archives/edgar/data/78239/000007823925000084/ex99120253q8k.htm).
- Scotts Miracle-Gro, January 30, 2018, reduced sales outlook due to a slow start while maintaining operating earnings outlook due to expense discipline. The two metrics require separate labels. [SEC release](https://www.sec.gov/Archives/edgar/data/825542/000154638018000003/exhibit991q1f18newsrelease.htm).

## Proposed protocol

1. Draw a stratified, outcome-blind sample from dated SEC exhibit text, including revisions, no guidance, boilerplate and difficult tables. Partition by time and issuer before any model training.
2. Extract individual forecast claims with metric, fiscal period, GAAP basis, unit, old and new ranges, cited text spans, stated drivers and duration. Distinguish explicit duration from unknown. Record sources and acceptance times.
3. Use mechanical extraction for tables, numeric changes and candidate spans. Have Claude independently annotate the original public release and, when needed, the previously available outlook. Validate that quoted spans occur in the supplied documents and that numeric comparisons are consistent.
4. Independently review a sample without price outcomes, adjudicate disagreements, and report per-class precision, recall and abstention, with confidence intervals. Use issuer/time-separated validation; avoid treating either the keyword rules or Claude output as ground truth.
5. Fit a supervised text classifier on reviewed examples. Compare against rules and Claude on the same held-out set. Evaluate the incremental price model with chronological folds and a fresh prospective test. Preserve full report access and audit links.
6. Use clustering to discover recurring unanticipated themes and sample coverage. Manually verify clusters; they do not establish correct labels or predictive value.
