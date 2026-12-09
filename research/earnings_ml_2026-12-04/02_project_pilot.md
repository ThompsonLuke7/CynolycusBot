# Guidance extraction projects and four-release pilot

## Project review

Reviewed repository source locally at pinned revisions. No third-party executable was run except the pure-Python guidance candidate function described below.

- [Earnings Call Intelligence Platform](https://github.com/Noel-Ann-Roy/Earnings-Call-Intelligence-Platform), revision c36eb7fae4a0a2f9a9cf215b581696cbbf896a74. Its guidance.py detects trigger phrases, chooses the first matching metric and uses sentiment keywords. It makes no prior-period numeric comparison, causal attribution, availability check or claim-evidence validation. On the four releases below it emitted 12, 13, 2 and 5 candidate sentences. Candidates included SEC safe-harbor-style content, and Honeywell's mixed table was not parsed into separate metrics. No repository license was present. Its candidate-generation concept overlaps our existing logic. The broad triggers are useful for recall experiments; source copying and the arbitrary optimism score add no validated value.
- [Earnings Call Intelligence](https://github.com/Sonith-Bingi/earnings-call-intelligence), revision 0d18257cb88d3f67727cccdc36cac098e2b52ca9. Its guidance prompt requests a verbatim quote, metric, amount and horizon. It truncates transcripts to the first 3,000 words and does not verify the returned quote against the document. It omits explicit old-versus-new comparisons and causal reason in its schema. No repository license was present. The claim-plus-quote structure is a useful design idea. The reported 46k-call and AUC results are repository claims and were not reproduced.
- [FinQA](https://github.com/czyssrs/FinQA), MIT, supplies expert-annotated financial questions with table/text supporting facts and numerical programs. It is suitable for learning how to verify calculations and cite table evidence. No claim-level earnings guidance classifier was found in the reviewed project description.
- [FinCall-Surprise](https://github.com/Tizzzzy/FinCall-Surprise), revision 36bb82d2298fe61de9d127c14ebda2c7be454136, Apache-2.0 according to the repository and [paper](https://aclanthology.org/2026.acl-long.610.pdf). The paper identifies external sources including Seeking Alpha, EarningsCast and Bloomberg. Check source rights before redistribution. The three JSON files contain 919, 704 and 1,065 records in 2019–2021. Each record has only input, label, mp3_id and ppt_id; there is no ticker, call date or text publication timestamp. The 0/1 label is for next-quarter EPS surprise, not the price-recovery task. Positive labels are 731/919, 609/704 and 944/1,065. Examples include merger and clinical-trial conference calls. Matching by title and year requires independent issuer/date verification; joining to market outcomes at next open is currently infeasible. The text can be a source for outcome-blind language annotation if rights permit, and a separate pilot can investigate exact issuer/event linkage.

## Claude pilot

Four SEC releases were selected from previously discussed challenging examples, not randomly or blind to extraction difficulty. The reference labels were independently derived from the filings before the API calls; they are coarse document labels, with a raise and a cut categorized as mixed. The exact public releases were sent to the configured Anthropic API. The output and token counts are in [claude_pilot_results.json](claude_pilot_results.json), and [01_claude_guidance_pilot.py](01_claude_guidance_pilot.py) reproduces the paid call. The initial request with temperature failed because the configured model does not support that parameter; it was removed and the pilot rerun.

| Filing | Filing-based reference | Existing rule | Claude |
| --- | --- | --- | --- |
| VITL 2025-08-07 | Raised | Raised | Raised |
| HON 2025-07-24 | Mixed, sales/EPS raised and margin cut | No revision detected | Mixed |
| PVH 2025-12-03 | Raised floor and midpoint; other items unchanged | Reaffirmed | Raised |
| SMG 2018-01-30 | Mixed, EPS raised and sales outlook reduced | Lowered | Mixed |

Primary sources: [VITL](https://www.sec.gov/Archives/edgar/data/1579733/000095017025104561/vitl-ex99_1.htm), [HON](https://www.sec.gov/Archives/edgar/data/773840/000077384025000062/exhibit99-q22025earningsre.htm), [PVH](https://www.sec.gov/Archives/edgar/data/78239/000007823925000084/ex99120253q8k.htm), [SMG](https://www.sec.gov/Archives/edgar/data/825542/000154638018000003/exhibit991q1f18newsrelease.htm).

Claude matched all four coarse references versus one for the current rules. All 22 returned quote strings occurred in the supplied text. That verifies quote presence only, not that every reason, range and attribution is correct or exhaustive. One caution is that a lowered cost or tax assumption can be favorable, so numeric direction alone does not establish financial impact. The sample is too small and selected to estimate accuracy or minimum detectable effect meaningfully. The tested next variant is an outcome-blind, stratified audit including no guidance, mixed guidance, implicit changes, separate prior releases, footnotes and table formats; independently annotate individual metrics and reasons before comparing recall, precision, numeric accuracy and quote entailment. Freeze the annotation set and compare identical documents before any stock-price study.

Approximate total usage was 59,830 input tokens and 3,393 output tokens. No trading model was trained in this pilot. The 2024–2025 model holdout has already been inspected in earlier work, so reserve a fresh prospective period to evaluate trading value.

## Sources

- Chen et al., [FinQA repository](https://github.com/czyssrs/FinQA), 2021, MIT.
- Noel-Ann-Roy, [Earnings Call Intelligence Platform](https://github.com/Noel-Ann-Roy/Earnings-Call-Intelligence-Platform), inspected December 4, 2026, license unspecified.
- Sonith-Bingi, [Earnings Call Intelligence](https://github.com/Sonith-Bingi/earnings-call-intelligence), inspected December 4, 2026, license unspecified.
- FinCall-Surprise authors, [repository](https://github.com/Tizzzzy/FinCall-Surprise) and [ACL paper](https://aclanthology.org/2026.acl-long.610.pdf), 2026, Apache-2.0 as stated by authors.
- Anthropic, [Messages API](https://platform.claude.com/docs/en/api/messages), accessed December 4, 2026.
- Vital Farms, [second quarter 2025 results](https://www.sec.gov/Archives/edgar/data/1579733/000095017025104561/vitl-ex99_1.htm), August 7, 2025.
- Honeywell, [second quarter 2025 results](https://www.sec.gov/Archives/edgar/data/773840/000077384025000062/exhibit99-q22025earningsre.htm), July 24, 2025.
- PVH, [third quarter 2025 results](https://www.sec.gov/Archives/edgar/data/78239/000007823925000084/ex99120253q8k.htm), December 3, 2025.
- Scotts Miracle-Gro, [first quarter fiscal 2018 results](https://www.sec.gov/Archives/edgar/data/825542/000154638018000003/exhibit991q1f18newsrelease.htm), January 30, 2018.
