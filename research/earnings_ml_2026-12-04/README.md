# Earnings reaction and recovery models

## GPU training and management reasons

Open [earnings_gpu_notebook.ipynb](earnings_gpu_notebook.ipynb) in Colab, select **Runtime → Change runtime type → GPU**, and upload `earnings_ml_colab_gpu.zip` from `Data/research/earnings_ml/`. The GPU notebook uses XGBoost 3.2.0 and verifies CUDA by checking the fitted booster's device before training and after every full fit. It exports the fitted pipelines, cohort counts and scores in a results ZIP. The five price targets and fixed original date splits remain available for comparison. The 2024–2025 evaluation is exploratory because that holdout has already been inspected. [Google Colab accelerator setup](https://colab.research.google.com/notebooks/pro.ipynb), [XGBoost 3.2 GPU support](https://xgboost.readthedocs.io/en/release_3.2.0/gpu/index.html).

The structured language comparison adds reasons that management explicitly connects to a guidance statement. It tags demand, pricing and costs, currency, financing, restructuring, timing, policy or transactions. The features preserve management's stated duration as temporary, persistent or unstated and flag explicit interactions with cuts and raises. Currency by itself leaves duration unstated. Each tag can be traced to a passage and the original filing. The rule-based extractor can miss implicit or tabular explanations, and these labels describe management's explanation without judging its reliability. The GPU notebook compares guidance direction against that direction plus stated reasons, then adds broader release language. Optional timestamped transcripts can contribute both reason tags and language on the same covered events.

The new panel contains candidate reason passages for 6,088 of 34,564 releases. Only five pre-open-eligible releases had an explicit cut with a duration tag, and only one was eligible for the 20-session recovery task. This is too sparse to estimate the temporary-versus-persistent cut effect. A reason flag enters a fit only with at least 20 tagged training examples. The next data variant is to hand-label an outcome-blind sample of cut and raise filings by driver and duration, then augment it with time-verifiable calls.

The packaged XGBoost pipeline passed CPU verification on real samples from each of the five price tasks, including artifact reload. The optional transcript arm passed a synthetic-input check, and 53 targeted tests passed. CUDA is unavailable in this workspace, so the full GPU evaluation remains a Colab run.

## Original CPU benchmark

The Colab notebook tests what an earnings release adds to price history and the observed reaction. Use a standard CPU runtime, open [earnings_notebook.ipynb](earnings_notebook.ipynb), and upload `earnings_ml_colab.zip` from `Data/research/earnings_ml/` when prompted. The ZIP contains the event panel and fitting code and requires no market-data credentials. The same notebook can read an extracted kit using the `EARNINGS_KIT_DIR` environment variable. [Colab file upload documentation](https://colab.research.google.com/notebooks/io.ipynb).

## Decision and label

| Task | At decision | Label |
| --- | --- | --- |
| Pre-open | Prior returns, volatility, liquidity, BMO/AMC and release evidence available strictly before the first opening bell | First opening gap above SPY's gap, measured from the previous close |
| Opening selloff | The opening gap is observed and is down at least 5% in the stock | Open-to-close return above SPY's over the same interval |
| Closing selloff | First affected close is observed and at least 5% lower | First future close back to the pre-report close within 5, 20 or 63 sessions |

Opening and closing references are SIP daily bar prices. The open-to-close label is a price diagnostic, with no assumed fill at the opening print. The recovery labels use the existing replay's censoring at the next report, a missing price, or the sample end. Each classifier uses fully observed windows for both classes. The longest horizon therefore estimates recovery on a narrower cohort with longer reporting intervals or better coverage. A survival model would let us retain partially observed windows. [Alpaca historical stock bars](https://docs.alpaca.markets/us/reference/stockbars).

The universe is the intersection of unambiguous before-open/after-close Yahoo reports, matched original SEC earnings exhibits and usable Alpaca SIP bars with trailing 20-session median dollar volume of at least $5M. The liquidity filter uses adjusted price and volume through the prior close. Yahoo's event times and coverage are retrospective and survivorship-shaped. The price panel is the September 25, 2026 cache build with `feed=sip` and `adjustment=all`. The SEC acceptance timestamp gates each release. Retrospective Yahoo EPS surprise and consensus were excluded because the pre-report consensus vintage is unavailable. Every predictor is allowlisted. [Yahoo earnings calendar](https://finance.yahoo.com/calendar/earnings), [SEC investor bulletin on Form 8-K](https://www.sec.gov/investor/pubs/readan8k.pdf#page=2), [2017–2026 earnings replay](../earnings_reversal_2026-12-03.md).

## What the model learns

Each candidate model uses the same rows within its task. The price model uses market and ticker price features and report timing. The guidance model adds revision direction and explicit quarter and annual revision flags. Numerical midpoint changes stay in the panel and enter a fit only with at least 50 observed values in that task's training split. In the initial fit the imputer found some wholly empty columns. The panel had only 13 EPS and 18 revenue revisions, so the final run gates both fields on training coverage. The release model adds TF-IDF words and two-word phrases from results and outlook passages, including demand, margins, cash flow, financing, currency, tariffs and restructuring. The model can learn how those phrases relate to subsequent price outcomes. Calling a particular cut temporary or structural still requires comparing its stated reason, time horizon and figures, and reviewing the evidence against the actual release.

The fixed logistic recipe uses `C=0.3`, seed `20261204`, and at most 15,000 terms per text source. Preprocessing and vocabulary are fitted on 2018–2022 only. The validation period is 2023 and the model holdout is 2024–2025. Label windows are purged at split boundaries. The notebook reports class balance, ROC AUC, average precision, Brier score and log loss, with paired gains and approximate minimum detectable effects from a calendar-quarter bootstrap when there are at least five quarter blocks. The holdout overlaps earlier descriptive studies and was replayed after the numeric coverage fix. Treat the final figures as research evidence and reserve a fresh prospective evaluation for model selection. Trading returns and transaction costs need a separate execution test.

## Results

The packaged notebook ran locally with pandas 2.3.2 and scikit-learn 1.6.1 on 34,564 events across 1,861 tickers. All five tasks trained and scored. The optional transcript comparison passed a synthetic data smoke test. The empirical results use released SEC text. Scores and cohort counts are in `Data/research/earnings_ml/earnings_model_scores.csv` and `earnings_model_coverage.csv`.

| 2024–2025 task | Events | Positive rate | Price AUC | Guidance AUC | Release language AUC | Release language log-loss gain over guidance, 95% CI | Gain MDE |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Initial gap | 9,690 | 50.9% | 0.518 | 0.549 | 0.573 | +0.0010 [−0.0019, +0.0044] | 0.0044 |
| Gap down, then open to close | 1,713 | 49.7% | 0.542 | 0.536 | 0.547 | +0.0022 [−0.0013, +0.0059] | 0.0051 |
| Five-session recovery | 2,317 | 9.5% | 0.740 | 0.734 | 0.732 | −0.0009 [−0.0054, +0.0035] | 0.0062 |
| 20-session recovery | 2,300 | 30.0% | 0.723 | 0.720 | 0.718 | −0.0018 [−0.0076, +0.0048] | 0.0090 |
| 63-session recovery | 684 | 51.8% | 0.733 | 0.736 | 0.728 | −0.0054 [−0.0113, +0.0029] | 0.0103 |

The median SPY-relative opening gap was −2.73 percentage points on 149 explicitly lowered releases and +2.44 points on 924 explicitly raised releases. Guidance improved initial gap log loss by 0.0067 [0.0038, 0.0095] over price history. After the opening selloff, guidance reduced score quality by 0.0029 log-loss units [loss increase 0.0007, 0.0054] versus the price model. After the closing selloff, the observed price path and distance back to the pre-report close drove most of the recovery ranking. The generic release-text model's incremental log-loss gains are unresolved at the displayed MDEs. A testable next variant is comparable guidance ranges from tables and source-backed language labels for demand, cost, FX, financing and restructuring, with a timestamped transcript arm and a prospective holdout.

## Transcript coverage and collection

Nightly and weekly jobs call `collect_news_scope` with the base news adapters, which record transcript headlines but exclude the opt-in FMP source. The dedicated FMP and Forward Guidance transcript caches were empty, and the local environment had no FMP credential. The 1.50 million-row news archive held 7,780 transcript-titled articles and 109 bodies of at least 4,000 characters. A total of 108 of those bodies were exactly 15,000 characters. The saved long bodies were dated April–June 2026 and had no verified publication or first-observed timestamp for the archived body. They fall outside the training and model evaluation periods. A read-only check with the configured Finnhub key returned HTTP 403 from the dedicated transcript-list endpoint. [Finnhub client implementation](https://raw.githubusercontent.com/Finnhub-Stock-API/finnhub-python/master/finnhub/client.py).

The FMP collector now uses its documented stable endpoints, retains full text, captures observation time after retrieving each response, and surfaces missing credentials or HTTP rejection. Its provider call date is the earnings event timestamp. The provider documents a delay after the call and currently lists an Ultimate plan requirement. The opt-in adapter can be verified against the provider once an authorized key is configured. The existing nightly and weekly jobs continue to use their base source lists. [FMP transcript dates](https://site.financialmodelingprep.com/developer/docs/stable/transcripts-dates-by-symbol), [FMP transcript content endpoint](https://site.financialmodelingprep.com/developer/docs/stable/search-transcripts), [FMP access requirements](https://site.financialmodelingprep.com/developer/docs/stable/earnings-transcript-list), [FMP publication timing](https://site.financialmodelingprep.com/insights/platform/api-access/how-fresh-is-fmp-data-understanding-update-timing-across-prices).

Supply the exact released text and its verified publication or first-observed timestamp to run the comparison. The schema is `ticker`, timezone-aware `report_ts`, timezone-aware `transcript_available_at`, and `transcript_text`, with one row per event. A historical fetch today establishes observation today, so an older call only enters a historical decision if separate point-in-time evidence establishes earlier availability.

For a credentialed read-only pilot into a research file, use the opt-in source explicitly.

```bash
.venv/bin/python -m signals.news.main --stage collect --tickers AAPL --start 2026-11-01 --end 2026-12-04 --sources fmp_transcripts --output Data/research/earnings_ml/fmp_transcript_records.parquet
```

## Reproduce the panel

```bash
.venv/bin/python -m signals.events.forward_guidance.ml_export --replay Data/research/earnings_reversal/history_2017_to_2026-09-24.csv --output Data/research/earnings_ml/earnings_event_panel.parquet
```

## Sources

- Google Colab, [External data and local file uploads](https://colab.research.google.com/notebooks/io.ipynb), accessed December 4, 2026.
- Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars), accessed December 4, 2026.
- Yahoo Finance, [Company Earnings Calendar](https://finance.yahoo.com/calendar/earnings), accessed December 4, 2026. The repository archive uses the undocumented bulk endpoint.
- SEC, [Investor Bulletin: How to Read an 8-K](https://www.sec.gov/investor/pubs/readan8k.pdf#page=2), May 2012.
- Financial Modeling Prep, [Earnings Transcript List API](https://site.financialmodelingprep.com/developer/docs/stable/earnings-transcript-list), accessed December 4, 2026.
- Financial Modeling Prep, [How Fresh Is FMP Data? Understanding Update Timing](https://site.financialmodelingprep.com/insights/platform/api-access/how-fresh-is-fmp-data-understanding-update-timing-across-prices), accessed December 4, 2026.
- Google Colab, [Making the Most of your Colab Subscription and GPU runtime selection](https://colab.research.google.com/notebooks/pro.ipynb), accessed December 4, 2026.
- XGBoost, [XGBoost 3.2 GPU Support](https://xgboost.readthedocs.io/en/release_3.2.0/gpu/index.html), accessed December 4, 2026.
- Financial Modeling Prep, [Transcripts Dates By Symbol API](https://site.financialmodelingprep.com/developer/docs/stable/transcripts-dates-by-symbol) and [Earnings Transcript API](https://site.financialmodelingprep.com/developer/docs/stable/search-transcripts), accessed December 4, 2026.
- Finnhub, [Python SDK transcript endpoints](https://raw.githubusercontent.com/Finnhub-Stock-API/finnhub-python/master/finnhub/client.py), accessed December 4, 2026.
