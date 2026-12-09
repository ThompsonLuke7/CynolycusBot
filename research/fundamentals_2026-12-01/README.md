# Fundamentals module: research, data feasibility, first test (2026-12-01)

**Question (user):** build a fundamentals module. P/E is not a blanket signal (a low P/E on cyclical memory
stocks is a warning, not a bargain), and free cash flow is good "but not always". Find the ratios that
represent value in each situation, and whether their levels and changes relate to how the STOCK does, not
just the company. Use them to tell which companies hold up in corrections and which are too weak to survive.
Later, combine them with catalysts and macro, attribute a stock's move to its parts, and keep our own price
target.

## 0. Do we already have a fundamentals module?

**No.** There is a point-in-time data loader and one prior test, but no module, no features in any live
model, and no balance sheet, cash flow, share count or valuation data.

| What exists | Where | State |
|---|---|---|
| SEC XBRL loader, as first reported, `available_at` = filed date | `signals/events/sec_fundamentals.py` (4 tests) | 6 income-statement metrics only (revenue, COGS, gross profit, operating income, net income, diluted EPS). 600,704 facts, 2,528 companies, periods to 2026-08. |
| Raw SEC companyfacts JSON | `Data/raw/sec_companyfacts/` (2,950 CIKs, 479 MB) | Today's universe only. Holds every us-gaap tag, so balance sheet and cash flow need extraction, not a new fetch. |
| 8-K Item 2.02 earnings press releases | `signals/events/sec_earnings_releases.py`, `Data/raw/sec_earnings_releases/` (799 MB) | Text, used once for guidance tone (long-horizon study 11). |
| Earnings calendar (EPS estimate, reported, surprise) | `signals/news/data/processed/ticker_earnings_calendar.parquet` | Yahoo consensus, possibly not point-in-time. See the refresh trap in memory. |
| Raw (unadjusted) daily bars, SIP | `Data/research/bars_1m_ext_sip_adj/daily_raw/` | 7,852 PIT symbols, 2016-01 .. 2026-11. Verified unadjusted (NVDA $1,208.88 → $121.79 across the 2024-06-10 split). Needed for market cap. |
| Yahoo profile snapshots (marketCap, sector) | themes pipeline | Current values only, not point-in-time. Not usable for history. |
| Prior fundamentals tests | `research/long_horizon_discount_2026-09-25/` (Parts 2, 3, 8) | See section 5. |

## 1. What the literature says, and what it means for us

Sources were checked this session. Where a search did not confirm a commonly quoted number, the number is
left out.

1. **Most published "anomalies" are smaller than reported, or gone.** Hou, Xue and Zhang (2020) re-ran 452
   anomalies with NYSE breakpoints and value weighting: 65% fail |t| ≥ 1.96 and 82% fail the multiple-testing
   hurdle of 2.78 ([RFS](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html),
   [NBER](https://www.nber.org/papers/w23394)). McLean and Pontiff (2016): across 97 predictors, returns are 26%
   lower out of sample and 58% lower after publication
   ([JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)). **For us:** screening 100
   ratios will produce false positives. Use a t ≥ 3 hurdle, a validation/test split, and shuffled controls.
2. **At short horizons, price beats fundamentals.** Gu, Kelly and Xiu (2020), the main ML-on-characteristics
   study: every method converges on momentum, liquidity and volatility as the dominant predictors
   ([NBER](https://nber.org/papers/w25398)). This matches our long-horizon study, where 12-1 momentum beat
   every fundamentals arm. **For us:** fundamentals belong at 3-12 month horizons and in risk/exclusion
   roles. They will not rescue the 30-minute or 4H modules.
3. **What has held up best is profitability and cash, not cheapness.**
   - Gross profits / assets has about the same predictive power as book-to-market, and works among large caps
     ([Novy-Marx 2013, JFE](https://www.nber.org/papers/W15940)).
   - Cash-based operating profitability (operating profit with accruals removed) beats accrual-based
     profitability and absorbs the accruals anomaly ([Ball, Gerakos, Linnainmaa, Nikolaev 2016,
     JFE](https://econpapers.repec.org/RePEc:eee:jfinec:v:121:y:2016:i:1:p:28-45)). This is the precise version
     of "free cash flow is good, but not always": cash earnings matter, and earnings that are not backed by
     cash are the warning sign.
   - Quality minus junk (profitable, growing, safe, high-payout firms) earns positive risk-adjusted returns,
     and **QMJ returns are high during market downturns**
     ([Asness, Frazzini, Pedersen 2019](https://papers.ssrn.com/abstract=2312432)). This supports your
     correction-resilience idea directly.
4. **"Too weak to survive" is real, and the market underprices it.** Firms with high leverage, low
   profitability, low cash, poor past returns and high volatility are more likely to fail. Their stocks have
   earned anomalously LOW returns since 1981, despite higher risk
   ([Campbell, Hilscher, Szilagyi 2008, JF](https://www.nber.org/papers/w12362)). **For us:** a distress score
   is the best-supported use of fundamentals as an exclusion filter. It also matches our own finding that
   loss-making "pump" names lose −4.8% per period (section 5).
5. **How a company funds itself predicts returns.** Net share issuance (dilution) predicts lower returns, more
   significantly than size, value or momentum alone, post-1970
   ([Pontiff, Woodgate 2008, JF](https://ideas.repec.org/a/bla/jfinan/v63y2008i2p921-945.html)). High asset
   growth predicts lower returns ([Cooper, Gulen, Schill 2008](https://econpapers.repec.org/RePEc:bla:jfinan:v:63:y:2008:i:4:p:1609-1651)),
   though later work ties much of that to issuance and delisting returns.
6. **Fundamental momentum drives price momentum.** Earnings surprises largely subsume price momentum in
   cross-sectional regressions, and controlling for past price makes earnings momentum less crash-prone
   ([Novy-Marx 2015](https://www.nber.org/papers/w20984)). **For us:** the *change* in fundamentals (your
   "deltas") is likely worth more than the level. But our study 07 found no post-earnings drift in liquid
   names: the market prices the report within days.
7. **Plain value has been weak since 2007, partly because book value misses intangibles.** Capitalising R&D
   and 30% of SG&A would have added about 2.2%/yr to the value factor and shortened its drawdown
   ([Arnott, Harvey, Kalesnik, Linnainmaa 2021](https://scholars.duke.edu/publication/1472748)). **For us:**
   P/B is wrong for software, pharma and brands. Use intangible-adjusted book, or no book at all, there.
8. **Context decides which ratio works. This is your core point, and it is well supported.**
   - Book-to-market's power is mostly *within* industry: compare a company with its peers, not with the
     market ([Asness, Porter, Stevens 2000](https://www.aqr.com/Insights/Research/Working-Paper/Predicting-Stock-Returns-Using-IndustryRelative-Firm-Characteristics)).
   - Different scorecards work in different groups: Piotroski's F-score picks winners among cheap stocks, and
     Mohanram's G-score among expensive growth stocks. Both are contested in recent data.
   - Damodaran's sector mapping: P/B for banks (capital is regulated on book), EV/EBITDA for capital-intensive
     firms, revenue multiples for young loss-makers, P/CF (FFO) for REITs, and **P/E on normalised earnings for
     cyclicals** ([NYU notes](https://pages.stern.nyu.edu/~adamodar/pdfiles/eqnotes/relchoic.pdf)).
   - **Cyclical P/E inversion** (your memory-stock example): memory makers have traded at 3-8x trailing
     earnings at cycle peaks, and the price kept falling while earnings fell
     ([LiveWire](https://www.livewiremarkets.com/wires/micron-at-6x-earnings-value-trap-or-value-steal),
     [Motley Fool](https://www.fool.com/investing/2026/07/09/explainer-why-micron-looks-cheaper-than-it-actuall/)).
     This is practitioner evidence. **No peer-reviewed backtest was found**, so experiment 01 tests it.
9. **A great company is not the same as a great stock.** The "unexcellent" companies from *In Search of
   Excellence* beat the "excellent" ones by ~11%/yr over 1981-85, because excellence was already in the price
   ([Clayman 1987](https://rpc.cfainstitute.org/research/financial-analysts-journal/1987/in-search-of-excellence-the-investors-viewpoint)).
   That study has its own survivorship problem. **For us:** your instinct is right. Quality only pays when
   it is not already priced in, so every quality test must also control for valuation.

## 2. Catalogue: ratios and their changes, by family

Coverage = share of active SEC filers with the input in 2024 (section 4). "Deltas" for every metric: the
level, the year-over-year change, the acceleration (change of the change), the gap to the company's own
5-year mean, and the rank within its industry.

| Family | Metrics | When it is the right lens | Inputs / coverage |
|---|---|---|---|
| **Valuation** | earnings yield (E/P), normalised E/P (5y avg earnings), FCF yield, EV/EBITDA, EV/Sales, P/B, P/tangible book, shareholder yield (dividends + buybacks − issuance) / mcap | E/P and FCF yield for mature, stable firms; normalised E/P or P/B for cyclicals; EV/Sales for loss-makers; P/TBV for banks | net income ~100%, CFO 100%, capex ~85%, D&A ~84%, equity ~99%, debt ~69%, shares 86-97% |
| **Profitability** | gross profit / assets, operating margin, ROE, ROIC, cash-based operating profitability | Everywhere except banks and insurers (no gross margin). GP/A is the best-documented single metric. | gross profit or COGS ~59% (banks, REITs, insurers have none), operating income ~80% |
| **Growth** | revenue YoY, acceleration, EPS growth, margin change, deferred-revenue growth | Growth stocks; acceleration matters more than level | revenue ~90%, deferred revenue ~48% |
| **Earnings quality** | accruals = (net income − CFO) / assets, CFO / net income, SBC / revenue, change in receivables days and inventory days | A warning layer for everyone. Rising inventory days is the memory/semis cycle-turn tell | SBC ~95%, receivables ~60%, inventory ~51% |
| **Capital allocation** | net share issuance, asset growth, capex / D&A, R&D intensity, buyback yield | Dilution is a negative everywhere; capex/D&A separates "investing for growth" from "harvesting" (the FCF caveat) | buybacks ~65%, R&D ~44% |
| **Balance sheet / distress** | net debt / EBITDA, interest coverage, current ratio, cash runway (cash / burn), Altman Z, a Campbell-Hilscher-Szilagyi-style failure score | Survival filter, most important in corrections and for loss-makers | current assets/liabilities ~80%, interest expense ~65-75% |
| **Stability / cyclicality** | std of operating margin, std of revenue growth, margin vs its own 5-year mean | Classifies the company (cyclical vs steady), which then decides which valuation lens applies | derived from the above |
| **Sector-specific** | banks: P/TBV, ROTCE, net interest margin, efficiency ratio, provisions; REITs: P/FFO (FFO ≈ net income + real-estate D&A − gains on sale); insurers: combined ratio; SaaS: rule of 40; memory/semis: inventory days, margin vs mid-cycle; energy: EV/EBITDAX | Only within the sector | Mostly computable from XBRL tags. **Not in XBRL:** same-store sales, net revenue retention, oil reserves, book-to-bill (in press-release text at best) |

## 3. Which lens for which company

This is the hypothesis set for Phase 2. Every row is a claim to test, not a rule to wire.

| Situation (classified point-in-time from the data) | Lens most likely to carry signal | Lens that misleads there |
|---|---|---|
| Young, loss-making, growing fast | EV/Sales vs growth, gross margin trend, cash runway, dilution | P/E (undefined), P/B |
| Profitable growth | GP/A, revenue acceleration, rule of 40, SBC-adjusted FCF | Trailing P/E (looks expensive by design) |
| Mature, stable | FCF yield, E/P, ROIC, shareholder yield | Revenue growth |
| Cyclical (memory, autos, chemicals, steel, energy, homebuilders) | normalised E/P, P/B, margin vs mid-cycle, inventory days | **Trailing P/E: lowest at the peak** |
| Banks | P/TBV vs ROTCE, provisions trend, deposit costs | EV-based multiples, gross margin |
| REITs | P/FFO, leverage, payout coverage | P/E (depreciation distorts it) |
| Distressed (any sector) | interest coverage, runway, failure score | Every valuation multiple ("cheap for a reason") |

## 4. Data feasibility (checked before building, per AGENTS.md)

`00_xbrl_coverage.py` scanned the cached companyfacts (2,949 CIKs, 47 s; output `00_results.txt`). Its lag
table counts every re-reported comparative figure. The as-first-reported lag in the existing parquet is the one
that matters: median 38 days after quarter end, 75th percentile 53.

- **Balance sheet, cash flow and share counts are present for most companies, 2012 onward.** Share of active
  filers with each input, 2024: total assets 100%, equity 99%, cash 99%, CFO 100%, SBC 95%, diluted
  share count 97%, capex 85%, D&A 84%, current assets 80%, operating income 80%, long-term debt 69%,
  buybacks 65%, gross profit or COGS 59%, inventory 51%, R&D 44%. In 2010 cover-page share counts drop to
  51%: XBRL was phased in 2009-2011, so **the usable fundamentals history starts around 2011-2012.**
- **Cash-flow items arrive as year-to-date sums.** For 11-29% of company-years the quarter must be
  derived by differencing (Q2 = 6-month − Q1). Balance-sheet items are instants (no start date), which the
  current loader drops. Both need code in `sec_fundamentals`; neither needs a new fetch.
- **Survivorship gap: dead companies have no fundamentals.** The PIT universe has 11,267 stocks; 5,603
  stopped trading before 2026-09, and **1% of them map to a CIK** (the SEC ticker map lists current tickers
  only). 1,433 of the dead names were meaningfully liquid. Fix: SEC Financial Statement Data Sets (free
  quarterly bulk files, every filer since 2009, including dead ones, with SIC industry codes) or CIK lookup
  by company name. This is required before any "which companies survive" result can be trusted, because the
  companies that did not survive are exactly the ones missing.
- **Prices: 2016+.** Alpaca bars start in 2016, so the joint fundamentals + price panel is ~10 years (2016-12
  to 2026-09, Oct-Nov 2026 sealed). It contains four market-wide corrections for validation (2018-Q4, 2020-Q1,
  2022, 2025-04) plus sector-level ones (regional banks 2023, energy 2020, semis 2022).
- **40 years is not possible with free data.** XBRL starts in 2009. A 40-year point-in-time panel needs
  CRSP/Compustat (paid, academic). The ~10 years we have gives about 120 monthly cross-sections. That is
  enough for 1-6 month tests, but only ~3 independent memory cycles and ~4 market corrections, so
  cycle-level and correction-level claims will be underpowered. Every result reports its MDE.

## 5. What this repo already learned (long-horizon study, 2026-09/10)

- **Income-statement quality gates added nothing** (revenue growth > 10%, gross margin ≥ 40%, profitable or
  improving), as a filter or as ML inputs. Fundamentals-only ML top-20: −0.1% [−6.0, +5.8] at 126 days.
  Reported growth is priced in, and the gated set was the 2021-22 growth-crash cohort.
- **Profitability splits the "pump" names.** Loss-making names that had doubled: −4.8% per period vs every
  other pick [−8.8, −1.2]. Profitable pumps (SNDK, MU, WDC, LITE, STX) +7.6% in the last year. This is real at
  the pick level and too small to measure at the portfolio level.
- **A miss the market shrugs off keeps losing** (t −3.9 / −4.3 at 63/126 days): an exclusion filter.
- **No long-side post-earnings drift in liquid names.**
- **Untested so far:** valuation of any kind (no market cap existed), balance sheet, cash flow, dilution,
  distress, sector-conditional lenses, industry-relative ranks, and correction resilience as the outcome.

## 6. Universe: why not "the top 100 performers of the last 40 years"

Choosing companies because their stock did well, then asking what their fundamentals looked like, finds
"good fundamentals → good returns" even if fundamentals predict nothing. The selection already used the
answer. It also leaves out every company that looked just as good and then failed, which is the exact
question you want answered ("too weak to survive"). The current-universe list has a milder version of the
same flaw (today's survivors).

**Decision:** use the point-in-time universe (`Data/research/pit_universe`): every stock that was liquid at
each date, including those that later died, once their fundamentals are mapped (section 4). "Does better than
its peers" is then measured against all peers that existed at the time. Until the dead names are mapped,
results are labelled survivor-shaped, with the direction of the bias stated.

## 7. Experiment 01: does a low P/E mean the opposite for cyclicals?

Script `01_cyclical_pe.py` (hypotheses fixed in its header before the run), results `01_results.txt`, panel
`Data/research/fundamentals/exp01_cyclical_pe_panel.parquet`.

**Setup.** 104 month-ends, 2017-01 .. 2025-08. Universe: the top 1,000 by liquidity among the 1,652 companies
with SEC data. Market caps are point-in-time and match public figures within 1-3% (AAPL $2.33T at 2020-12;
GOOGL $2.35T and MU $95B at 2024-12; slightly high because the share count is diluted). Outcome: forward
3/6/12-month return minus the date's median. Survivor-shaped: no forward return is missing, because every
company in the set still trades.

Rank IC with forward excess return. A negative IC means the cheaper stocks did worse.

| Test | How "cyclical" is measured | Result [95% CI] | MDE |
|---|---|---|---|
| **P1** (primary, 12m): IC(E/P) in the most cyclical third minus the least cyclical third | std of quarterly margin (pre-registered) | −0.026 [−0.063, +0.014] | 0.055 |
| S3: the same at 3m / 6m | same | −0.025 [−0.068, +0.016] / −0.020 [−0.068, +0.033] | 0.060 / 0.072 |
| R1 (12m) | std of revenue growth | +0.014 [−0.066, +0.087] | 0.109 |
| E1 (12m, **post-hoc**) | std of trailing-12-month margin over 5 years | −0.027 [−0.053, +0.006] | 0.042 |
| S1: normalised E/P minus trailing E/P, most cyclical third (12m) | pre-registered / E1 | +0.031 [−0.021, +0.087] / +0.031 [−0.015, +0.075] | 0.077 / 0.065 |
| S2: margin above its own 5-year mean, most cyclical third (12m) | pre-registered / E1 | −0.023 [−0.063, +0.018] / −0.019 [−0.044, +0.006] | 0.058 / 0.036 |

In return terms (E1, 3 months): among the most cyclical third, the cheapest fifth by P/E trailed the most
expensive fifth by 1.6% [−3.6, +0.1]. Among the least cyclical third it led by 1.0% [−0.5, +2.6].

**Reading**
1. **Not confirmed. This is "not measurable at this power", not "no effect".** Every test except R1 has the
   predicted sign: a low P/E is worse news for cyclicals than for steady companies, normalised earnings beat
   trailing earnings for cyclicals, and margins running above their own average come before lower returns. But
   no CI excludes zero, and the effects (IC 0.02-0.03) are smaller than the MDE (0.04-0.06). All tests use one
   dataset, so the matching signs do not confirm each other.
2. **The pre-registered cyclicality measure was wrong. It measured seasonality.** Its "most cyclical" third was
   Intuit (tax season: quarterly margin −3% to +46%), utilities (weather), Vail (ski season) and insurance
   brokers. The post-hoc fix (E1) removes seasonality but picks up one-off charges: Gilead, Vertex and Boston
   Scientific acquisition write-offs, and META's 2022 cost cycle. Those sit next to real cyclicals (MU, FCX, CF,
   EOG, LPX, WLK, AMD, MCHP). Revenue-growth volatility mostly flags energy, chemicals, steel and financials,
   and shows nothing. **A label derived from the numbers is too noisy. Cyclicals should be classified by
   industry.**
3. **Plain value barely worked even for steady companies.** IC(E/P) in the least cyclical third was +0.00 to
   +0.03, with every CI including zero. This is consistent with value's weak decade (section 1, item 7).
4. **Survivorship biases this test against the hypothesis.** Cyclicals that peaked on a low P/E and then
   failed are missing, so the result is conservative.

**MU, illustration only** (one company, about 3 cycles; full table in `01_results.txt`):

| Month-end | Trailing P/E | Margin vs its 5y mean | Next 12m vs median |
|---|---|---|---|
| 2018-05 | 7.1 | +24 pp | −42% |
| 2019-02 | 3.3 | +25 pp | +29% |
| 2020-05 | 23.6 | −10 pp | +23% |
| 2022-02 | 13.6 | −3 pp | −29% |
| 2023-05 | 46.3 | −23 pp | +66% |
| 2024-11 | 141 | −4 pp | +144% |
| 2025-05 | 22.7 | +12 pp | +918% |

The rule of thumb gets MU's big turns roughly right: sell at a single-digit P/E in early 2018, buy at a huge or
undefined P/E in 2023-24. But it was early or late by 2-4 quarters. In early 2019 the P/E was 3 and the stock
had already halved, so it rose. And in 2025 the AI memory boom turned above-average margins into a +900% year,
the opposite of what the rule predicts. A rule of "cyclical at peak margins = sell" would have missed the
biggest winner in the sample. The 2026-10/11 fall is in the sealed test window and is not used here.

**Next testable variant**
1. Classify cyclicals by industry, fixed before looking, using SEC SIC codes: semiconductors/memory, autos,
   steel, chemicals, oil & gas, metals and mining, homebuilders, airlines, paper and forest products.
2. Include dead companies (section 4), which removes the conservative bias.
3. Pre-register the interaction the MU table suggests: low P/E with margins above average while the price is
   still near its high (sell), versus a low P/E after the price has already fallen more than 40% (no longer a
   sell).

Power will not improve much. Ten years holds about three memory cycles, and industries' cycles move together
with the economy. Pooling more cyclical industries gives more companies, but not more independent cycles.

## 8. Plan

*Status 2026-12-02: steps 1-3 done; results and revised next steps in sections 9-13.*

Fundamentals are a new workstream at the user's request, not on the current roadmap. They do not block the
retraining plan. The natural connection is the retraining framework's context-block pattern: a PIT
fundamentals block can become its own ablation arm, with the same fixed keep rule as arm X.

1. **Data layer** (`signals/events/sec_fundamentals.py`, with tests): balance-sheet instants, cash flow with
   YTD differencing, share counts, the extra income items in section 2; SIC codes; dead-company CIK mapping
   via the SEC bulk data sets; a PIT market-cap/EV series from raw prices. Validate: coverage, lag, and
   market caps against public figures.
2. **Single-ratio screen**: each metric × {level, YoY change, acceleration, vs own 5y mean, industry rank} ×
   {1, 3, 6, 12 month} forward excess return, monthly rank IC, within each section-3 situation. Validation
   2017-2024, t ≥ 3 hurdle, shuffled-label control, MDE on every null. Decisions from 2025-01 are held out
   as the screen's test set (experiment 01 has already seen 2025 for E/P × cyclicality, so that pair is
   validation-only). Oct-Nov 2026 stays sealed project-wide.
3. **Correction resilience**: outcome = drawdown relative to peers during market and sector corrections, plus
   downside beta over all down months (more independent observations than four episodes). Candidates: QMJ
   quality, the distress score, leverage, cash runway, earnings quality.
4. **Combine and attribute**: a model over fundamentals + technicals + catalysts (earnings dates, the
   miss-and-shrug flag, press-release tone, macro sensitivities such as rate and oil beta), compared against
   12-1 momentum. Per-stock attribution with SHAP values: "this stock's score is +x from valuation, +y from
   momentum, −z from its balance sheet".
5. **Our own price target**: a within-sector regression of the right multiple on its fundamentals (e.g.
   EV/Sales on margin, growth, risk; Damodaran's method) gives a fair multiple and an implied price. The test
   is whether the gap between price and fair value predicts the next 3-12 months. It is a target only if it
   does.

## 9. Data layer built (2026-12-01/02)

| Piece | What it does | Check |
|---|---|---|
| [`sec_fundamentals.py --extract-pit`](../../signals/events/sec_fundamentals.py) | 17 income/cash-flow items as quarters (10-Q cash flow is year-to-date, so Q2 = H1 − Q1 etc.), 16 balance-sheet items, diluted/basic shares; as first reported, `available_at` = SEC filed date. Writes `sec_pit_facts.parquet` (5.47M rows, 6,242 filers). `sec_quarterly_facts.parquet` (long-horizon study) is untouched. | 9 unit tests. On 250 random filers, rebuilt quarters equal the directly reported quarter exactly 86-90% of the time and within 1% 94-97% (revenue, net income, CFO, capex); the rest are mostly restatements between filings. |
| [`sec_ticker_history.py`](../../signals/events/sec_ticker_history.py) | Maps every PIT stock, dead ones included, to its SEC filer. Dead stocks: EDGAR full-text search for the quoted symbol in 10-K/10-Q/20-F text while it traded, then a candidate must have stopped filing near the last trade, still list the symbol, or be a rename to a live ticker. SIC industry from SEC submissions. | Dead stocks mapped: 2,316 of 3,432 (67%, was ~1%). A name audit before the guards found 6% of named older stops and 21% of named recent stops pointed at the wrong filer; guards for recent stops and name agreement were added. The error rate for unnamed stocks cannot be measured; expect a few percent. SIC known for 99% of mapped filers (current code, not PIT). 9 unit tests. |
| [`02_build_panel.py`](02_build_panel.py) | Monthly PIT panel, 2016-03..2025-08: fundamentals visible only after filing, market cap from the filing-date anchor, EV, ~45 ratios, price features (Frazzini-Pedersen-style beta, 1y vol, 12-1 momentum), forward returns with delisted names held at last close (pessimistic variant: distressed stops = −100%). Universe = top 1,000 by liquidity among ALL PIT stocks, ≥ $3. | 12.9% of universe rows come from stocks that later stopped trading. Market cap known for 82-87% of survivors' rows but only 58-62% of later-dead names' rows before 2022 (residual survivorship in the early years). Market caps vs public figures: AAPL $2.33T, MSFT $1.70T (2020-12), NVDA $3.33T, JPM $687B (2024-12), TWTR $34B (2021-12), CELG $46B (2018-12), ATVI $60B (2022-12). |

**Rerun note (2026-12-02):** the first build broke ties nondeterministically when two quarters shared a filing date
(a late filer catching up), changing ~1% of share counts between runs. The as-of join now takes the latest period
on ties (stable sort, tested). Experiments 02-04 and 06 were rerun on the deterministic panel; every number below is
from the rerun, all moved by at most 0.003, and no verdict changed. The first-run outputs are kept as `*_pre_tiefix.txt`.

## 10. Experiment 02: cyclicals by industry, delisted names included ([03_cyclical_pe_sic.py](03_cyclical_pe_sic.py), [03_results.txt](03_results.txt))

Cyclical = a fixed list of SIC industries (mining and oil, chemicals, metals, semis/electronics, autos, aerospace,
homebuilders, airlines, shipping, rail, hotels), set before any result. Top 1,000, E/P > 0, decisions 2017-01..2025-08
(104 month-ends, ~132 cyclical names per date).

| Test (pre-registered) | Result [95% CI] | MDE | Verdict |
|---|---|---|---|
| P1s 12m: IC(E/P) cyclical − other (H < 0) | −0.097 [−0.205, +0.005] | 0.150 | right sign, CI just touches 0 |
| P1d 12m: cyclical − defensive (H < 0) | −0.129 [−0.235, −0.029] | 0.146 | supported |
| S3s 3m / 6m: cyclical − other (H < 0) | −0.055 [−0.099, −0.006] / −0.081 [−0.135, −0.025] | 0.068 / 0.080 | supported |
| S1s 12m: normalized E/P beats E/P in cyclicals (H > 0) | +0.098 [+0.026, +0.174] | 0.106 | supported |
| S2s 12m: margin above its 5-year mean predicts worse returns (H < 0) | −0.047 [−0.081, −0.012] | 0.050 | supported |
| Cheapest fifth minus dearest fifth by E/P, cyclicals, 3m / 6m / 12m | −3.6% / −7.2% / −12.4% (t −3.3 / −3.2 / −2.5) | | |
| Same in all other industries | −0.2% / +0.1% / +1.6% | | |

**Reading.** With cyclicality defined by industry, the user's thesis holds: inside cyclical industries a low P/E
predicted *worse* returns, a P/E on 5-year average earnings worked better than the current one, and record margins
were a sell signal. In non-cyclical industries E/P predicted nothing in either direction. The effect is negative in
7 of 9 years ([06_results.txt](06_results.txt)) and is concentrated in semiconductors/electronics (SIC 36: 12m IC
−0.106 [−0.164, −0.049]); without SIC 36 the 3m IC is −0.034 [−0.075, +0.003]. Survivors-only data shows a
slightly weaker effect, and the pessimistic delisting bound changes nothing.

**Caveats.** This is the second attempt at the same question (experiment 01's definition failed), so the bar should be
higher than one test's 5%. The pre-registered primary test did not exclude zero. There is no untouched window for this
pair because experiment 01 already looked through 2025-08. The next check is a fresh confirmation on decisions after
2025-08 (3m horizon, ending before the sealed Oct-Nov 2026 window), small but unseen.

**Practical rule (provisional):** for cyclical industries, value a company on normalized (multi-year average) earnings,
and treat a low current P/E together with margins far above their 5-year average as a warning, not a bargain.

## 11. Experiment 03: single-ratio screen and the Buffett's Alpha ingredients ([04_quality_value_screen.py](04_quality_value_screen.py), [04_results.txt](04_results.txt))

[Frazzini, Kabiller & Pedersen (2018)](https://doi.org/10.2469/faj.v74.n4.3) find that Berkshire's alpha mostly
disappears after controlling for value, quality-minus-junk ([QMJ](https://papers.ssrn.com/abstract=2312432)) and
[betting-against-beta](https://doi.org/10.1016/j.jfineco.2013.10.005) (low-beta stocks), plus ~1.7x cheap leverage
from insurance float. Leverage and float are not stock signals; the three stock-selection legs were tested.
Validation 2017-2024 (96 month-ends, 1,611 securities); decisions 2025-01..2025-08 stay untouched as the test set.
Hurdle t ≥ 3 at 1 month ([Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)).

| Feature | IC 1m (t) | after size + momentum + vol (t) | IC 12m (t) |
|---|---|---|---|
| **QMJ quality composite** | +0.038 (3.1) | +0.032 (4.2) | +0.087 (3.4) |
| **ROE** | +0.032 (3.1) | +0.028 (3.7) | +0.070 (2.9) |
| **FCF margin** | +0.033 (3.0) | +0.026 (3.2) | +0.069 (3.4) |
| ROIC | +0.033 (2.7) | +0.030 (2.8) | +0.075 (3.3) |
| Gross profit / assets | +0.025 (2.3) | +0.030 (3.0) | +0.064 (2.0) |
| Net share issuance (low good) | −0.022 (−2.0) | | −0.060 (−1.8) |
| Value: E/P, B/M, FCF yield, EBIT/EV, value composite | −0.015..+0.016 (\|t\| ≤ 1.1) | | |
| Cheap vs own 5-year history | +0.002..+0.006 | | |
| Low beta | +0.003 (0.2) | | |
| BUFFETT = mean(QMJ, value, low beta) | +0.012 (0.7) | | +0.019 (0.4) |
| 12-1 momentum (baseline) | +0.007 (0.5) | | |

MDEs at 1m are 0.02-0.06, so the value and low-beta nulls mean "smaller than ~0.04-0.05 here", not "zero".

**Robustness of the passing quality signals** (post-hoc, [06_results.txt](06_results.txt)): QMJ is positive in 7 of
8 years (2020 −0.027), works in the largest 300 names (+0.028, t 2.0) and the rest (+0.038, t 3.3), and survives
ranking within SIC 2-digit industries (+0.026, t 2.7). Survivors-only and pessimistic-delisting ICs are nearly
identical, so survivorship is not driving quality.

**Setup test (the pasted "quantitative Buffett" recipe).** A quality-only set (ROIC top third, FCF > 0, steadier
earnings and below-median leverage than peers; ~36 names/month) beat the universe median by +3.3%/yr at 12 months
[+2.3%, +4.4%] before costs. Adding the cheapness filters (EBIT/EV top third and cheaper than its own 5-year median)
did not help: +3.0% [−1.4%, +8.2%] on ~9 names. Adding "price fell more than revenue" made it worse, and adding
momentum confirmation left a median of 1 stock per month, so that recipe cannot be tested as written.

**Reading.** In 2017-2024 the *quality* leg of Buffett's recipe predicted returns; the value and low-beta legs did not.
That fits the record: value had a lost decade and Berkshire itself roughly matched the market in our window (BRK.B
+14.8%/yr vs SPY +14.5%, 2016-2024 with dividends). Low beta's problem is that it only wins when markets fall (next
section). Novy-Marx & Velikov (2022) also argue part of the published BAB result comes from its beta estimator.

## 12. Experiment 04: who holds up in corrections, who fails ([05_correction_resilience.py](05_correction_resilience.py), [05_results.txt](05_results.txt))

Four SPY declines of 10% or more in validation: 2018-01 (−10%), 2018-Q4 (−19%), 2020 COVID (−34%), 2022 (−25%).
Features are taken from the month-end before each peak.

| Feature | Peak→trough IC, mean of 4 | Episodes with expected sign | 6m recovery IC |
|---|---|---|---|
| QMJ quality | +0.140 [+0.087, +0.194] | 4/4 | +0.029 (2/4) |
| BUFFETT composite | +0.210 [+0.031, +0.389] | 4/4 | −0.114 (1/4) |
| Low beta / low volatility | +0.250 / +0.260 | 4/4 | gives some back |
| Altman Z (balance sheet) | −0.005 | 1/4 | +0.096 [+0.040, +0.152], 4/4 |
| Value | +0.021 | 2/4 | −0.124 |

In SPY down months (28 of 95, identified after the fact), QMJ's IC is +0.076 vs +0.024 in up months (gap +0.053,
SE 0.029). The BUFFETT composite is +0.109 in down months and −0.026 in up months, so it is insurance that costs
returns in rallies. Its unconditional IC nets to about zero.

**Survival.** A distressed stop within 12 months (bars end below $2, below 20% of the 52-week high, or after a 50% fall in
the last 5 sessions) happened to 0.160% [0.069%, 0.375%] of rows in the weakest Altman Z decile vs 0.025% [0.012%,
0.051%] elsewhere (~6x), and 0.163% vs 0.062% for negative FCF with above-median leverage. Only 8 distinct companies did
this in 2017-2023 among the liquid top 1,000 (MDR, CRC, LK, SIVB, BBBY, FRC, RDBX, FSR). A weak-balance-sheet filter is
cheap insurance, but there are too few failures here to measure its return effect. A survival study needs the whole PIT
universe, not just the top 1,000.

**Answer to "which companies withstand corrections":** quality companies (profitable, cash-generative, steady, low
issuance) fell less in all four corrections and also beat peers in normal months. Low-beta stocks fell less but lagged in
rallies. A strong balance sheet mattered more for the rebound than for the fall.

## 13. Status and next steps (2026-12-02)

Done: data layer (section 9), the cyclical re-test (10), the single-ratio screen with Buffett's ingredients (11) and correction
resilience (12). Not done: catalysts, attribution and the price target (plan steps 4-5). Steps 1-2 below were run on
2026-12-02; see section 14 (quality did not confirm; fundamentals are not offered to the momentum retrain).

1. **One-shot confirmation on untouched data.** Run QMJ, ROE and FCF margin on the screen's test decisions
   (2025-01..2025-08). For cyclical E/P, use decisions 2025-09..2026-06 at 3m, which end before the sealed Oct-Nov 2026.
2. **Roadmap tie-in.** Add a PIT fundamentals block (QMJ components, cyclical-normalized E/P, margin vs 5-year mean,
   cyclical flag) to the retraining framework as an ablation arm with the same fixed keep rule as arm X. Fundamentals are
   a 1-12 month cross-sectional signal, so the momentum/HTF/Meta rankers are the candidates, not the intraday modules.
3. **Survival study** on the whole PIT universe (not top-1000), with the pessimistic delisting bound as the outcome.
4. **Price target (plan step 5)**, only for the signals that confirm in step 1.

## 14. Next steps run (2026-12-02): confirmation, horizon alignment, the long-term model

**Leakage-proof block.** The feature code now lives in [`signals/fundamentals/pit_features.py`](../../signals/fundamentals/pit_features.py)
(fundamentals-block@1), used by the panel builder, the long-term sleeve test and the momentum check, so later live
use computes the same numbers. Rules, each with a test in `signals/fundamentals/tests`: as first reported; a quarter
is visible from the filing that first carries its core numbers; late comparatives dropped, never back-filled; a filing
dated D is usable only on dates after D; no quarter older than 400 days; market cap anchored at the filing-date price
and carried by adjusted prices; ties between quarters filed the same day go to the latest period. Every new window
stops at 2026-04-30, before momentum/HTF's sealed test (2026-05-15). `panel_monthly_v2` (decisions to 2026-03) has
no price after that date.

**Were the experiments on the retrain modules' time frames? No.** Experiments 02-04 used month-end decisions, the
top 1,000 and 1-12 month horizons. That matches the long-term sleeve (4-week rebalance, ~21-session holds) and is close
to momentum's 20-session label. HTF (5-15 sessions), the 30m swing (2 sessions) and SPY (intraday) are far shorter,
and quarterly data barely changes inside those windows. So two units were checked directly:

| Check (pre-registered) | Result | Verdict |
|---|---|---|
| One-shot test, quality, decisions 2025-01..08 ([07](07_confirmation_oneshot.py), [07_results](07_results.txt)) | 1m IC: QMJ −0.032 (2/8 months positive), ROE −0.005, FCF margin −0.040; QMJ top minus bottom third −1.8%/month (decisions at end-Jan/end-Feb +4.5%/+5.1%, end-Apr..end-Aug all negative). MDE 0.09-0.17 | **not confirmed**: signs reversed (underpowered, so not a rejection of the validated size) |
| One-shot test, cyclical E/P, decisions 2025-09..2026-03 | cyclical − other: 1m −0.048 (4/7 months), 3m −0.063 (3/5); E/P within cyclicals alone ~0 (1m) and +0.061 (3m). MDE 0.14-0.27 | difference has the expected sign; underpowered |
| Momentum unit's universe + label, 2019-07..2024-12 ([08](08_momentum_horizon_alignment.py), [08_results](08_results.txt)) | QMJ vol-neutral IC +0.016 [+0.001, +0.031], t 2.2 (2.5 after size/momentum/vol); ROE t 3.1; L2_20 hit rate is highest in the LOWEST QMJ fifth (21.6% vs 19.9%); cyclical E/P −0.019 (t −1.3) | **A1 fails** (t < 3): fundamentals are not offered to the momentum retrain |
| Long-term sleeve, 3 arms ([22](../long_horizon_discount_2026-09-25/22_fundamentals_arms.py), [22_results](../long_horizon_discount_2026-09-25/22_results.txt)) | junk-out −10.1%/yr [−17.3, +1.2] (worst drawdown −57% → −45%); cyclical-peak-out +0.2% [−0.8, +1.3]; PIT loss-making-pump-out −0.2% [−4.2, +2.8]. Test 2025-01..2026-04: −33.7%, +0.8%, +5.7%, all CIs include 0 | **none qualifies** for the forward shadow |

**Reading.**
1. 2025 is the case experiment 04 warned about: quality is insurance. It led over the February and March 2025 returns
   (the sell-off) and lagged badly over May-September (the rebound), when junk and high-beta names rallied.
2. Momentum's edge lives in the right tail (long-horizon Part 5), and junk supplies the tail. Filtering out low-quality
   names removed 45% of the sleeve's picks (MSTR, CVNA, RIOT, HOOD, TSLA, AMD...) and cut drawdowns, but cost more
   return than the 70/30 blend's sizing does for the same risk. Sizing stays the better risk dial.
3. So fundamentals are not a selection signal for these modules on this history. What survives: the cyclical rule as a
   valuation lens (right sign again in fresh data), quality as a drawdown description, and the distress filter as
   insurance. The block is built and leakage-tested, ready when a module has a long enough horizon to use it.

**Next testable variants.** (a) Quality as a *regime-conditional* signal: hold quality only when the market's own trend is
down (experiment 04's down-month gap was +0.053, SE 0.029). This is a new hypothesis, to be tested on data before 2025.
(b) Cyclical E/P as a valuation lens in the price-target step, where it is used as a ratio, not as a rank filter.
(c) The distress study on the whole PIT universe.

## 15. Quality in downtrends, and our own price target (2026-12-03)

Both were section 14's next variants, pre-registered before running, on validation 2017-2024 (`panel_monthly_v1`).

**Experiment 07: quality only when the market is already falling** ([09_quality_regime.py](09_quality_regime.py),
[09_results.txt](09_results.txt)). The regime is known at the decision close. Primary: SPY below its 200-session
average (17 of 96 months). Secondary: SPY's 63-session return below zero (23 months).

| Next-month IC | DOWN regime | UP regime | DOWN − UP [95% CI] | MDE |
|---|---|---|---|---|
| QMJ (R1/R2) | +0.017 (t 0.7) | +0.043 | −0.026 [−0.106, +0.023] | 0.093 |
| ROE | +0.042 | +0.030 | +0.012 [−0.059, +0.062] | 0.087 |
| FCF margin | +0.017 | +0.036 | −0.020 [−0.061, +0.026] | 0.063 |
| Low beta | −0.086 | +0.015 | −0.101 [−0.265, +0.011] | 0.195 |

R1 and R2 fail; the secondary regime gives the same picture. Experiment 04's down-month result was identified after the
fact. Knowing the market is already below trend does not make quality pay next month, and low beta does *worse* then:
after a fall, high-beta names lead the rebound. (ROE at 3 months is +0.094 in DOWN months, t 3.3, but the DOWN − UP gap
includes zero and this is one of 16 secondary cells.) The fresh months (2025-09..2026-03) contain one DOWN month, so there
is nothing to test there. On the long-term sleeve the same switch (drop low-quality names only in a downtrend; long-horizon
Part 11b) costs −0.9%/yr [−3.0, +0.6] and moves the worst drawdown by 1 point, so it fails its rule.

**Experiment 08: a fundamentals-implied fair value and price target** ([10_fair_value.py](10_fair_value.py),
[10_results.txt](10_results.txt)). Each month, using that month's cross-section only, fit log(EV/Sales) on operating
margin, revenue growth, gross margin, beta and an industry effect ([Damodaran](https://pages.stern.nyu.edu/~adamodar/pdfiles/eqnotes/relchoic.pdf)).
Cyclicals use their 5-year average margin. Target price = price × fair equity / market cap.

- **The model fits:** median cross-sectional R² is 0.49. Margin is positive on 79% of dates, growth on 99% and gross
  margin on 100%; beta is mixed. It needs gross profit, so it covers 50% of universe rows.
- **The target does not predict.** IC of the gap (fair minus actual): 1m −0.005 [−0.027, +0.016] (MDE 0.032), 3m
  −0.019, 12m −0.025. It is no better than the plain sales yield (difference +0.006 at 1m). Inside cyclicals the gap is
  −0.036 at 3m and −0.067 at 12m: wrong sign even with normalized margins. Cheapest fifth minus dearest fifth at 12m:
  −0.2%. T1, T2 and T3 all fail, so the target is **not published**.
- **MU shows why.** The model called it cheap at $44 in Jan 2018 (target $97), before it lagged the median by 7%, and
  expensive at $71 in Jul 2023 (target $19, margins negative), before it beat the median by 45%. What it calls
  "mispriced against peers" is mostly what the market already expects about the next margin turn, which trailing
  fundamentals cannot see.

**Where the fundamentals work stands.** On liquid US stocks 2017-2024 (2025-26 checked where clean), every
"fundamentals as a rank or filter" class tested here is now null or worse:

| Tried | Result |
|---|---|
| Value | Null |
| Low beta | Null |
| Buffett composite | Null |
| Quality | Passed validation (t 3.0-3.1), reversed in its one-shot 2025 test (8 months, MDE 0.09-0.17 against a 0.03-0.04 effect: unconfirmed, not rejected), failed at momentum's horizon, fails as a sleeve filter |
| Regime-conditional quality | Fails |
| Relative fair value | Fails |

What holds: the cyclical rule (low P/E with margins far above their 5-year average is a warning, mostly in
semiconductors; right sign again on fresh data); quality falling less *during* corrections, which describes risk but
cannot be traded on a known regime; and weak balance sheets failing more often (rare among liquid names). This class
is exhausted on this history *as a picker for the current modules*. That is a narrower claim than "fundamentals do
not matter", which this work does not support: section 16 shows they set prices and move them.

The remaining testable variants need information that trailing filings lack:
1. **Forward estimates.** Fair value from consensus forward margins. There is no free point-in-time consensus source
   (Yahoo's stored estimate is not PIT, long-horizon study caveat), so this is not testable with current data.
2. **The earnings-event interaction.** A miss the market shrugged off kept losing (long-horizon Part 4). That is
   fundamentals at the moment they change, which is where the repo has its one working fundamental signal.

## 16. Do the numbers matter? Priced vs predicting (2026-12-03)

**Question (user):** if fundamentals have no predictive power, can a P/E 1 stock do as well as a P/E 999 stock? Does
50%-a-year earnings growth not matter? Analysts build price targets from fundamentals, and all of Wall Street uses them.

**Experiment 09** ([11_pricing_vs_predicting.py](11_pricing_vs_predicting.py), [11_results.txt](11_results.txt)) is
descriptive, not a signal test. Same panel and validation decisions as experiment 03 (top 1,000, 2017-2024, delisted
names included). Growth is net income growth, because SEC share counts are not split-adjusted. Parts B and C use the
numbers a company reports over the *next* 12 months on purpose. They are look-ahead by construction, to show what the
numbers are worth if you know them before the market does. They must never become features.

| Part | Result |
|---|---|
| A. Do the numbers set the price? | Revenue, book equity, earnings, cash flow, growth and margin explain a median **66%** of the cross-sectional variance in log market cap (55-78% by date; revenue alone 39%). |
| B. Numbers already reported vs numbers still ahead (12m excess return) | Past year's earnings change: IC −0.016 [−0.070, +0.036], top − bottom fifth −1.7%. Past revenue growth: +0.006, +1.9%. **Next year's earnings change: IC +0.194 [+0.151, +0.247], t 7.6, top − bottom fifth +21.2%/yr.** Next year's revenue growth: +0.128, +15.3%/yr. |
| C. Names whose earnings grew ≥ 50% last year | +3.4%/yr vs +3.9% for all profitable names (no edge). **57% of them saw earnings fall the next year.** Split by what came next: grew ≥ 50% again +11.6%; grew 0-50% +9.4%; fell −2.2%. Any name that *will* grow ≥ 50% next year: +11.4%; any whose earnings *will* fall: −1.8%. |
| D. By trailing P/E | P/E < 5: next-year earnings fell for **88%** (median −59%); 12m excess +0.2% [−8.1, +9.6]. P/E ≥ 100: median next-year earnings growth **+140%**; 12m excess +6.1% [−0.2, +12.2]. Every bucket from 5 to 100 lies between them. Medians are near 0 in every bucket. |

**Reading.**
1. **The numbers matter enormously, both to the price level (A) and to the next year's return (B, C).** Knowing next
   year's earnings change is worth about 21 points a year between the top and bottom fifths. That is why everyone asks
   "what are the numbers": the price moves when the numbers come out.
2. **What does not pay is knowing numbers that everyone else also knows.** Last year's growth, a low P/E or a high
   margin is visible to every investor at the same moment, so it is already in the price. A P/E is the market's
   forecast of the earnings path, and in this sample it was usually right: 88% of P/E < 5 names had falling earnings
   next year (peak cyclicals, one-off gains, MU at P/E 2.5 in Dec 2018 → earnings −76%), and P/E ≥ 100 names grew
   earnings by a median 140% (depressed or early-stage earnings). Both groups ended up with similar returns. A P/E-1
   stock *can* do as well as a P/E-999 stock, because each price already reflects what is coming.
3. **50% growth is priced as if it will continue, and most of the time it does not.** A growth stock is rewarded
   for growing *more* than the price assumed (+11.6%) and punished when growth stops (−2.2%). The edge is in
   forecasting next year better than the market, not in reading last year.
4. **Analysts' price targets are attempts at the "ahead" column: forecasts of future numbers, not readings of past
   ones.** The literature finds the target levels are poor forecasts. Bradshaw, Brown & Huang (2013) report that only
   38% of 12-month targets are met at the horizon (64% at some point), that targets imply returns 15% above what
   happens, and that persistent differences in analysts' skill are economically weak
   ([RAST](https://ideas.repec.org/a/spr/reaccs/v18y2013i4d10.1007_s11142-012-9216-5.html)). Brav & Lehavy (2003)
   find targets average 28% above the current price, but target *revisions* move prices
   ([JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:58:y:2003:i:5:p:1933-1967)). So the market treats analysts'
   changes as news, which is the same "new numbers move prices" finding as part B. Our own trailing-fundamentals price
   target (experiment 08) fit well and did not predict, which is the same pattern.
5. **The research question was always narrower than "do fundamentals matter".** Experiments 01-08 asked: does a ratio
   computed from already-published filings rank which liquid US stock beats its peers over the next 1-12 months? The
   answer for value, low beta and their combinations is no. Quality is a small positive in validation but unconfirmed.
   The cyclical warning, quality's smaller falls in corrections, and the distress filter hold. The classic event study
   of this split is Ball & Brown (1968): annual earnings news lines up with the year's abnormal return, but most of the
   move comes before the report ([JAR](https://econpapers.repec.org/RePEc:bla:joares:v:6:y:1968:i:2:p:159-178);
   finding as summarized secondhand, full text not checked).

**Data fix found by this run: mis-scaled share counts** ([12_share_scale_check.py](12_share_scale_check.py),
[12_results.txt](12_results.txt)). The first P/E table had P/E 0.0 rows: GRMN's 2016 10-K tags 189,343 diluted shares
(not 189.3M), so its market cap was $9.8M instead of $9.8B. Chinese ADRs (BABA, NTES, TCOM, EDU...) carry
ordinary-share counts, which overstates their market cap. `fstats.share_scale_flag` flags implied shares (market cap /
split-adjusted close) more than 3x off the security's trailing 12-month median (point-in-time). A full-sample variant
uses the whole-panel median. They flag 0.57% and 1.00% of validation rows (83-84 securities), including 28-43% of the
P/E < 3 rows. **No verdict changes**: E/P, B/M, FCF yield, EBIT/EV and value ICs move by at most 0.002, and the
cyclical E/P difference stays at −0.055 (3m). QMJ's 1m t goes from 3.09 to 2.995-3.04: right at the hurdle, and just under it with the point-in-time flag.
Experiment 09 drops rows flagged by either variant. Some errors remain. FLIR is wrong from its first row, and BABA's
post-2019 ADR count is wrong for most of its history, so neither variant catches them (for BABA, the full-sample variant
drops its correct early rows instead). The leakage-proof block (`pit_features.py`) does not have this guard yet. It needs one before any
live use of market-cap ratios.

**What this work has not tested**, so "no edge" does not extend to it:
- Forward estimates and estimate revisions: no free point-in-time consensus history.
- Other periods and markets: 2017-2024 only, liquid US names, one of value's weakest decades (section 1, item 7).
- Small and illiquid stocks, where the literature finds most anomalies are larger.
- Reaction to the numbers at the moment they come out. The repo's one working fundamental signal is of this kind
  (a miss the market shrugs off keeps losing, t −3.9/−4.3; long-horizon Part 4).

**Next testable variant.** Part B says the value is in the change, at the moment it becomes known. The next test is
the earnings-event interaction on the momentum unit's label: miss-and-shrug as an exclusion, and surprise sign × the
first-day reaction. It runs as an ablation arm with the same fixed keep rule as arm X, on validation before 2026-05-15.

## 17. Earnings gaps: movement between reports, and chasing the gap (2026-12-03)

**Questions (user):** if new numbers are priced the moment they come out, why does a stock move between reports at all?
And by the next open after an after-close report the stock has already gapped, so am I just chasing? Big gap-ups seem
to fall back a little.

**Experiment 10** ([13_earnings_gap_anatomy.py](13_earnings_gap_anatomy.py), [13_results.txt](13_results.txt)) is
descriptive. 29,567 reports with a before-open or after-close time (Yahoo bulk calendar) from 1,470 tickers in the
top 1,000 by liquidity at the prior month-end. Reaction sessions run 2017-01..2025-10 and every window ends by
2026-04-30. Returns are stock minus SPY, with no costs. The universe is survivor-shaped: Yahoo has no dead companies.
Gap math checked on NVDA 2024-05-23 (the daily open equals the 09:30 minute print, +7.5%), META 2022-02-03 (−24.3%) and
NFLX 2022-04-20 (−29.6%).

**Movement between reports.** Reaction sessions are 1.5% of sessions (4 a year) but carry a median **11.7%** (mean
16%) of a stock's yearly squared excess moves, and 5% of its summed absolute moves. A typical reaction-day move is
3.55% against 0.88% on other days. So **about 85% of a stock's variance happens between reports**: competitors' results,
industry and macro news, rates, guidance changes, analyst revisions, fund flows. A price is the market's running
estimate of all future earnings, and that estimate is updated every day, not only when the company files.
Shiller (1981) found that prices move more than later dividends can justify
([AER](https://ideas.repec.org/a/aea/aecrev/v71y1981i3p421-36.html)).

**The gap.**

| Gap at the reaction open (vs SPY) | Share of reports | Open → close, median | Closes back through the open | Close keeps ≥ half the gap |
|---|---|---|---|---|
| ≤ −10% | 4.3% | −0.4% | 46% | 91% |
| −10..−5% | 8.5% | −0.2% | 48% | 82% |
| +5..+10% | 8.7% | −0.3% | 53% | 79% |
| ≥ +10% | 4.2% | +0.1% | 49% | 88% |

- **Big gaps do not usually fall back by the close.** A ≥ +10% gap closes below its open 49% of the time (41% in 2017,
  59% in 2021), and the median open-to-close move is +0.1%. The gap is mostly the whole repricing: 88% of the time the
  close keeps at least half of it.
- **After the gap, the average move is close to zero, and the spread is wide.** Over the next 20 sessions, a ≥ +10% gap
  stock's best close is a median +7.8% above the open and its worst a median −6.1% below. 78% close below the open at
  some point.
- **Chasing vs waiting** (excess minus the same-month mean of all reports): buying ≥ +10% gaps at the open gave +0.9%
  [−0.6, +2.4] at 20 sessions and +2.5% [+0.0, +5.1] at 60 (median −0.5%: a few big winners). Buying at the close or
  the next open changes almost nothing (+2.4%, +2.5% at 60). Gap-downs ≤ −10% showed no follow-through (+1.8%
  [−1.0, +5.8] at 60). No cell clears |t| ≥ 3 among 63. The few CIs that exclude zero do so barely: ≥ +10% at 60 sessions
  (open and next-open entries), and −10..−5% gap-downs from the close at 20 sessions (−0.5% [−0.9, −0.0]). This matches study 07 (long-horizon Part 4): no long-side drift in liquid names.

**Reading.** On average, the gap is the market's fair repricing of the new numbers: it neither fades nor runs. Waiting a
day costs nothing and gains nothing. The "how far will it go" uncertainty after the gap (±6-8% within a month) is the
same kind of uncertainty as any other month, not a predictable continuation. The repo's one tradable earnings
reaction is still the downside exclusion: a miss the market shrugs off keeps losing (t −3.9/−4.3, study 07).
Earnings sessions are 1.5% of days but about 12-16% of the variance, so they are mainly a **risk** fact. Position size
or exposure going into a report is a sizing question that each module's own label would have to test.

**Next testable variant.** The ≥ +10% gap-up 60-session cell (+2.5%, CI touching zero) is a candidate to pre-register on
the momentum unit's label, together with the miss-and-shrug exclusion, as one earnings-reaction ablation arm on
validation before 2026-05-15. It is not a rule now.

## 18. Earnings flags on momentum, ML on fundamentals, end-of-day options, Congress ETFs (2026-12-04)

The user asked to run section 17's next experiment and use the results as risk controls. They also asked whether
end-of-day options activity can help, why Congress copy-trading products exist, and how the conclusions can be
trusted without ML. Each script's rules were fixed in its header before the first run.

**Experiment 11: earnings flags on the momentum unit's label** ([14_earnings_arm_momentum.py](14_earnings_arm_momentum.py),
[14_results.txt](14_results.txt)). Experiment 06's approximation: weekly decisions, top 1,500 by liquidity, the 20-session
SPY-excess return ranked within its volatility decile. Validation 2019-07..2024-12 (278 decisions, 417k rows); LATE
2025-01..2026-03. 93k Yahoo reports.

| Flag (from the most recent report) | Validation: label difference [95% CI] | LATE | Verdict |
|---|---|---|---|
| Miss the market shrugged off, last 63 sessions (4.9% of rows) | −0.008 [−0.017, +0.002], t −1.6, MDE 0.014 | +0.014 (t +3.8, opposite sign) | **H1 fails**: no exclusion arm for momentum |
| Gap ≥ +10%, last 60 sessions | +0.015 [+0.001, +0.028], t 2.1 | −0.005 | exploratory, does not repeat |
| Gap ≤ −10%, last 60 sessions | +0.017 [+0.005, +0.030], t 2.6 | −0.005 | exploratory, does not repeat |

The miss-and-shrug effect (long-horizon study 07: 63/126 sessions, t −3.9/−4.3) does not carry over to momentum's
20-session, volatility-ranked label. Smaller than 0.014 it is not measurable here.

**Holding through a report (R1).** z = the 20-session excess move divided by the volatility the system sees at the
decision. "Report ahead" is a point-in-time proxy: the name reported in the same window a year earlier. It matches the
realized report date with 86% precision and 84% recall.

| | std(z) | P(z < −2) | P(z > +2) | Label difference (the cost of avoiding) |
|---|---|---|---|---|
| Validation, report ahead (27% of rows) | 1.32 | **5.5%** | 5.7% | +0.005 [−0.002, +0.013] |
| Validation, no report ahead | 0.99 | 2.2% | 2.3% | |
| LATE, report ahead | 1.91 | 6.3% | 6.7% | −0.004 [−0.016, +0.010] |
| LATE, no report ahead | 1.28 | 2.9% | 3.5% | |

A report inside the hold makes a 2-volatility drop 2.5x as likely (paired per-date difference +3.1 points, t 5.6), and
a 2-volatility gain just as much more likely. The average outcome does not change. The pre-registered rule passes
(≥ 1.5x, cost CI includes 0), so **"report expected inside the hold" is a risk-control candidate** for momentum. The
effect is largest in the calmest names (decile 0: 12.0% vs 6.7%). Among the top 50 by 12-1 momentum it is smaller
(2.6% vs 1.8%), because those names are already volatile. Momentum trades options live, and long options also pay the
pre-report implied-volatility premium and its collapse afterwards. Not wired live: the form (no new entry vs reduced
size) and the scope (momentum first, other modules on their own labels) are the user's decision.

**Experiment 12: can ML get more out of fundamentals?** ([15_ml_fundamentals.py](15_ml_fundamentals.py),
[15_results.txt](15_results.txt)). Walk-forward LightGBM, fixed settings, test years 2019-2024, embargoed. 73
fundamentals inputs, 35 of them within-industry ranks, and the SIC 2-digit industry as a category. 1-month out-of-sample
rank IC:

| Arm | IC [95% CI] | t |
|---|---|---|
| F: fundamentals, ML | +0.019 [−0.011, +0.042] | 1.4 |
| P: price, ML | +0.012 [−0.007, +0.030] | 1.3 |
| F+P, ML | +0.018 [−0.013, +0.043] | 1.3 |
| F, noise-trained control | −0.010 [−0.026, +0.003] | −1.4 |
| F without the industry category (post-hoc) | +0.011 [−0.013, +0.032] | 1.0 |
| QMJ composite, no ML | +0.032 [−0.001, +0.059] | 2.1 |

M1, M2 (F − QMJ = −0.014 [−0.054, +0.028]) and M3 (F+P − P = +0.007 [−0.021, +0.033]) all fail; 12-month results are the
same. The model's largest input was the industry category (20% of gain), so it mostly bet on which industries had done
well. Within-industry ranks took 28% of the gain and added nothing out of sample. ML finds the same small signal as the
simple composite, IC 0.02-0.03, not a larger one. With 6 test years the MDE is about 0.04, so effects smaller than that
are not measurable in either direction. LATE (2025-01..07, 7 months): F +0.023 with 6/7 months positive, too few months
for a CI.

**Experiment 13 (exploratory): end-of-day options activity** ([16_eod_options_flow.py](16_eod_options_flow.py),
[16_results.txt](16_results.txt)). Nightly chain snapshots, captured after the close, through the next monthly
expiration. 41 dates 2026-07-02..09-11 (5 nights missing or empty), ~350 names a night with ≥ 1,000 contracts traded.
Measured from the next open to the close 1 and 5 sessions later.

| Signal | 1 day IC | 5 day IC | MDE |
|---|---|---|---|
| Put/call volume ratio (expected −) | −0.003 | +0.011 | 0.036-0.046 |
| Call vs put volume relative to open interest (expected +) | −0.006 | −0.015 | 0.032-0.033 |
| Volume surge vs own 10-night median | −0.005 | −0.019 | 0.041-0.047 |

Null, with MDE ~0.03-0.05. Pan & Poteshman (2006) found option volume predicts returns, but from non-public data on
buyer-initiated opening trades, and attributed it to informed traders
([RFS](https://ideas.repec.org/a/oup/rfinst/v19y2006i3p871-908.html)). Total volume, which is all we capture, cannot
separate an informed buyer from a hedger or a seller. **Next variant:** re-test on the unsealed months from December
2026 (MDE should fall to ~0.02 by about March 2027). Signed option trades (trade price vs bid/ask from a streaming feed)
would be the stronger version; they are not captured today.

**Descriptive: the Congress copy-trading ETFs** ([17_congress_etf_check.py](17_congress_etf_check.py),
[17_results.txt](17_results.txt); Alpaca adjusted daily bars). NANC (Democratic disclosures), 2023-03..2026-12: +20.9%/yr
vs SPY +19.7% and QQQ +25.4%. Regressed on SPY and QQQ its alpha is −0.2%/yr (t −0.1), betas 0.68 and 0.31: a
tech-tilted index fund, not stock picking. KRUZ (Republican disclosures) made +13.0%/yr vs SPY +20.8% until its bars end
on 2025-03-20. Copying disclosures arrives up to 45 days late, after any information is public.

## Sources

Papers, data and commentary cited in this writeup (also indexed in
[research/research_sources.md](../research_sources.md) under 2026-12-01).

- Hou, Xue & Zhang (2020), *Replicating Anomalies*, RFS 33(5): [record](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html).
- McLean & Pontiff (2016), *Does Academic Research Destroy Stock Return Predictability?*, JF 71(1): [record](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32).
- Harvey, Liu & Zhu (2016), *...and the Cross-Section of Expected Returns*, RFS 29(1), DOI [10.1093/rfs/hhv059](https://doi.org/10.1093/rfs/hhv059) (t ≥ 3 hurdle).
- Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*: [NBER](https://nber.org/papers/w25398).
- Novy-Marx (2013), *The Other Side of Value: The Gross Profitability Premium*: [NBER](https://www.nber.org/papers/W15940).
- Ball, Gerakos, Linnainmaa & Nikolaev (2016), cash-based operating profitability, JFE 121(1): [record](https://econpapers.repec.org/RePEc:eee:jfinec:v:121:y:2016:i:1:p:28-45).
- Asness, Frazzini & Pedersen (2019), *Quality Minus Junk*: [SSRN](https://papers.ssrn.com/abstract=2312432).
- Frazzini, Kabiller & Pedersen (2018), *Buffett's Alpha*, FAJ 74(4): 35-55, DOI [10.2469/faj.v74.n4.3](https://doi.org/10.2469/faj.v74.n4.3).
- Frazzini & Pedersen (2014), *Betting Against Beta*, JFE 111(1): 1-25, DOI [10.1016/j.jfineco.2013.10.005](https://doi.org/10.1016/j.jfineco.2013.10.005).
- Novy-Marx & Velikov (2022), *Betting Against Betting Against Beta*, JFE 143(1): [record](https://pure.psu.edu/en/publications/betting-against-betting-against-beta/).
- Campbell, Hilscher & Szilagyi (2008), *In Search of Distress Risk*: [NBER](https://www.nber.org/papers/w12362).
- Altman (1968), *Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy*, JF 23(4): [Scilit record](https://www.scilit.net/publications/67e7c0c43c66ee4ad9a9985995858e35) (DOI not checked against the publisher).
- Shumway (1997), *The Delisting Bias in CRSP Data*, JF 52(1): [record](https://ideas.repec.org/a/bla/jfinan/v52y1997i1p327-40.html) (DOI not found).
- Pontiff & Woodgate (2008), *Share Issuance and Cross-sectional Returns*, JF 63(2): [record](https://ideas.repec.org/a/bla/jfinan/v63y2008i2p921-945.html).
- Cooper, Gulen & Schill (2008), *Asset Growth and the Cross-Section of Stock Returns*, JF 63(4): [record](https://econpapers.repec.org/RePEc:bla:jfinan:v:63:y:2008:i:4:p:1609-1651).
- Novy-Marx (2015), *Fundamentally, Momentum is Fundamental Momentum*: [NBER](https://www.nber.org/papers/w20984).
- Arnott, Harvey, Kalesnik & Linnainmaa (2021), *Reports of Value's Death May Be Greatly Exaggerated*: [record](https://scholars.duke.edu/publication/1472748).
- Asness, Porter & Stevens (2000), *Predicting Stock Returns Using Industry-Relative Firm Characteristics*: [AQR](https://www.aqr.com/Insights/Research/Working-Paper/Predicting-Stock-Returns-Using-IndustryRelative-Firm-Characteristics).
- Piotroski (2000), F-score: [paper](https://www.ivey.uwo.ca/media/3775523/value_investing_the_use_of_historical_financial_statement_information.pdf); Mohanram (2005), G-score: [paper](https://business.columbia.edu/sites/default/files-efs/pubfiles/1507/mohanram.pdf).
- Damodaran, *Relative valuation: choosing multiples*: [notes](https://pages.stern.nyu.edu/~adamodar/pdfiles/eqnotes/relchoic.pdf).
- Clayman (1987), *In Search of Excellence: The Investor's Viewpoint*, FAJ: [record](https://rpc.cfainstitute.org/research/financial-analysts-journal/1987/in-search-of-excellence-the-investors-viewpoint).
- Berkshire Hathaway, [2024 shareholder letter](https://www.berkshirehathaway.com/letters/2024ltr.pdf) (19.9% vs 10.4% a year, 1965-2024; via [Morningstar coverage](https://www.morningstar.com/stocks/warren-buffett-dismisses-concerns-about-cash-holdings)).
- Bradshaw, Brown & Huang (2013), *Do Sell-Side Analysts Exhibit Differential Target Price Forecasting Ability?*, Review of Accounting Studies 18(4): 930-955, DOI [10.1007/s11142-012-9216-5](https://doi.org/10.1007/s11142-012-9216-5): [record](https://ideas.repec.org/a/spr/reaccs/v18y2013i4d10.1007_s11142-012-9216-5.html) (figures from the abstract).
- Brav & Lehavy (2003), *An Empirical Analysis of Analysts' Target Prices: Short-term Informativeness and Long-term Dynamics*, JF 58(5), DOI [10.1111/1540-6261.00593](https://doi.org/10.1111/1540-6261.00593): [record](https://econpapers.repec.org/RePEc:bla:jfinan:v:58:y:2003:i:5:p:1933-1967), [Duke record](https://scholars.duke.edu/publication/762064).
- Shiller (1981), *Do Stock Prices Move Too Much to be Justified by Subsequent Changes in Dividends?*, AER 71(3): 421-436: [record](https://ideas.repec.org/a/aea/aecrev/v71y1981i3p421-36.html), [NBER w0456](https://www.nber.org/papers/w0456).
- Pan & Poteshman (2006), *The Information in Option Volume for Future Stock Prices*, RFS 19(3): 871-908: [record](https://ideas.repec.org/a/oup/rfinst/v19y2006i3p871-908.html), [NBER w10925](https://www.nber.org/papers/w10925).
- Ball & Brown (1968), *An Empirical Evaluation of Accounting Income Numbers*, Journal of Accounting Research 6(2): 159-178: [record](https://econpapers.repec.org/RePEc:bla:joares:v:6:y:1968:i:2:p:159-178), [JSTOR](http://www.jstor.org/stable/2490232) (finding cited from secondary summaries; full text not checked, flagged incomplete).
- Practitioner commentary on memory-stock P/E (not peer reviewed): [LiveWire](https://www.livewiremarkets.com/wires/micron-at-6x-earnings-value-trap-or-value-steal), [Motley Fool, 2026-07-09](https://www.fool.com/investing/2026/07/09/explainer-why-micron-looks-cheaper-than-it-actuall/).
- Data: Yahoo Finance earnings calendar via the repo's bulk loader (`signals/events/yahoo_earnings.py`; unofficial endpoint, survivor-shaped, report times as recorded after the fact). SEC [XBRL companyfacts and submissions APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), [EDGAR full-text search](https://www.sec.gov/edgar/search/efts-faq.html), [SIC code list](https://www.sec.gov/search-filings/standard-industrial-classification-sic-code-list); Alpaca SIP daily bars (repo caches).
