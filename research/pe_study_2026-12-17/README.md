# Does P/E matter? A point-in-time test on liquid US stocks, 2017–2026

**Date:** 2026-12-17 · **Author:** Claude (CynolycusBot research agent), for the project owner · **Status:** complete;
no live system changed.

**Labels used throughout.** *Discovery* = decisions 2017-01..2024-12 (forward windows ending by 2024-12-31), where the
hypotheses are tested. *Late* = decisions 2025-01..2026-04 (windows ending by 2026-04-30), a replication check on data
the fundamentals study had partly looked at. Everything is **research / out-of-sample-style backtesting before costs
unless stated**. Nothing here is paper or live trading. Oct–Nov 2026 is sealed project-wide and was never loaded.

---

## Abstract

People quote the price-to-earnings ratio (P/E) constantly. We ask whether it helps pick stocks that will beat the
market over the next day, week, month or quarter. We use a point-in-time panel of the 1,000 most liquid US stocks
(delisted names included, 2.34 million stock-days, 2017–2026). Fundamentals are visible only after their SEC filing
date. In 2017–2024 a low P/E did **not** predict beating the market at any horizon. The rank correlation between
cheapness and next-period return (the "IC") was between −0.001 and +0.007 at every horizon. Ranking stocks against
sector, industry or closest-peer P/Es did no better. Neither did ranking a stock against its own five-year P/E history.
Holding cheap sectors against dear ones was too noisy to judge with only 11 sectors. Year by year, P/E behaved like a
style bet that switched sign: expensive stocks won in 2018–2020 and cheap stocks won in 2021–2022 and again in
2025–early 2026. What a P/E *does* do is forecast earnings. Its rank correlation with next year's earnings growth is
−0.44 (low-P/E companies' earnings fell 80% of the time). Profitability, growth, risk and sector explain about half of
the cross-section of P/Es. Once quality and the other value ratios are accounted for, the part of P/E that is left has
no predictive power, and that interval is tight. Short-term *changes* in P/E are almost entirely price moves, so they
reproduce the known one-day-to-one-week reversal effect. That is a price effect, not a P/E effect. The earnings part of
a P/E change helps only on the day after a new quarter is filed, and only in a small sample. The previous experiment's
finding stands: P/E on its own does not separate future winners from losers among liquid US stocks. The one exception
the earlier work found is cyclical industries, where a low P/E was a *warning*.

---

## 1. Introduction

### 1.1 The question

> "We recently ran some experiment related to P/E and forward performance... I thought we found that there was no
> correlation between P/E and performance... people always harp about P/E but does it really help? Does it matter
> across industries/sectors/peers or just against peers? Does it correlate to any other popular fundamentals? Does a
> change in P/E mean anything? ...daily, weekly, monthly, quarter over quarter." (project owner, 2026-12-17)

"Does P/E matter" can mean three different things, and the answers differ:

1. **Does P/E set prices?** Yes. Investors pay more for companies whose earnings they expect to grow. That is a
   statement about price *levels*.
2. **Does P/E forecast the business?** Yes, strongly (section 6.6). A P/E is the market's forecast of the earnings
   path.
3. **Does a low P/E predict that the stock will beat the market?** This is the trading question, and the subject of
   this paper.

### 1.2 What the previous experiment found (fundamentals study, 2026-12-01..04)

Your memory is right. The earlier work ([research/fundamentals_2026-12-01](../fundamentals_2026-12-01/README.md)) used
month-end decisions, the top 1,000 stocks and 2017–2024:

| Earlier test | Result | Where |
|---|---|---|
| Earnings yield (E/P = 1/P/E) vs next-month return | IC **+0.010** (t 0.7); 12 months +0.004. Book/price, FCF yield, EBIT/EV and a value composite all between −0.015 and +0.016 (\|t\| ≤ 1.1). Test could see effects above ~0.04–0.05. | [section 11](../fundamentals_2026-12-01/README.md#11-experiment-03-single-ratio-screen-and-the-buffetts-alpha-ingredients-04_quality_value_screenpy-04_resultstxt) |
| Same, after size, momentum and volatility | +0.004 | same |
| **Cyclical industries** (semis, metals, energy, autos...) | Low P/E predicted **worse** returns. Cheapest fifth minus dearest fifth −3.6% / −7.2% / −12.4% at 3 / 6 / 12 months (t −3.3 / −3.2 / −2.5). Other industries ~0. Driven by semiconductors. | [section 10](../fundamentals_2026-12-01/README.md#10-experiment-02-cyclicals-by-industry-delisted-names-included-03_cyclical_pe_sicpy-03_resultstxt) |
| Trailing P/E buckets, 12 months | P/E < 5: earnings fell next year for 88%. P/E ≥ 100: median earnings growth +140%. Both buckets had similar returns. | [section 16](../fundamentals_2026-12-01/README.md#16-do-the-numbers-matter-priced-vs-predicting-2026-12-03) |

That work answered only the monthly-to-yearly question for the whole market and for cyclicals. This paper adds the
daily and weekly horizons, peer-, sector- and own-history comparisons, P/E changes, the links to other fundamentals,
and what P/E adds once those are known.

## 2. Background

- **The classic finding.** Basu (1977) found that low-P/E portfolios earned higher risk-adjusted returns than
  high-P/E portfolios in 1957–71 ([Journal of Finance](https://econbiz.de/Record/investment-performance-of-common-stocks-in-relation-to-their-price-earning-ratios-a-test-of-the-efficient-market-hypothesis-basu/10001881485)).
  Lakonishok, Shleifer & Vishny (1994) argued that value strategies, including high E/P, earn more because investors
  extrapolate past growth too far, not because the strategies are riskier
  ([Journal of Finance](https://ideas.repec.org/a/bla/jfinan/v49y1994i5p1541-78.html)).
- **E/P is not a separate factor.** Fama & French (1992) found that size and book-to-market absorb the roles of E/P
  and leverage in average returns over 1963–1990 ([Journal of Finance](https://ideas.repec.org/a/bla/jfinan/v47y1992i2p427-65.html)).
- **Compare with peers.** Book-to-market predicts better *within* an industry than across the market
  ([Asness, Porter & Stevens 2000](https://www.aqr.com/Insights/Research/Working-Paper/Predicting-Stock-Returns-Using-IndustryRelative-Firm-Characteristics)).
  This motivates hypothesis H2.
- **Value's weak decade.** Value lost badly after 2007, partly because book value misses intangibles
  ([Arnott, Harvey, Kalesnik & Linnainmaa 2021](https://scholars.duke.edu/publication/1472748)). Our window
  (2017–2024) sits inside that period.
- **Published anomalies shrink.** Most published anomalies fail a replication with value weights
  ([Hou, Xue & Zhang 2020](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html)). Predictor returns fall
  58% after publication ([McLean & Pontiff 2016](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)).
  We therefore use a t ≥ 3 bar ([Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)).
- **Short horizons are dominated by price effects.** Stocks that fell over the last week or month tend to bounce
  ("short-term reversal"; [Jegadeesh 1990](https://econpapers.repec.org/RePEc:bla:jfinan:v:45:y:1990:i:3:p:881-98)).
  Prices also keep drifting after earnings surprises
  ([Bernard & Thomas 1989](https://econpapers.repec.org/RePEc:bla:joares:v:27:y:1989:i::p:1-36)). Both matter here,
  because a P/E moves whenever the price or the earnings move.
- **The market-level P/E is a different question.** The aggregate P/E (e.g. Shiller's CAPE) forecasts the *market's*
  long-run (multi-year) returns better than it forecasts earnings
  ([Campbell & Shiller 1998](https://www.nber.org/papers/w8221), working-paper update of the JPM article). Our nine
  years of data cannot test a ten-year horizon, so that question is out of scope.

## 3. Hypotheses (pre-registered)

The hypotheses, signals, windows and verdict rules were written in the header of
[02_pe_tests.py](02_pe_tests.py) before the first run. H0 in every case: no relation.

| # | Hypothesis | Test |
|---|---|---|
| H1 | A low P/E predicts beating the market | Rank IC(E/P, forward excess return) at 1, 5, 21, 63 sessions. **H1p (primary)** removes the "price just fell" channel: E/P residualised on the past 1/5/21-session returns and 12-1 momentum. |
| H2 | P/E works against peers (and better than raw) | E/P ranked within its group vs return within the group: identity sector (11), SIC 2-digit industry (≥ 10 names), SIC 3-digit peers (≥ 6 names); paired difference vs raw |
| H3 | Cheap sectors beat dear sectors | Sector median E/P vs sector mean return (≥ 15 names per sector, ≥ 8 sectors) |
| H4 | Cheap vs its own history predicts | E/P minus the stock's median E/P of the prior 60 month-ends (≥ 36; available 2019+) |
| H5 | A change in P/E predicts | Change over k = 1, 5, 21, 63 sessions vs the same horizon; split into a price part and an earnings part |
| H6 | P/E adds something beyond other well-known characteristics | E/P IC after residualising on style (C1), + other value ratios (C2), + quality (C3), + growth (C4), on the same rows |
| Exploratory | Where might P/E work? | Inside each sector, size thirds, profitable vs loss-making, cyclical / defensive, growth thirds, ROE thirds, market trend (SPY vs its 200-day average, known at the decision), each year, P/E buckets, cheapest-minus-dearest quintile with costs |

**Plain verdict rules** (fixed before the run):

- **Works:** t ≥ 3 in absolute value in discovery. The late window's sign is reported next to it.
- **Hint:** 2 ≤ |t| < 3. Not proven.
- **Doesn't work:** |t| < 2, *and* the test was big enough to see a realistic edge. A realistic edge is an IC of 0.03
  at one month, the size of the quality signal that passed the fundamentals screen. It is scaled by √(horizon) for
  other horizons: 0.0065 next day, 0.015 next week, 0.030 next month, 0.052 next quarter.
- **Can't tell yet:** |t| < 2, but the test could only see edges larger than that. We report how much more data it
  needs.

**Amendment before the first run.** We added a filter that drops rows with E/P > 1 or E/P < −3 as data errors (section
4.3). It was added after reading the panel build log, before any return was looked at.

**Changes after the first full run** (none changed a hypothesis or a verdict rule; listed in the script header):
1. H5d was found to be flawed, and a diagnostic, H5x, was added (section 6.8).
2. P/E-bucket returns are now measured against the average stock instead of the median stock.
3. Year-by-year t-statistics now use 1-month bootstrap blocks.
4. A pandas warning was silenced.

The first run's output is identical in every other number.

## 4. Data

### 4.1 Universe and prices

- **Universe:** each session, the top 1,000 US stocks by 63-session median dollar volume at the **previous**
  month-end, priced ≥ $3, chosen among *all* point-in-time securities, including those that later stopped trading. One
  share class per company. The rules are those of the fundamentals panel
  ([02_build_panel.py](../fundamentals_2026-12-01/02_build_panel.py)).
- **Prices:** Alpaca SIP daily bars. Split- and dividend-adjusted closes give returns. Unadjusted closes anchor the
  market cap at the filing date. A security whose bars stop is held at its last close (cash). In 13% of the
  fundamentals-panel rows the stock later stopped trading.
- **Panel:** [01_build_daily_panel.py](01_build_daily_panel.py) →
  `Data/research/pe_study/daily_panel_v1.parquet`. It has 2,340,360 rows: 2,195 securities over 2,344 sessions,
  2017-01-03..2026-04-30, with a median of 999 names per session. No price after 2026-04-30 is loaded, so momentum's
  and HTF's sealed test (from 2026-05-15) and the sealed Oct–Nov 2026 window stay untouched. Build log:
  [01_build_log.txt](01_build_log.txt).

### 4.2 Fundamentals and P/E (point-in-time)

- **Source:** SEC XBRL company facts, as first reported, via the shared leakage-proof block
  [`signals/fundamentals/pit_features.py`](../../signals/fundamentals/pit_features.py) (fundamentals-block@1).
- **Visibility:** a quarter is used only by decisions on dates *after* its SEC filing date (strictly later, because
  EDGAR accepts filings into the evening). No quarter older than 400 days is used.
- **Earnings:** trailing-12-month net income (the sum of four quarters). Ten-Q cash flows are year-to-date, so single
  quarters are derived by differencing.
- **Market cap:** the diluted share count from the visible filing × the raw close on its filing date × the adjusted
  price change since. That gives a split-safe market cap on every session.
- **Sanity checks against public figures** (P/E at the close): AAPL 40.6 and MSFT 35.9 (2020-12-31), NVDA 52.7 and
  JPM 12.8 (2024-12-31), MU 2.5 (2018-12-31), AMZN 79.2 (2019-06-28), TSLA 342 (2021-12-31).
- **Sector:** the identity sector of the month. It is the SIC code of the latest SEC filing before the month starts,
  mapped to the 11 SPDR sectors (identity-sectors@1,
  [research/sector_identity_2026-12-15](../sector_identity_2026-12-15/README.md)). Industry is the 2-digit SIC code and
  peers the 3-digit SIC code, from the same point-in-time SIC.

### 4.3 Coverage and data errors

[00_coverage_check.py](00_coverage_check.py) → [00_coverage.txt](00_coverage.txt). **E/P is known for 76% of
universe rows (82% of dollar volume).** Why the rest is missing:

| Reason | Share of rows | Examples |
|---|---|---|
| No quarterly filing visible (foreign 20-F/40-F filers, recent IPOs with fewer than four quarters, holding companies re-registered under a new SEC number) | 9.3% | TSM, NVO, SPOT, GEV, RDDT, XOM (new 2026 holding company), BLK (new 2024 filer) |
| Quarters exist, but four consecutive quarters don't line up (e.g. 16-week first quarters of 52/53-week retailers) | 6.0% | COST, BKNG, AZO, ASML, PDD |
| No share count tagged (multi-class companies tag shares per class) | 5.0% | V, SNOW, KKR, STZ, GOOGL before mid-2024 |
| No SEC filer mapped | 3.3% | BRK.A/B |

These are limitations of the shared data layer, not of this study. Missing names come from filing formats, not from
returns, so they should not bias the IC among the names covered. But the results describe the covered 76%, which
under-represents mega-caps with multi-class shares, foreign listings and new IPOs. Covered rows' next-month excess
return averaged +0.28%, uncovered +0.08%.

**Data-error filter.** We drop 0.70% of rows. These are rows whose market cap rests on a mis-scaled share count (the
point-in-time flag from the fundamentals study), plus rows with E/P > 1 (P/E below 1) or E/P < −3. Those come from
share counts tagged in thousands (COP, MCD, KO, GRMN, FLIR), which the point-in-time flag catches only 42% of the time.
Keeping them changes no IC by more than 0.0006 (robustness line H1r).

## 5. Methodology

- **Signal:** earnings yield E/P = TTM net income / market cap = 1 / (P/E). We use E/P rather than P/E because P/E
  breaks for loss-makers and jumps at zero earnings. **High E/P = low P/E = "cheap".**
  - *All names:* loss-makers have negative E/P and rank as the most expensive.
  - *Profitable only:* E/P > 0, i.e. P/E defined.
  - *Normalised:* five-year average earnings (16+ of 20 quarters) / market cap.
- **Outcome:** the forward return from the decision close to the close h sessions later (h = 1, 5, 21, 63, i.e. next
  day, week, month, quarter), minus that day's median universe return. A one-session-delay variant enters at the next
  close.
- **Rank IC** (information coefficient): each day, the Spearman rank correlation between the signal and the forward
  return across stocks, then averaged over days. In plain words: +0.03 means the cheaper half of stocks tends to
  finish a little ahead of the dearer half. A useful fundamental signal has a monthly IC of about 0.02–0.04; zero means
  no information. **Positive = cheap stocks did better.**
- **Uncertainty:** a block bootstrap over dates. It resamples 6-month calendar blocks in discovery (3-month blocks in
  the late window), 2,000 draws, seed 7. Blocks are longer than the longest forward window, so overlapping windows from
  daily decisions are handled. We report the 95% CI, t = mean / SE, and the smallest effect the test could reliably see
  (MDE = 2.8 × SE, 80% power).
- **Residualising** ("after accounting for X"): each day, we regress the signal's percentile rank on the controls'
  percentile ranks and keep the residual.
- **Peer comparison (H2):** both the signal and the return are ranked inside each group. The day's value is the
  name-weighted mean of the group ICs.
- **Spreads and costs:** the equal-weight cheapest fifth minus the dearest fifth, rebalanced every h sessions.
  Turnover is the replaced share of both books per rebalance. Cost assumes 10 bp per side for these liquid names.
- **Multiple testing:** the hurdle is |t| ≥ 3. The exploratory grid (108 cells, years excluded) also reports
  Benjamini–Hochberg q-values. Chance alone would produce about 0.3 cells with |t| ≥ 3.
- **Late window:** every primary test is re-run on 2025-01..2026-04 decisions. It is a replication check, not a
  clean test: experiment 01 looked at E/P × cyclicality through 2025-08, and the one-shot cyclical check used
  2025-09..2026-03.

## 6. Results

All numbers are from [02_results.txt](02_results.txt) and [03_results.txt](03_results.txt). Tables show the discovery
mean IC [95% CI], with the late window in a separate column. Figures are in [figures/](figures/).

### 6.1 Overall: does a low P/E predict beating the market? (H1)

![IC by horizon](figures/fig1_pe_ic_by_horizon.png)

| Horizon | E/P, all names | **E/P, price-bounce removed (primary)** | E/P > 0 only | Normalised E/P | Late window, primary | Verdict (primary) |
|---|---|---|---|---|---|---|
| Next day | +0.0038 [−0.0046, +0.0118] | +0.0031 [−0.0041, +0.0095] | −0.0054 | +0.0007 | +0.0140 (t 2.1) | Can't tell yet: can rule out edges > 0.010, realistic is 0.0065 |
| Next week | +0.0024 [−0.0126, +0.0168] | +0.0014 [−0.0119, +0.0139] | −0.0100 | +0.0010 | +0.0255 (t 1.8) | Can't tell yet: rules out > 0.019 vs 0.015 realistic |
| Next month | +0.0066 [−0.0221, +0.0332] | +0.0010 [−0.0256, +0.0259] | −0.0115 | +0.0109 | +0.0459 (t 2.2) | Can't tell yet: rules out > 0.038 vs 0.030 realistic |
| Next quarter | +0.0051 [−0.0388, +0.0485] | −0.0008 [−0.0414, +0.0396] | −0.0165 | +0.0257 | +0.0934 (t 3.3) | Can't tell yet: rules out > 0.059 vs 0.052 realistic |

Month-end decisions at longer horizons ([03_results.txt](03_results.txt) part D, all names): 1 month +0.011, 3 months
+0.004, 6 months +0.006, 12 months +0.005. None differs from zero.

**Reading.**
1. **In 2017–2024 a low P/E carried no measurable edge at any horizon.** The primary and all-names estimates are all
   within ±0.007 of zero, a fraction of a realistic edge. The variants are within ±0.026, none significant.
2. **The verdict is "can't tell yet", not "doesn't work",** because each test could rule out only edges slightly larger
   than the realistic size (1.1–1.5× it; settling it needs about 1.3–2.2 times the data). In plain words:
   if a low P/E were worth as much as the quality signal, we would probably have seen it, and we did not. An edge half
   that size cannot be excluded with eight years. Section 6.7 shows that the part of P/E not already captured by other
   measures is a clean zero.
3. **Delay doesn't matter.** Entering one session later changes nothing (H1s ≈ H1). Neither does keeping the
   data-error rows (H1r).
4. **The late window points the other way.** In 2025–Apr 2026, cheap profitable stocks beat dear ones: IC +0.036 at
   one month and +0.075 at one quarter (t 3.2, 2.5). That window was partly seen (section 5), and the year-by-year view
   (6.4) shows the same flip happening before.

### 6.2 P/E buckets: what happened to the stock, and to the earnings

![P/E buckets](figures/fig2_pe_buckets.png)

Return relative to the average stock on the same date, discovery (mean of per-date bucket means; 95% CI for the
quarter):

| Trailing P/E | loss-making | 0–10 | 10–15 | 15–20 | 20–30 | 30–50 | 50–100 | ≥ 100 |
|---|---|---|---|---|---|---|---|---|
| Share of rows | 14.6% | 10.3% | 12.0% | 12.8% | 20.7% | 15.8% | 8.7% | 5.1% |
| Next month | −0.04% | −0.10% | −0.16% | +0.12% | −0.03% | +0.20% | +0.24% | +0.28% |
| Next quarter | −0.07% | −0.33% | −0.43% | +0.35% | +0.03% | +0.56% | +0.73% | +0.52% |
| 95% CI, next quarter | [−2.0, +2.1] | [−1.7, +1.0] | [−1.7, +0.7] | [−0.7, +1.4] | [−1.0, +1.1] | [−0.8, +1.6] | [−0.4, +1.9] | [−0.7, +1.8] |

Every bucket's interval includes zero. In 2017–2024 the high-P/E buckets leaned slightly *ahead*, the opposite of the
"buy low P/E" rule, but not by a measurable amount.

What happened to the *earnings* over the next year (look-ahead, descriptive; [03_results.txt](03_results.txt) part
C, profitable names):

| Trailing P/E | 0–10 | 10–15 | 15–20 | 20–30 | 30–50 | 50–100 | ≥ 100 |
|---|---|---|---|---|---|---|---|
| Earnings growth over the *past* year (median) | +36% | +14% | +13% | +10% | +8% | +7% | −42% |
| Earnings growth over the *next* year (median) | **−29%** | −5% | +3% | +10% | +20% | +45% | **+214%** |
| Share whose earnings fell next year | **80%** | 60% | 49% | 37% | 29% | 23% | 24% |
| Revenue growth next year (median) | −1% | +2% | +4% | +6% | +8% | +12% | +18% |

**Reading.** A low P/E usually meant earnings had just spiked (+36% last year) and were about to fall (−29% next year,
80% of the time). A P/E of 100+ usually meant earnings were temporarily depressed and about to recover (+214%). The
market priced both correctly on average, so the stocks' returns ended up similar.

### 6.3 Peers, sectors and own history (H2, H3, H4)

| Horizon | Within sector (11) | Within industry (SIC2) | Within closest peers (SIC3) | Peer minus raw (SIC3, paired) | Across sectors (H3) | vs own 5-year history (H4) |
|---|---|---|---|---|---|---|
| Next day | +0.0034 | +0.0028 | +0.0019 | −0.0019 | −0.0075 | +0.0006 [−0.0033, +0.0043] |
| Next week | +0.0014 | +0.0015 | +0.0001 | −0.0023 | −0.0092 | −0.0016 |
| Next month | +0.0023 [−0.0233, +0.0255] | +0.0032 [−0.0169, +0.0222] | −0.0008 [−0.0198, +0.0174] | −0.0074 | −0.0119 [−0.0704, +0.0433] | −0.0036 [−0.0180, +0.0110] |
| Next quarter | +0.0026 | +0.0064 [−0.0258, +0.0393] | −0.0000 [−0.0330, +0.0363] | −0.0051 | −0.0323 [−0.1129, +0.0478] | −0.0180 [−0.0559, +0.0197] |
| Late window, next quarter | +0.0718 (t 2.5) | +0.0885 (t 2.6) | +0.0962 (t 3.1) | | +0.0321 | −0.0322 |

Verdicts:
- **Against peers — doesn't work.** Within industry and within closest peers, the test could see a realistic edge at
  the next week, month and quarter and found none (e.g. SIC3, next month: rules out edges above 0.027). Sector
  peers: can't tell yet (needs ~1.3–2.4× the data). The peer version was never better than the raw version: all
  paired differences are slightly *negative* and none differs from zero. So the Asness–Porter–Stevens prediction that
  peer-relative value beats raw value did not show up for P/E here.
- **Across sectors — can't tell yet, and won't be measurable soon.** With only 11 sectors per day the test can see
  only edges of 0.08–0.12 at a month to a quarter. It would need 5–9× the data. The point estimates are slightly
  negative: dear sectors did a little better in 2017–2024, the technology era.
- **Against its own history — doesn't work** at the next day, week and month (it rules out edges above 0.006 / 0.011
  / 0.021). Next quarter: can't tell yet (needs ~1.1×). The late window is negative: stocks cheap relative to their own
  past kept lagging.

### 6.4 Where might it work? Sectors, subgroups, years (exploratory)

![Sectors](figures/fig3_pe_ic_by_sector.png)

**Inside each sector: no sector passes.** The strongest are health care (+0.046 at a quarter, t 1.6) and consumer
staples (+0.017), which lean positive, and energy (−0.036, t −0.9), which leans negative, the cyclical pattern. 0 of 44
sector cells reach |t| ≥ 3.

| Subgroup (IC at next day / week / month / quarter) | Result |
|---|---|
| Large / mid / small third by size | All within ±0.015; small names lean positive (+0.010 next day, t 2.2) |
| **Loss-making names** (E/P < 0: a smaller loss relative to price ranks "cheaper") | **+0.023 (t 4.8) / +0.029 (t 3.1)** / +0.034 (t 1.9) / +0.040 (t 1.2). Late window +0.008 / −0.006 |
| Profitable names (P/E defined) | −0.005 / −0.010 / −0.012 / −0.017; none significant |
| Cyclical / defensive / other industries | Defensive +0.012 next day (t 3.1, late +0.009); cyclical −0.011 at a quarter (t −0.4) |
| Low / mid / high revenue growth | Low-growth +0.010 next day (t 2.98, just under the bar) |
| Low / mid / high ROE | High-ROE names: **cheap did worse** (−0.034 at a month, t −2.5; −0.058 at a quarter, t −2.5). Low-ROE: cheap did better (+0.023, t 1.4) |
| SPY above / below its 200-day average | +0.004 vs +0.017 at a month; difference not significant |

108 cells (years excluded): 3 with |t| ≥ 3 (0.3 expected by chance), 1 passes Benjamini–Hochberg at 5%. All 3 are
next-day or next-week cells. The robust one is **loss-makers**: among unprofitable companies, the ones losing the most
relative to their market value did worse the next day and week. That matches the distress literature in section 1 of
the fundamentals study (Campbell, Hilscher & Szilagyi 2008): it is a distress effect, not a P/E effect.

![Years](figures/fig4_pe_ic_by_year.png)

**Year by year, all names** (next-month IC; t uses 1-month blocks):

| Year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025–Apr 2026 (late) |
|---|---|---|---|---|---|---|---|---|---|
| Next month, IC (t) | +0.020 (0.7) | −0.040 (−1.5) | −0.034 (−1.0) | −0.055 (−1.8) | +0.076 (1.6) | +0.066 (1.7) | +0.006 (0.2) | +0.014 (0.5) | +0.033 (1.3) |
| Next quarter, IC | +0.018 | −0.078 | −0.076 | −0.085 | +0.142 | +0.092 | +0.001 | +0.033 | +0.073 |

No single year is significant at the month horizon. Quarter-horizon t-values are omitted: 63-session windows
overlap across the 1-month blocks, which would overstate them.

**Reading.** P/E switches sign like a style bet. Expensive won in 2018–2020, the growth/technology run. Cheap won in
2021–2022, the value rebound and rate shock, and again in 2025–early 2026. Averaged over 2017–2024 the swings cancel.
Knowing the market's trend at the decision did not tell us which regime we were in (the SPY-200-day split above, and
fundamentals experiment 07). So the swings are visible only afterwards.

### 6.5 Cheapest-minus-dearest portfolio with costs

![Cumulative spread](figures/fig5_cheap_minus_dear_cumulative.png)

| Rebalance | Gross per year, all names (discovery) | Turnover per rebalance (both books) | Net per year (10 bp/side) | Profitable only, net per year | Late window, profitable only, net per year |
|---|---|---|---|---|---|
| Daily | −1.1% | 0.02 | −2.4% | −3.1% | +1.5% |
| Weekly | −1.7% | 0.08 | −2.5% | −3.2% | +1.7% |
| Monthly | −2.7% | 0.23 | −3.3% | −3.6% | +4.0% |
| Quarterly | −3.4% | 0.51 | −3.8% | −3.3% | +6.9% |

No discovery spread differs from zero (|t| ≤ 0.7). The all-names spread is negative in the late window too (−6.8%/yr
at a month), even though the IC was positive. The reason is that the dearest fifth is mostly loss-makers, and 2025's
junk rally lifted them. The point estimates say a "buy low P/E, sell high P/E" portfolio lost money before and after
costs in 2017–2024.

### 6.6 What does a P/E line up with? (correlations; [03_results.txt](03_results.txt) parts A–B)

![Correlations](figures/fig6_pe_correlations.png)

Mean monthly rank correlation with E/P, 2017–2024 (positive = low-P/E stocks have more of it):

| Strongly linked (\|r\| ≥ 0.4) | Moderately linked (0.2–0.4) | Barely linked (< 0.2) |
|---|---|---|
| EBIT/EV +0.87, normalised E/P +0.69, ROE +0.57, cash-flow yield +0.52, FCF yield +0.49, ROA +0.47, ROIC +0.46, accruals +0.44, shareholder yield +0.43; **next year's earnings growth −0.44** (look-ahead) | operating margin +0.39, sales/price +0.38, net share issuance −0.36, F-score +0.33, dividend yield +0.32, book/price +0.30, next year's revenue growth −0.29, gross margin −0.24, volatility −0.21, past-year earnings growth +0.20 | leverage −0.13, beta −0.14, revenue growth −0.10, momentum −0.08, size +0.06, gross profit/assets +0.07, asset growth 0.00 |

What explains a stock's P/E rank (median per-month R²): profitability alone 0.40, sector alone 0.13, risk 0.03, growth
0.02, size 0.01. All together 0.54. Among profitable names everything explains 0.48, and adding *next year's* earnings
growth (look-ahead) raises it to 0.55.

**Reading.**
- A low P/E mostly comes with being profitable (losses rank as "most expensive") and with high cash yields. It also
  comes with high accruals: earnings running ahead of cash, a warning sign. And it comes with earnings that just
  rose (+0.20 past-year growth) and are about to fall (−0.44 next-year growth).
- P/E is nearly the same signal as EBIT/EV (+0.87), so testing both double-counts one idea.
- High P/E companies issue more shares (−0.36), are more volatile, and are expected to grow.

### 6.7 Does P/E add anything once the rest is known? (H6)

| After accounting for... | Next day | Next week | Next month | Next quarter | Late, next quarter |
|---|---|---|---|---|---|
| (raw E/P on the same rows) | +0.0038 | +0.0024 | +0.0058 | +0.0038 | |
| C1 style (size, beta, volatility, momentum, 1-month return) | +0.0031 | +0.0008 | +0.0002 | −0.0014 | +0.1006 (t 3.4) |
| C2 = C1 + book/price, sales/price, FCF/price | +0.0012 | −0.0015 | −0.0022 [−0.0179, +0.0122] | −0.0031 | +0.0839 (t 4.6) |
| C3 = C2 + ROE, gross profit/assets, FCF margin | −0.0006 | −0.0025 | −0.0025 [−0.0121, +0.0066] | −0.0080 [−0.0211, +0.0051] | +0.0389 (t 2.8) |
| C4 = C3 + revenue growth | −0.0010 | −0.0032 | −0.0039 [−0.0139, +0.0052] | −0.0088 [−0.0221, +0.0045] | +0.0338 (t 2.6) |

**Verdict: doesn't work.** After the other value ratios and quality are accounted for, P/E's own contribution is zero
at every horizon. The test is now sharp: at a month it rules out anything above 0.013, less than half a realistic
edge. The interval shrinks from ±0.03 (raw) to ±0.01 (after C3). That shows most of P/E's month-to-month swings were
quality and value *style* swings, which other measures carry as well. In the late window the 2025–26 cheapness payoff
also shrinks by half once quality is included.

### 6.8 Does a change in P/E mean anything? (H5)

![P/E change](figures/fig7_pe_change.png)

A P/E changes because the price moved or because a new quarter changed the earnings. Over a day or a week, 95–99% of
P/E changes are pure price moves. Over a quarter, 61% of rows include a new quarter.

| Change window = horizon | P/E fell (total) | ...because the price fell | ...because earnings rose | Earnings part net of price, new-quarter days only (H5x) |
|---|---|---|---|---|
| Day → next day | **+0.0178 (t 5.7)** | **+0.0173 (t 5.3)** | +0.0039 (t 3.3) | **+0.0332 (t 3.5)**, 267 days; late +0.0149 (t 0.7, 44 days) |
| Week → next week | **+0.0206 (t 4.5)** | **+0.0179 (t 3.5)** | +0.0027 (t 1.1) | +0.0160 (t 1.5): can't tell yet (needs ~4×) |
| Month → next month | +0.0150 (t 2.3) | +0.0164 (t 1.8) | +0.0015 (t 0.3) | +0.0106 (t 0.9): can't tell yet (needs ~1.2×) |
| Quarter → next quarter | −0.0023 (t −0.1) | +0.0091 (t 0.6) | −0.0085 (t −0.5) | −0.0091 (t −0.6): doesn't work; late +0.0346 (t 2.7) |
| Late window, day / week | +0.0095 / +0.0040 | +0.0087 / +0.0006 | +0.0028 / +0.0004 | |

**Reading.**
1. **A P/E that fell over the last day or week was followed by outperformance the next day or week. That is real
   (t 4.5–5.7) but it is not about P/E.** The price part carries almost all of it. It is the documented short-term
   reversal effect (stocks that just dropped bounce; Jegadeesh 1990), seen through the P/E denominator. It fades by a
   month and is gone by a quarter. It was weaker in the late window. A daily-rebalanced reversal strategy has high
   turnover; it is not tested net of costs here, and it is a price signal the price-based modules already see.
2. **The earnings part of a P/E change works for one day.** On the day after a new quarter becomes visible,
   companies whose trailing earnings rose (net of the recent price move) beat the market the next day: IC +0.033
   (t 3.5) over 267 such days in 2017–2024. The late window has the same sign but is small (+0.015, t 0.7, 44 days).
   Over a week it fades to +0.016 (can't tell yet), and it is gone at a month and a quarter (doesn't work in
   discovery, positive in the late window). This is post-earnings-announcement drift lasting about a day (Bernard &
   Thomas 1989), timed by the 10-Q filing date, which often comes days after the earnings press release. It is a
   lead for the earnings-release study (section 11), not a P/E rule.
3. **H5d was flawed, and that was caught.** The pre-registered "P/E change beyond the price move" (H5d) residualised
   the P/E change on the same window's return using ranks. On days with no new quarter, the P/E change *is* the price
   change. The rank regression left a small linear slope on the return rank, and a rank IC turns even a tiny slope into
   the full reversal ranking. On rows with no new quarter at all, H5d still showed t 3.9 at a week (+0.020). So H5d
   measured reversal, not P/E. H5x replaces it with the earnings change itself, net of the return, on the days that
   have one.

## 7. Robustness

| Check | Result |
|---|---|
| Enter one session later (H1s) | Same as H1 to the third decimal at every horizon |
| Keep share-scale and implausible-E/P rows (H1r) | IC changes by ≤ 0.0006 |
| Profitable names only (P/E defined) | Slightly negative at every horizon, never significant |
| Normalised (5-year average) earnings | +0.011 at a month, +0.026 at a quarter (t 1.2). The best of the variants, still not significant. Fits the cyclical finding: normalised earnings avoid the peak-earnings trap. |
| Survivorship | Delisted names included and held at their last close. Fundamentals study: the pessimistic "distressed stop = −100%" bound changed nothing. |
| Month-end decisions, 1–12 months (03 part D) | Same answer: +0.004..+0.011 |
| Multiple testing | 3 of 108 exploratory cells at \|t\| ≥ 3 vs 0.3 expected. Only next-day/next-week cells, explained by distress and reversal. |

## 8. Discussion

**Why P/E does not predict returns here.** A P/E is public. Every investor sees it at the same moment, and the price
already reflects it. More precisely, a P/E *is* the market's forecast of the earnings path: low when earnings are at a
peak and expected to fall, high when they are depressed or growing (section 6.2). If that forecast is right on average,
which it was here, a low P/E and a high P/E earn about the same. To profit you have to forecast the earnings better
than the market, not read the ratio. The fundamentals study showed how much that is worth: knowing *next* year's
earnings change was worth +21%/yr between the top and bottom fifths.

**Why people still quote it.**
1. P/E summarises expectations, so it says *what has to happen* for a stock to work: a P/E of 60 needs years of growth.
2. It flags traps. In cyclicals a low P/E at peak margins came before losses (the earlier study, mostly
   semiconductors).
3. Over decades and across markets the academic value premium was real (Basu 1977; Lakonishok et al. 1994), even
   though the US 2017–2024 window shows none. The value factor has had long droughts before (Arnott et al. 2021).

**What does carry information here.**
- *Quality* (ROE, FCF margin), modestly, in the fundamentals study's validation, though it reversed in 2025.
- *Distress*: deep losses relative to market value, among loss-makers.
- *Short-term price reversal*.
- In cyclicals, *normalised* earnings over trailing ones.

None of these is "low P/E".

## 9. Limitations

- **One period, one market.** Liquid US stocks, 2017–2024, inside value's weakest decade. A longer history (CRSP/
  Compustat, 1960s+) would tell whether a small P/E edge exists; our MDE leaves room for one about half a realistic size.
- **Coverage 76%.** Foreign filers, new IPOs, multi-class companies and 52/53-week fiscal years are missing (section
  4.3). Mega-caps such as GOOGL (before mid-2024), V, COST, BRK and XOM are not in the test.
- **Trailing earnings only.** No point-in-time consensus forecasts were available, so forward P/E, which is what most
  investors quote, is untested.
- **GAAP net income**, including one-offs such as write-downs and gains. "Adjusted" earnings, as analysts use them,
  are not in the SEC data.
- **Equal-weight, top 1,000.** Small caps, where value effects are reported larger, are not covered.
- **The late window was partly seen** (section 5), so its positive result is a replication hint, not a test.

## 10. Conclusion

| Question | Answer (plain) |
|---|---|
| Was the earlier finding "no correlation" right? | **Yes**, for the market as a whole (IC +0.010 at a month, t 0.7). Except cyclicals, where a low P/E was a warning. |
| Does a low P/E predict beating the market next day / week / month / quarter? | **No sign of it in 2017–2024**, at any horizon. Can't tell yet whether a small edge (below ~0.03–0.04 IC) hides underneath. |
| Against sector / industry / closest peers? | **Doesn't work** against industry and closest peers. Sector peers: can't tell yet. Never better than the raw ratio. |
| Cheap sectors vs dear sectors? | **Can't tell yet.** 11 sectors are too few; it would take 5–9× the data. |
| Cheap vs its own history? | **Doesn't work** (day to month); can't tell yet at a quarter. |
| Correlation with other fundamentals? | **Strong.** Profitability, cash yields, EBIT/EV (+0.87), and next year's earnings growth (−0.44). |
| Does P/E add anything beyond those? | **Doesn't work.** Zero with a tight interval at every horizon. |
| Does a change in P/E mean anything? | **Short-term, yes, but it is price reversal, not P/E.** The earnings part helps for one day after a new quarter is filed (t 3.5), then fades. |
| Does it depend on the year? | **Yes, strongly.** Expensive won 2018–2020; cheap won 2021–2022 and 2025–26. Not predictable in advance with the trend test. |

**For CynolycusBot:** do not add trailing P/E as a ranking feature or filter. If a fundamentals block enters a
retrain, the quality items carry everything P/E does and more.

## 11. Next testable variants

1. **Earnings-release timing** *(Optional / Outside Roadmap)*. The only P/E-related signal with a pulse is the
   earnings part on the day after a new quarter becomes visible. The 10-Q filing date is often days after the
   earnings press release. Re-test using the 8-K Item 2.02 release timestamp, which the repo already archives
   (`signals/events/sec_earnings_releases.py`), together with the "miss the market shrugs off" exclusion. That is the
   repo's one working earnings-reaction signal (long-horizon study Part 4).
2. **Forward P/E** *(Optional / Outside Roadmap)*. It needs point-in-time consensus estimates (paid data). It is what
   most investors quote.
3. **Cyclical confirmation** *(Optional / Outside Roadmap)*. The cyclical "low P/E = warning" rule needs unseen data.
   The first clean window is decisions after 2026-04 with returns ending after the sealed periods.
4. **Roadmap-aligned:** none of these blocks the retraining plan. The relevant roadmap item is the fundamentals
   ablation arm (context-block pattern). This study says to leave P/E out of it and keep the quality items.

## 12. Reproducibility

Run from the repository root. Python 3.12.3, pandas 2.3.2, numpy 2.2.6, scipy 1.13.1. Repository at commit 49a4f67a
plus this folder. Seeds: bootstrap seed 7, 2,000 draws. No GPU. Runtime: panel ~2 minutes, tests ~25 minutes,
correlations ~2 minutes (6-core WSL2).

```
.venv/bin/python research/pe_study_2026-12-17/01_build_daily_panel.py > research/pe_study_2026-12-17/01_build_log.txt
.venv/bin/python research/pe_study_2026-12-17/00_coverage_check.py   > research/pe_study_2026-12-17/00_coverage.txt
.venv/bin/python research/pe_study_2026-12-17/02_pe_tests.py         > research/pe_study_2026-12-17/02_results.txt
.venv/bin/python research/pe_study_2026-12-17/03_pe_correlations.py  > research/pe_study_2026-12-17/03_results.txt
.venv/bin/python research/pe_study_2026-12-17/04_figures.py
```

`PE_SMOKE=1` runs 02 on every 15th session, as a code check only.

| Input (read-only) | Built by | sha256 (first 16) |
|---|---|---|
| `Data/research/fundamentals/sec_pit_facts.parquet` | `signals/events/sec_fundamentals.py --extract-pit` | 92491fcd4c9cf3f6 |
| `Data/research/fundamentals/pit_security_cik_map.parquet` | `signals/events/sec_ticker_history.py` | 4f2170d04f07c898 |
| `Data/research/fundamentals/panel_monthly_v2.parquet` | `research/fundamentals_2026-12-01/02_build_panel.py` | 535963cd1ba610fa |
| `Data/research/fundamentals/px_adj.parquet`, `px_raw.parquet` | same (price cache) | c1b7915e986a45f7, 5b02e106e4765924 |
| `Data/research/sector_identity/sector_identity_pit.parquet` | `signals/group_state/identity_sectors.py` | 24cab14957c9d316 |
| **Output** `Data/research/pe_study/daily_panel_v1.parquet` | `01_build_daily_panel.py` | fd7ca93a841a0bf0 |

| File | Contents |
|---|---|
| [pestats.py](pestats.py) | IC, block bootstrap, residualisation, spreads, verdict rules |
| [outputs/ic_summary.csv](outputs/ic_summary.csv) | every test line (discovery and late) |
| [outputs/subgroups.csv](outputs/subgroups.csv) | exploratory grid with BH q-values |
| `outputs/pe_buckets.csv`, `spreads.csv`, `change_ic.csv`, `peer_minus_raw.csv`, `correlations.csv`, `pe_forecasts_growth.csv`, `monthly_long_horizons.csv`, `spread_ep_h*_{disc,late}.csv` | tables behind the figures |

## Sources

Academic and practitioner sources (bibliographic details checked by web search on 2026-12-17; full texts not
re-read for this report):

- S. Basu, "Investment Performance of Common Stocks in Relation to Their Price-Earnings Ratios: A Test of the
  Efficient Market Hypothesis," *Journal of Finance* 32(3), June 1977, 663–682.
  [EconBiz record](https://econbiz.de/Record/investment-performance-of-common-stocks-in-relation-to-their-price-earning-ratios-a-test-of-the-efficient-market-hypothesis-basu/10001881485).
  The 1957–71 sample is from the paper's abstract and secondary summaries.
- E. F. Fama & K. R. French, "The Cross-Section of Expected Stock Returns," *Journal of Finance* 47(2), June 1992,
  427–465. [IDEAS/RePEc](https://ideas.repec.org/a/bla/jfinan/v47y1992i2p427-65.html).
- J. Lakonishok, A. Shleifer & R. W. Vishny, "Contrarian Investment, Extrapolation, and Risk," *Journal of Finance*
  49(5), December 1994, 1541–1578. [IDEAS/RePEc](https://ideas.repec.org/a/bla/jfinan/v49y1994i5p1541-78.html).
- C. Asness, R. B. Porter & R. Stevens, "Predicting Stock Returns Using Industry-Relative Firm Characteristics,"
  AQR working paper, 2000. [AQR](https://www.aqr.com/Insights/Research/Working-Paper/Predicting-Stock-Returns-Using-IndustryRelative-Firm-Characteristics).
- R. Arnott, C. Harvey, V. Kalesnik & J. Linnainmaa, "Reports of Value's Death May Be Greatly Exaggerated,"
  *Financial Analysts Journal*, 2021. [Duke Scholars](https://scholars.duke.edu/publication/1472748).
- K. Hou, C. Xue & L. Zhang, "Replicating Anomalies," *Review of Financial Studies* 33(5), 2020, 2019–2133.
  [IDEAS/RePEc](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html).
- R. D. McLean & J. Pontiff, "Does Academic Research Destroy Stock Return Predictability?" *Journal of Finance* 71(1),
  2016, 5–32. [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32).
- C. R. Harvey, Y. Liu & H. Zhu, "...and the Cross-Section of Expected Returns," *Review of Financial Studies* 29(1),
  2016. [DOI 10.1093/rfs/hhv059](https://doi.org/10.1093/rfs/hhv059).
- N. Jegadeesh, "Evidence of Predictable Behavior of Security Returns," *Journal of Finance* 45(3), 1990, 881–898.
  [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:45:y:1990:i:3:p:881-98).
- V. L. Bernard & J. K. Thomas, "Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?"
  *Journal of Accounting Research* 27 (Supplement), 1989, 1–36.
  [EconPapers](https://econpapers.repec.org/RePEc:bla:joares:v:27:y:1989:i::p:1-36).
- J. Y. Campbell & R. J. Shiller, "Valuation Ratios and the Long-Run Stock Market Outlook," *Journal of Portfolio
  Management* 24(2), 1998, 11–26 (DOI 10.3905/jpm.24.2.11); update as NBER Working Paper 8221, 2001.
  [NBER](https://www.nber.org/papers/w8221).
- J. Y. Campbell, J. Hilscher & J. Szilagyi, "In Search of Distress Risk," *Journal of Finance*, 2008, as cited in the
  fundamentals study. [NBER w12362](https://www.nber.org/papers/w12362).

Data sources (local, point-in-time research caches):

- U.S. Securities and Exchange Commission, EDGAR XBRL company facts (as first reported) and EDGAR full-text search for
  the security→filer map; SEC Financial Statement Data Sets (SUB table) for point-in-time SIC codes.
  [EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces),
  [Financial Statement Data Sets](https://www.sec.gov/dera/data/financial-statement-data-sets). Rolling data, no
  publication date.
- Alpaca Markets, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars) (SIP daily bars,
  adjusted and unadjusted), undated documentation.
- Earlier repo work: [fundamentals study](../fundamentals_2026-12-01/README.md),
  [identity sectors](../sector_identity_2026-12-15/README.md).
