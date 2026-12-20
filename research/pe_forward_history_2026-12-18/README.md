# Does P/E matter? Trailing P/E, forward P/E and PEG, from 1951 to 2026

*Research report, 2026-12-18. Second part of the [P/E study of 2026-12-17](../pe_study_2026-12-17/README.md),
which tested trailing P/E daily to quarterly on 2017–2026 data. Everything here is reproducible from the scripts in
this folder (Section 12).*

## Abstract

People quote the price-to-earnings ratio (P/E) constantly as a way to tell cheap stocks from expensive ones. We
test whether it helps, in three ways.

1. **Seventy-five years of history.** We use Fama and French's US portfolios sorted on earnings yield (E/P = 1/P/E)
   from July 1951 to April 2026.
   - From 1963 to 2006, the cheapest tenth of stocks beat the most expensive tenth by 8.9% a year when every
     company counts equally (t = 4.6). Among big companies (value-weighted) the gap was 6.0% a year, but too
     noisy to be sure (t = 2.2).
   - Since 2007, the gap has been +1.5% a year equal-weighted and −2.7% a year among big companies.
   - For smaller stocks, the old premium would have shown up in 19 years of data and did not. For big companies,
     the premium was always so noisy that **about 50 years of data are needed to tell it from zero**. "It used to
     work and stopped" can't be proven or disproven there.
2. **Forward P/E and PEG on 37,398 earnings releases** of the 1,000 most liquid US stocks (2017–April 2026), every
   number as it was known before the release.
   - A forward P/E built on the analyst consensus did not predict the reaction to the report. It was no better than
     trailing P/E: the two differ in predictive power by less than 0.01 in rank correlation, a tightly measured
     difference.
   - PEG (P/E divided by growth) did no better. A low trailing PEG, if anything, did worse over the next quarter.
   - Companies with a record of meeting their numbers were no exception.
3. **The timing question.** Does P/E matter quarter to quarter, as earnings come out, rather than day to day? The
   cheap-minus-expensive return on report days was −0.5% (t = −1.6). The test was large enough to see the old
   premium if it arrived on report days.

What *does* move prices at a report is whether the company beats or misses the consensus. In 2017–2024 the move
averaged about +1% on a beat and −3% on a miss, regardless of P/E, and the outcome is only known after the report.
A perfect-foresight P/E, built on next year's *actual* earnings, has a rank correlation of +0.10 with the next
quarter's return (t = 3.7). The consensus forward P/E has −0.02. **P/E is a forecast of earnings that prices
already contain. The edge lies in the part of future earnings nobody can forecast.**

## 1. Introduction

The P/E ratio is everywhere: in broker screens, in TV commentary, and in rules of thumb like "buy below 15". The
[first part of this study](../pe_study_2026-12-17/README.md) found the following for liquid US stocks in 2017–2024:

- A low **trailing** P/E did not predict returns at any horizon from a day to a quarter. The rank correlation was
  between −0.001 and +0.007.
- It did not work against industry or closest-peer averages, or against the stock's own history.
- It added nothing beyond quality and other value measures.
- Its sign flipped from year to year.

The user asked four follow-up questions, each answered here:

1. **Forward P/E.** Forward P/E prices a company on what analysts expect it to earn, not on what it has earned.
   Does that work better?
2. **PEG.** Does dividing P/E by growth help?
3. **Meeting targets.** Forward P/E rests on a forecast. Does it work when the company actually hits its numbers,
   and does the market price hits and misses accordingly?
4. **History and timing.** Did P/E *use to* work before the last decade? And does it matter mostly quarter to
   quarter, when earnings reports come out, rather than day to day?

**What "work" means here.** We ask whether a low P/E picks stocks that later beat other stocks (cross-sectional
stock picking), the way P/E is usually quoted. Whether the *market's* overall P/E predicts the market's next ten
years is a different question with a different answer ([Campbell & Shiller 1998](https://www.nber.org/papers/w8221)).
That question is not tested here.

## 2. Background

- **The original evidence.** Low-P/E stocks beat high-P/E stocks in 1957–1971
  ([Basu 1977](https://econbiz.de/Record/investment-performance-of-common-stocks-in-relation-to-their-price-earning-ratios-a-test-of-the-efficient-market-hypothesis-basu/10001881485)).
  Later work folded P/E into the broader "value" effect
  ([Fama & French 1992](https://ideas.repec.org/a/bla/jfinan/v47y1992i2p427-65.html);
  [Lakonishok, Shleifer & Vishny 1994](https://ideas.repec.org/a/bla/jfinan/v49y1994i5p1541-78.html)).
- **Why it might have worked.** Investors over-extrapolate growth. Value stocks then deliver better earnings
  surprises than expected, and a large part of the value premium arrived *at earnings announcements*
  ([La Porta, Lakonishok, Shleifer & Vishny 1997](https://econpapers.repec.org/RePEc:bla:jfinan:v:52:y:1997:i:2:p:859-74)).
  Growth stocks react asymmetrically, falling hard on bad news
  ([Skinner & Sloan 2002](https://ideas.repec.org/a/spr/reaccs/v7y2002i2d10.1023_a1020294523516.html)). These are
  the basis for the user's "it matters at earnings time" hypothesis.
- **Why it might have stopped.** Published anomalies shrink by at least about a third after publication
  ([McLean & Pontiff 2016](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)). Value has
  struggled since about 2007.
  - [Fama & French (2021)](https://www.chicagobooth.edu/review/value-stock-premium-shrinking) put the big-stock
    value premium at 4.3% a year in 1963–1991 and 0.6% in 1991–2019. Value's volatility makes the difference hard
    to tell from chance.
  - Others argue that value is not dead
    ([Israel, Laursen & Richardson 2021](https://lbsresearch.london.edu/id/eprint/1791);
    [Arnott, Harvey, Kalesnik & Linnainmaa 2021](https://people.duke.edu/~charvey/Research/Published_Papers/P149_Reports_of_values.pdf)).
- **Early data may flatter value.** Compustat added firms with their history back-filled, which can inflate
  pre-1963 value results ([Kothari, Shanken & Sloan 1995](https://ideas.repec.org/a/bla/jfinan/v50y1995i1p185-224.html)).
  We therefore start the main tests in 1963.
- **PEG.** P/E divided by expected growth was described by Mario Farina (1969) and popularized by Peter Lynch's
  *One Up on Wall Street* (1989), with a PEG of 1 as "fairly priced"
  ([overview](https://www.wikipedia.org/wiki/PEG_ratio); secondary source).
- **Earnings drift.** Prices used to keep drifting after a surprise
  ([Bernard & Thomas 1989](https://econpapers.repec.org/RePEc:bla:joares:v:27:y:1989:i::p:1-36)). For large stocks,
  that drift is reported to have disappeared since about 2006
  ([Martineau 2022](https://ideas.repec.org/a/now/jnlcfr/104.00000122.html)). Two later papers dispute this.

## 3. Hypotheses and verdict rules

All hypotheses, signals, windows and verdict rules were written into the headers of
[01_long_history.py](01_long_history.py) and [03_forward_tests.py](03_forward_tests.py) **before the first run**.
No rule was changed afterwards. Section 9 lists the post-run edits (none touched a number).

**Long history** (value-weighted decile spread primary; equal-weighted shown):

| | Question | How |
|---|---|---|
| L1 | Did low P/E beat high P/E in 1963–2006? | cheapest tenth minus most expensive tenth, annualized |
| L2 | Has it since 2007? | same, 2007-01..2026-04 |
| L3 | Is the post-2007 premium lower (has it stopped)? | difference of the two periods |
| L4 | Did publication (Basu 1977) shrink it? (exploratory) | 1977–2006 vs 1963–1976 |

**Our data, earnings-event study** (2017–April 2026):

| | Question |
|---|---|
| F1 | Does a low **forward** P/E (consensus) predict the report reaction, the next quarter after the report, and the full quarter? *(primary)* |
| F2 | Trailing P/E on the same releases, and forward minus trailing (does looking forward help?) |
| F3 | Does a low **PEG** (forward and trailing) predict returns? Also on the daily panel at 1, 5, 21 and 63 sessions |
| F4 | Does forward P/E work for companies that **met or beat consensus in all four previous quarters**? |
| F5 | Is the report **priced accordingly**? Reaction to beats, meets and misses by forward-P/E third (descriptive) |
| F6 | The ceiling: how well would a P/E on **next year's actual earnings** do? (look-ahead by design) |
| F7 | After the report: does the surprise or the updated P/E predict the next 60 sessions? (the surprise is a positive control) |
| T1 | Does low P/E pay on **report days** rather than ordinary days? (the user's timing hypothesis) |

**Verdicts** (the same plain rules as part 1):

| Verdict | Rule |
|---|---|
| **Works** | \|t\| ≥ 3 |
| **Hint** | 2 ≤ \|t\| < 3; not proven |
| **Doesn't work** | \|t\| < 2, and the test was sharp enough to see a realistic edge. Its *detectable effect*, 2.8 standard errors, must be no bigger than that edge. |
| **Can't tell yet** | The test was not sharp enough; we say how much more data it would need |

The realistic edges are fixed in advance:

- For the long history, the 1963–2006 premium itself.
- For the event study:
  - a rank correlation of **0.03** around the report: a month's worth of a quality-sized signal arriving at the
    report, which is the user's hypothesis;
  - **0.051** for the 60 sessions after the report;
  - **0.052** for the full quarter.
- For daily tests, part 1's scale: 0.03 at a month, scaled by the square root of the horizon.

## 4. Data

**Long history.** We use the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
file "Portfolios Formed on Earnings/Price", created from the October 2026 CRSP database.

- **Universe:** every NYSE, AMEX and NASDAQ stock with positive earnings.
- **Sorting:** stocks are re-sorted each June into tenths of E/P, using NYSE breakpoints. E/P = earnings before
  extraordinary items for the fiscal year ending in the prior calendar year, divided by the market value at the
  end of that December.
- **Loss-makers** (E ≤ 0) form their own portfolio.
- **Weighting:** value-weighted, where big companies dominate (the investable version), and equal-weighted,
  where small companies dominate.
- **Coverage:** 898 months, 1951-07 to 2026-04, with about 250 stocks per tenth.
- **Context factor:** the Fama-French book-to-market factor HML, from 1926.
- **Truncation:** months after April 2026 are not used, matching our own data's stop.

**Our data.** All inputs are point-in-time: only what was known before each decision is used.

- **Universe.** Each month, the 1,000 most liquid US stocks at the prior month-end, price at least $3. Delisted
  companies are included and held at their last price. This is the part-1 panel.
- **Earnings releases.** Every SEC **8-K with item 2.02** ("results of operations": the earnings release), with its
  acceptance time to the second, from EDGAR. This covers delisted companies too. Older filing pages were
  downloaded for 868 heavy filers so that the history reaches 2016. They were merged with the Yahoo Finance
  earnings calendar (stated report times).
  - **Release time** = the earlier of the two. The decision point is the close of the last session dated *before*
    the release day, so no decision can see the reaction, even for after-close reports.
  - 87% of releases have an 8-K; the rest are Yahoo-only, mostly foreign filers. Where both exist they agree within
    an hour 59% of the time.
- **Analyst numbers.** From Yahoo:
  - the consensus EPS estimate for the quarter about to be reported;
  - reported EPS on the analysts' (street) basis.

  Yahoo keeps the *final* consensus, the one standing just before the report, which is what an investor saw at
  our decision point. **The consensus for later quarters is never used**: its stored value is only final months
  later, and analysts revise it as news arrives, so using it would leak the future.
- **Prices.** Daily closes (Alpaca, SIP feed).
  - Yahoo EPS is restated for every later stock split. Our P/E therefore divides it by the raw price restated for
    the splits found in the price files. All eight checked splits were detected correctly: NVDA 4:1 and 10:1, AAPL
    4:1, TSLA 5:1 and 3:1, AMZN 20:1, GOOGL 20:1, WMT 3:1, AVGO 10:1, CMG 50:1.
  - A split after April 2026 is invisible to us. It makes Yahoo EPS look too small: KLAC's quarterly EPS shows as
    0.88, about a tenth of the real figure.
  - We therefore drop analyst-basis numbers for the 32 companies whose analyst-basis E/P runs below 0.6× their
    filing-based E/P. This also removes a few companies whose *filing* numbers were the wrong side, such as IBKR,
    where the analyst numbers were right.
- **Trailing GAAP earnings** come from SEC XBRL filings as first reported (part 1's data layer). Trailing growth =
  the latest 12-month net income against the 12-month figure a year earlier, both as filed by then.

**Sample.** There are 37,398 releases of 1,909 companies; 31,782 fall in the discovery window.

| year | releases | with 8-K | with consensus | forward P/E known | filing E/P known |
|---|---|---|---|---|---|
| 2017 | 3,810 | 88% | 81% | 77% | 79% |
| 2019 | 3,897 | 87% | 86% | 82% | 79% |
| 2021 | 4,004 | 86% | 90% | 82% | 75% |
| 2023 | 4,047 | 87% | 92% | 88% | 85% |
| 2025 | 4,080 | 87% | 94% | 90% | 85% |

**Survivorship.** Consensus coverage is survivor-shaped. Companies still trading in 2026 have a consensus on 94% of
releases, against 72% for companies that later disappeared. Section 7 tests what this does to the results.

## 5. Methods

- **Rank IC.** Our main statistic is the rank correlation ("rank IC") between a signal and the stock's later return
  relative to the average stock. It runs from −1 to +1; 0 means no relation. Positive means cheap (low P/E) stocks
  did better. Useful stock-picking signals typically sit around 0.02–0.05.
- **Weekly cohorts.** In the event study, ranks are computed among the companies reporting in the same calendar
  week (weeks with at least 20 reports), then averaged over weeks.
- **Confidence intervals** come from a block bootstrap: weeks are resampled in 3-month blocks for the report
  window and 6-month blocks for the quarter windows. Each uses 2,000 draws, seed 7.
- **Comparisons** between two signals are paired, on identical releases.
- **Long history:** cheapest tenth minus most expensive tenth, monthly returns, annualized. The t-statistics come from a
  12-month block bootstrap; we also report CAPM alphas. *Years needed* to detect a premium p is
  (2.8 × annual volatility / p)².
- **Return windows** (each relative to an equal-weighted index of the universe):
  - **report window**: from the close before the release to one session after the first reaction, 2–3 sessions;
  - **post-report quarter**: the next 60 sessions after that;
  - **full quarter**: 63 sessions from the close before the release.
- **Discovery and late windows.** Discovery = releases in 2017–2024 whose window ends by 2024-12-31. The late window
  = 2025 to April 2026 releases whose window ends by 2026-04-30. Part 1 had already seen trailing results for
  that period, so it is a replication check, not a clean test.
- **Data cut-off.** Nothing after 2026-04-30 is loaded.

## 6. Results

### 6.1 Seventy-five years: did a low P/E use to work?

![Cheapest minus most expensive P/E tenth, 1951-2026](figures/fig1_long_history.png)

![Premium by period](figures/fig2_long_history_periods.png)

Cheapest-P/E tenth minus most-expensive tenth, % per year (95% interval; t):

| Period | Big companies (value-weighted) | All companies equally (equal-weighted) |
|---|---|---|
| 1951–1963 (early data, may overstate) | +10.2% (t 2.5) | +10.3% (t 4.0) |
| 1963–1976 (before Basu published) | +5.8% (t 1.1) | +8.1% (t 2.4) |
| 1977–2006 | +6.1% (t 1.8) | +9.3% (t 3.8) |
| **1963–2006 combined** | **+6.0%** [+0.8, +11.5] (t 2.2); CAPM alpha +7.1% (t 3.1) | **+8.9%** [+5.2, +12.7] (t 4.6) |
| **2007–April 2026** | **−2.7%** [−10.6, +5.6] (t −0.7) | **+1.5%** [−2.5, +6.1] (t 0.7) |
| Annual volatility of the spread | 15% | 11% |

Pre-registered verdicts (the full output is in [01_results.txt](01_results.txt)):

- **L1, did it work in 1963–2006?**
  - Equal-weighted: **Works** (t 4.6).
  - Value-weighted: **Hint** (t 2.2). Its CAPM alpha passes (t 3.1) because the spread fell when the market rose
    in 1977–2006, but the raw premium is not proven.
- **L2, has it since 2007?**
  - Equal-weighted: **Doesn't work**. 19 years were enough to see the old premium, and it was not there.
  - Value-weighted: **Can't tell yet**. At this volatility, the old 6%/yr premium needs about **53 years** of data
    to show up; there are 19.
- **L3, has it really fallen?**
  - Equal-weighted: −7.4%/yr, t −2.5, **Hint**.
  - Value-weighted: −8.7%/yr, t −1.8, **Can't tell**. The test cannot reliably see even a drop to zero.
- **L4, after publication.** Unchanged (+0.2%/yr equal-weighted difference), Can't tell.
- **By decade** (value-weighted): 1970s +12.6%, 1980s +3.2%, 1990s −0.3%, 2000s +14.0% (the dot-com bust), 2010s
  −5.2%, 2020s so far −5.2%.
- **The latest ten years:** −5.8%/yr value-weighted. Before 2016 the trailing ten-year figure never fell below
  −1.5%/yr; every lower reading came from windows ending 2016 or later, with the low of −8.5%/yr in the ten years
  to April 2020. Equal-weighted, the latest ten years are +3.3%/yr.
- **Context.** The book-to-market factor HML shows the same pattern: +5.7%/yr in 1963–2006 (t 3.1), −1.3%/yr since
  2007.

**Reading.** A low P/E used to pay, clearly among smaller companies, and it has not paid since 2007. Among the big
companies most people actually discuss, the historical premium was real in a CAPM sense but noisy. A 6%/yr edge
with 15%/yr swings was positive in only about two years out of three (1963–2006). Neither its existence before
2007 nor its disappearance after can be proven with the data that exist.

### 6.2 Trailing P/E in our data (recap of part 1)

On every trading day in 2017–2024, among the top 1,000:

- P/E, net of the recent-price bounce, had a rank IC of +0.003 (next day), +0.001 (week), +0.001 (month) and
  −0.001 (quarter). Verdict at every horizon: **Can't tell yet**, with the detectable effect 1.1–1.5× the realistic
  edge.
- Peer versions **Don't work**.
- After quality and other value measures, E/P adds **zero** (Doesn't work).

Details are in [part 1](../pe_study_2026-12-17/README.md).

### 6.3 Forward P/E

![Forward vs trailing at earnings time](figures/fig3_forward_vs_trailing.png)

Rank IC, discovery 2017–2024 (late window 2025–April 2026 in brackets). Forward P/E is from the consensus, among
profitable companies:

| Signal | Report window (2–3 sessions) | Next 60 sessions after the report | Full quarter (63 sessions) |
|---|---|---|---|
| **Forward P/E** (F1, primary) | **+0.004** (t 0.4) → **Doesn't work** [late +0.024] | −0.019 (t −0.6) → Can't tell, needs 2.6× [+0.053] | −0.020 (t −0.7) → Can't tell, needs 2.3× [+0.056] |
| Trailing P/E, filings | −0.001 → Can't tell (1.3×) | −0.009 | −0.008 [+0.094, t 2.4] |
| Trailing P/E, analyst-basis EPS | −0.000 → Doesn't work | −0.021 | −0.024 [+0.050] |
| 4 × next-quarter consensus | +0.007 → Doesn't work | −0.013 | −0.016 |
| **Forward minus trailing** (analyst basis, paired) | **+0.001** (detectable 0.007) | +0.002 (0.014) | +0.003 (0.013) |

**Answer to "does looking forward help?": no, measurably so.**

- Forward and trailing P/E rank companies almost identically: their correlation within a week's reporters is 0.97.
- Their predictive power differs by at most about 0.01, and the paired test is sharp enough to say so.
- Around the report itself, forward P/E **Doesn't work**: the test could have seen an edge of 0.03 and found 0.004.
- Over the following quarter, the result is a small negative point estimate that the data can't pin down.

### 6.4 PEG

| Signal (low PEG = cheap for its growth) | Report window | Next 60 sessions | Full quarter |
|---|---|---|---|
| Forward PEG (consensus growth of the pending quarter) | +0.022 (t 1.9) → Can't tell (1.2×) [late −0.003] | −0.034 → Can't tell [late +0.141] | −0.021 → Can't tell [late +0.121] |
| Trailing PEG (12-month earnings growth, filings) | −0.001 → Can't tell | −0.021 → **Doesn't work** | −0.028 (t −1.7) → **Doesn't work** [late +0.113] |

On the daily panel (2017–2024, profitable and growing companies, about 380 a day), a low trailing PEG gave:

| Horizon | Rank IC | Verdict |
|---|---|---|
| Next day | −0.004 | **Doesn't work** |
| Next week | −0.008 | **Doesn't work** |
| Next month | −0.016 | **Doesn't work** |
| Next quarter | −0.037 (t −2.4) | **Hint, reversed**: low-PEG stocks did *worse* |

Plain E/P on the same rows was no different. Forward PEG beat forward P/E around the report (+0.026, t 2.3, a
hint), but that edge did not repeat in 2025–26.

**PEG does not rescue P/E.**

### 6.5 Does the company hit its numbers, and is that priced accordingly?

**F4, track record.** 41% of releases came from companies that met or beat consensus in all four previous quarters.

| Group | Forward P/E rank IC around the report | Verdict |
|---|---|---|
| Met or beat all four | +0.016 (t 1.6) | **Doesn't work** |
| Missed at least once | +0.005 | Can't tell |
| Difference | +0.011 (t 0.7) | Can't tell |

Over the following quarter the difference is negative (−0.035, t −1.4). A reliable track record does not make
forward P/E work.

![Reaction to beats and misses by forward-P/E third](figures/fig4_priced_accordingly.png)

**F5, priced accordingly** (descriptive: it uses the result of the report). This covers 2017–2024; companies are
split into thirds by forward P/E within each week.

| Forward-P/E third | Beat (share) | Meet | Miss | Median growth: expected → realized |
|---|---|---|---|---|
| Cheap (low P/E) | **+1.2%** (72%) | −1.1% (5%) | **−3.4%** (23%) | +1% → +6% |
| Middle | +0.9% (75%) | −1.5% (6%) | −3.5% (20%) | +5% → +9% |
| Expensive (high P/E) | +1.0% (74%) | −0.9% (6%) | −2.4% (20%) | +9% → +16% |

- **The market prices the result, not the P/E.** A beat-versus-miss gap of 3.4–4.6 points shows up in every
  third (t 7.0 for the expensive third, 10.6 for the cheap third).
- **Meeting the consensus exactly is punished** (about −1%): investors expect a beat.
- **Expensive stocks were *not* punished more for misses.** The miss penalty was 0.8 points *smaller* than for
  cheap stocks (t 1.7). Skinner & Sloan's "torpedo" asymmetry does not appear here.
- **Expensive stocks do grow faster.** The consensus expects +9% year-on-year for the expensive third and they
  delivered +16%, against +1% → +6% for the cheap third. Everyone beats the consensus by a similar margin.
- **After the reaction**, the next 60 sessions were flat for most groups. The exception is expensive stocks that
  missed, which kept falling (−1.3%, t −2.3, a hint).

### 6.6 The ceiling: P/E on next year's *actual* earnings (look-ahead)

Suppose you knew, before the report, the street EPS of this quarter and the next three. This is impossible by
construction; it only measures the ceiling.

| Window | Perfect-foresight P/E (rank IC) | Consensus forward P/E, same releases |
|---|---|---|
| Full quarter | **+0.097 (t 3.7)** | −0.023 |
| Report window | **+0.075 (t 7.5)** | — |

- Consensus forward P/E is closer to the truth than trailing P/E: it correlates 0.83 with the perfect-foresight
  version, trailing 0.79. That extra accuracy is already in the price.
- What moves stocks is the part of future earnings that differs from the forecast, the surprise. You cannot know it
  in advance.

### 6.7 After the report

- **Surprise as a signal** (reported minus consensus, scaled by price, used as the 60-session signal): +0.021
  (t 1.7). Verdict **Doesn't work** by our rule.
  - This pre-registered *positive control* is weak, consistent with reports that post-earnings drift has died out
    for large stocks ([Martineau 2022](https://ideas.repec.org/a/now/jnlcfr/104.00000122.html)).
  - The event timing itself is verified by the strong beat/miss reactions in 6.5.
- **Updated P/E.** P/E updated with the new quarter predicts nothing over the next 60 sessions: −0.015, and
  −0.008 after removing the surprise and the reaction.

### 6.8 Timing: does P/E pay when earnings come out?

![Report days vs other days](figures/fig5_report_days.png)

On the daily panel (2017–2024), 1.66% of stock-days are report days: days whose next-day return contains an earnings
release. Cheapest fifth minus most expensive fifth, next day:

| | Report days | Other days |
|---|---|---|
| All stocks | **−0.53%** per day (t −1.6; detectable 0.92%) | −0.00% (detectable 0.05%) |
| Profitable only | −0.44% (t −1.2) | +0.00% |

**Size check.** The 1963–2006 big-company quintile premium was 6.1%/yr. If all of it arrived on four report days a
year, that would be about **1.5% per report day**. That is well above the 0.92% this test can detect, and we see
−0.5%.

**Verdict for the user's hypothesis: Doesn't work in 2017–2024.** Low P/E did not pay on report days, and there was
nothing on other days either. A smaller share of the old premium, such as the part La Porta et al. found at
announcements, would be below this test's resolution. Section 6.3 says the same with forward P/E: there is no edge
in the report window, where the test could have seen 0.03.

### 6.9 Year by year

Forward P/E rank IC over the full quarter, by year:

| Year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| IC | −0.06 | −0.11 | −0.04 | −0.08 | **+0.13** | **+0.08** | −0.06 | −0.00 | **+0.06** |

Trailing P/E follows the same pattern, as in part 1. Cheap stocks won the 2021–22 rotation and 2025–early 2026, and
lost everywhere else. A signal whose sign depends on the year is not a stock-picking tool. This is part 1's
year-by-year finding again.

## 7. Robustness

- **Survivorship in the consensus data.** Trailing P/E around the report gave:
  - all releases: −0.001;
  - releases with a consensus: +0.003;
  - releases without one: −0.075 (only 18 weeks have enough of them).

  Over the full quarter, the releases without a consensus show cheap stocks doing *much worse* (−0.135, t −3.2).
  These are mostly companies that later delisted. Survivor-shaped consensus data would therefore flatter a
  low-P/E rule, if anything, and the forward results are null anyway.
- **Price bounce.** Forward P/E net of the past month's return and 12-month momentum is no different: −0.005 around
  the report, −0.031 over the quarter.
- **Analyst basis vs filings.** The two trailing versions correlate only 0.74 within a week, because analyst EPS
  removes one-off items. Neither works.
- **Big vs small, long history.** The quintile spreads tell the same story as the deciles:
  - value-weighted: +6.1% (1963–2006) vs −1.6% (since 2007);
  - equal-weighted: +7.5% vs +1.1%.
- **Re-runs.** Both analysis scripts were run twice. The outputs are identical apart from one removed pandas
  warning line (diff checked), and the rebuilt event file is byte-identical.

## 8. Discussion

**What P/E is.** P/E is the market's forecast of growth turned into a price. Part 1 showed that it forecasts
earnings well: companies with P/E below 10 saw earnings fall the next year 80% of the time. Here, expensive
companies grew 16% and cheap ones 6%. A forecast that everyone can see and that is already priced can't separate
winners from losers. Analyst consensus improves the forecast slightly (0.83 vs 0.79 against the truth), and that
improvement is priced too. Returns come from the *surprise*, which is unknowable in advance and which the market
prices within a day.

**Did it use to work?** Yes for smaller stocks: an 8.9%/yr premium in 1963–2006 that has not appeared since 2007,
on a test that could have seen it. The drop itself is a hint (t −2.5), not proof. For big companies the record is
weaker than its reputation. A 6%/yr premium came with 15%/yr swings. It was a CAPM alpha, not a reliable raw
return, and it would take about half a century of data to confirm or rule out. The more honest statement is:
**"A low P/E has not helped pick large US stocks for almost two decades, and even before that its edge was too
noisy to rely on."** "P/E stopped working" overstates what the data can prove.

**Quarter to quarter?** No. P/E's information is not released at earnings any more than on other days. What earnings
days carry is the beat/miss, priced immediately whatever the P/E.

**Sentences a public post can support:**

- "Sorting large US stocks on P/E, trailing or one-quarter forward, did not predict their returns over the next day,
  week, month or quarter in 2017–2024, including around earnings reports."
- "Since 2007, the cheapest tenth of US stocks by P/E has not beaten the most expensive tenth (+1.5%/yr
  equal-weighted, −2.7%/yr among big companies)."
- "Low P/E did beat high P/E from 1963 to 2006, clearly among smaller stocks."
- "PEG and a record of meeting estimates did not help."

**Sentences it cannot support:**

- "P/E has never worked." It did, before 2007.
- "P/E is proven dead." For big companies that is unprovable, and cheap stocks won in 2021–22 and 2025–26.
- "Forward P/E fails." Only a one-quarter-ahead forward P/E was testable here; see the limitations.

## 9. Limitations

- **Forward P/E is one quarter forward.** The usual quote is price over next-12-months or next-fiscal-year
  consensus. That history is paid (I/B/E/S, FactSet). Our version swaps the year-ago quarter for the consensus on
  the quarter about to be reported. The perfect-foresight ceiling (6.6) bounds what any forward measure could do.
- **PEG growth is a one-quarter consensus or a trailing 12-month growth.** Lynch-style PEG uses 5-year expected
  growth, which is also paid data.
- **Yahoo's consensus and report times are an unofficial source.** Its consensus is the final pre-report value,
  not a time-stamped history, and it misses about 28% of releases by companies that later delisted. Same-day
  revisions before a report cannot be excluded.
- **A split after April 2026 is invisible to us.** It can mis-scale a company's analyst-basis P/E; the screen in
  Section 4 removes the cases we can detect. A few may remain (about 1% of companies by recent split rates).
- **Our own data cover 2017–April 2026** (prices start 2016). The long history comes from a different universe:
  all CRSP stocks, sorted once a year, with no costs.
- **Long-history breaks.** The 2007 break is the commonly cited start of value's slump, chosen from history, not
  discovered here.
- **The late window was partly seen** by part 1 for trailing P/E.
- **The filing-based data layer misses some large companies**, about 24% of rows: multi-class shares, 16-week
  quarters and re-registered holding companies (part 1, Section 4). The analyst-basis P/E covers many of them
  (GOOGL, COST, V).
- **Post-run edits** (none changed a number):
  - removed a dead line in 01;
  - fixed a pandas warning in 03;
  - corrected a log-only beat-rate line in 02;
  - narrowed the analyst-basis screen from "outside 0.5–2.0" to "below 0.6" *before* any test was run. The wider
    screen dropped 118 companies, mostly software firms whose non-GAAP EPS legitimately exceeds GAAP.

## 10. Conclusion

| Question | Verdict |
|---|---|
| Did low P/E beat high P/E in 1963–2006? | **Works** for all companies equally (+8.9%/yr, t 4.6); **Hint** for big companies (+6.0%/yr, t 2.2; CAPM alpha t 3.1) |
| Has it since 2007? | **Doesn't work** equal-weighted (+1.5%/yr, the test could see the old premium); **Can't tell** for big companies (−2.7%/yr; needs ~53 years of data) |
| Has the premium really fallen? | **Hint** equal-weighted (t −2.5); **Can't tell** for big companies |
| Forward P/E (consensus) around the report | **Doesn't work** (IC +0.004; detectable 0.028) |
| Forward P/E over the next quarter | **Can't tell yet** (−0.02; needs 2.3–2.6× the data) |
| Forward better than trailing? | **No**: paired difference +0.001 to +0.003, detectable 0.007–0.014 |
| PEG (forward / trailing) | Forward: **Can't tell**. Trailing: **Doesn't work**, if anything reversed over a quarter |
| Forward P/E for companies that hit their numbers | **Doesn't work** around the report; no better than for those that miss |
| Is the beat/miss priced? | **Yes, immediately**: +1% beat, −3.4% miss for cheap, −2.4% for expensive. Expensive stocks are not punished more |
| P/E pays on report days? (user's hypothesis) | **Doesn't work**: −0.5% per report day (t −1.6); the test could see the old premium arriving at reports |
| Perfect foresight of next year's earnings | **Works** (+0.10, t 3.7), but nobody has it |

## 11. Next testable variants

The hypothesis class "a published P/E-type ratio as a stock picker" is close to exhausted for liquid US stocks.
Trailing, peer-relative, own-history, one-quarter-forward and PEG versions were tested on two independent setups,
and the long history explains why. Remaining variants:

1. **Optional / Outside Roadmap: true 12-month forward P/E and consensus revisions.** This needs paid history
   (I/B/E/S via WRDS, or FactSet). The nightly Yahoo snapshot archive has been point-in-time since 2026-12-02.
   - In about two years it supports a forward test on genuine next-quarter and next-year consensus.
   - Pre-registered target: the forward-minus-trailing paired IC, same rules.
2. **Optional / Outside Roadmap: a forecastable surprise.** The edge is in the surprise. A model that predicts
   beat/miss from point-in-time data (revision drift in the snapshot archive, guidance, the previous quarter's
   reaction) is the only route this study leaves open. It is a different hypothesis from P/E.
3. **For the trading system:** no P/E, forward P/E or PEG feature or filter in retrains. This stands from part 1;
   quality measures carry what P/E knows.

## 12. Reproducibility

Run from the repository root with `.venv/bin/python` (Python 3.12.3, pandas 2.3.2, numpy 2.2.6, matplotlib 3.10.8,
pyarrow 23.0.0); git HEAD 49a4f67a plus this folder. Part 1's panel must exist first.

```bash
.venv/bin/python research/pe_study_2026-12-17/01_build_daily_panel.py   > research/pe_study_2026-12-17/01_build_log.txt   # part 1 panel (prerequisite)
.venv/bin/python research/pe_forward_history_2026-12-18/00_fetch_raw.py   > research/pe_forward_history_2026-12-18/00_fetch_log.txt
.venv/bin/python research/pe_forward_history_2026-12-18/01_long_history.py > research/pe_forward_history_2026-12-18/01_results.txt
.venv/bin/python research/pe_forward_history_2026-12-18/02_build_events.py > research/pe_forward_history_2026-12-18/02_build_log.txt
.venv/bin/python research/pe_forward_history_2026-12-18/03_forward_tests.py > research/pe_forward_history_2026-12-18/03_results.txt
.venv/bin/python research/pe_forward_history_2026-12-18/04_figures.py
.venv/bin/python research/pe_forward_history_2026-12-18/05_web_data.py
```

| File | Role |
|---|---|
| [00_fetch_raw.py](00_fetch_raw.py) | French library zips → `Data/raw/french_library/`; 868 older EDGAR submission pages → `Data/raw/sec_submissions_files/` (immutable; generic User-Agent) |
| [01_long_history.py](01_long_history.py) | Pre-registered long-history tests → [01_results.txt](01_results.txt), `outputs/long_history_*.csv` |
| [02_build_events.py](02_build_events.py) | Event table `Data/research/pe_study/events_v1.parquet` and daily growth `daily_growth_v1.parquet` → [02_build_log.txt](02_build_log.txt) |
| [03_forward_tests.py](03_forward_tests.py) | Pre-registered F1–F7, T1 → [03_results.txt](03_results.txt), `outputs/forward_tests.csv`, `outputs/priced_accordingly.csv` |
| [04_figures.py](04_figures.py) | `figures/fig1..fig5` |
| [05_web_data.py](05_web_data.py) | Monthly VW/EW decile spread returns (1951-07..2026-04) from `outputs/long_history_cumulative.csv` → `web/spreads.json` for the page's start-year chart |
| [web/index.html](web/index.html) | Public-facing interactive page: start-year chart (from 1963) on `spreads.json`, true/false quiz, beat/miss bars, claim boundaries, `figures/fig2,3,5`. Served with `spreads.json` and `figures/` beside it; kept as a private claude.ai page for the owner to share |
| `../pe_study_2026-12-17/pestats.py` | Shared statistics (rank IC, block bootstrap, seed 7) |

Input fingerprints (sha256, first 12 characters):

| Input | sha256 |
|---|---|
| Portfolios_Formed_on_E-P_CSV_20261218.zip | 415972278d47 |
| F-F_Research_Data_Factors_CSV_20261218.zip | f1a8f8fbe751 |
| daily_panel_v1.parquet | fd7ca93a841a |
| events_v1.parquet | 96c58bf16dfd |
| daily_growth_v1.parquet | 2b0b87fa5cd0 |
| px_adj.parquet | c1b7915e986a |
| px_raw.parquet | 5b02e106e476 |
| pit_security_cik_map.parquet | 4f2170d04f07 |
| yahoo_earnings_events.parquet, as of 2026-12-18 | 04a15cf56194 |

The Yahoo table gains rows nightly. Rows after 2026-04-30 are filtered, and its pre-2026-12 history comes from the
immutable 2026-12-02 backfill under `signals/news/data/raw/yahoo_earnings/`.

## Sources

Bibliographic details were checked by web search on 2026-12-18; full texts were not re-read. Secondary summaries
are marked.

- S. Basu, "Investment Performance of Common Stocks in Relation to Their Price-Earnings Ratios," *Journal of Finance*
  32(3), 1977, [EconBiz](https://econbiz.de/Record/investment-performance-of-common-stocks-in-relation-to-their-price-earning-ratios-a-test-of-the-efficient-market-hypothesis-basu/10001881485).
- E. F. Fama & K. R. French, "The Cross-Section of Expected Stock Returns," *Journal of Finance* 47(2), 1992,
  [IDEAS/RePEc](https://ideas.repec.org/a/bla/jfinan/v47y1992i2p427-65.html).
- J. Lakonishok, A. Shleifer & R. W. Vishny, "Contrarian Investment, Extrapolation, and Risk," *Journal of Finance*
  49(5), 1994, [IDEAS/RePEc](https://ideas.repec.org/a/bla/jfinan/v49y1994i5p1541-78.html).
- R. La Porta, J. Lakonishok, A. Shleifer & R. Vishny, "Good News for Value Stocks: Further Evidence on Market
  Efficiency," *Journal of Finance* 52(2), June 1997, pp. 859–874, DOI 10.1111/j.1540-6261.1997.tb04825.x,
  [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:52:y:1997:i:2:p:859-74).
- D. J. Skinner & R. G. Sloan, "Earnings Surprises, Growth Expectations, and Stock Returns or Don't Let an Earnings
  Torpedo Sink Your Portfolio," *Review of Accounting Studies* 7(2–3), 2002, pp. 289–312,
  [IDEAS/RePEc](https://ideas.repec.org/a/spr/reaccs/v7y2002i2d10.1023_a1020294523516.html).
- R. D. McLean & J. Pontiff, "Does Academic Research Destroy Stock Return Predictability?" *Journal of Finance*
  71(1), 2016, pp. 5–32, [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32).
- E. F. Fama & K. R. French, "The Value Premium," *Review of Asset Pricing Studies* 11(1), 2021. Figures quoted from
  the secondary summary in *Chicago Booth Review*, ["The Value-Stock Premium Is Shrinking"](https://www.chicagobooth.edu/review/value-stock-premium-shrinking)
  (premium figures not checked against the paper).
- R. Israel, K. Laursen & S. Richardson, "Is (Systematic) Value Investing Dead?" *Journal of Portfolio Management*
  47(2), 2021 (issue dated 2020 in some records), pp. 38–62, [LBS research record](https://lbsresearch.london.edu/id/eprint/1791).
- R. Arnott, C. R. Harvey, V. Kalesnik & J. Linnainmaa, "Reports of Value's Death May Be Greatly Exaggerated,"
  *Financial Analysts Journal* 77(1), 2021, [author PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P149_Reports_of_values.pdf).
- S. P. Kothari, J. Shanken & R. G. Sloan, "Another Look at the Cross-Section of Expected Stock Returns," *Journal of
  Finance* 50(1), 1995, pp. 185–224, [IDEAS/RePEc](https://ideas.repec.org/a/bla/jfinan/v50y1995i1p185-224.html).
- V. L. Bernard & J. K. Thomas, "Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?" *Journal
  of Accounting Research* 27 (Supplement), 1989, [EconPapers](https://econpapers.repec.org/RePEc:bla:joares:v:27:y:1989:i::p:1-36).
- C. Martineau, "Rest in Peace Post-Earnings Announcement Drift," *Critical Finance Review* 11(3–4), 2022,
  pp. 613–646, DOI 10.1561/104.00000122, [IDEAS/RePEc](https://ideas.repec.org/a/now/jnlcfr/104.00000122.html).
  Later papers dispute it (secondary: [UCLA Anderson Review](https://anderson-review.ucla.edu/is-post-earnings-announcement-drift-a-thing-again)).
- J. Y. Campbell & R. J. Shiller, "Valuation Ratios and the Long-Run Stock Market Outlook," *Journal of Portfolio
  Management* 24(2), 1998; update NBER WP 8221, 2001, [NBER](https://www.nber.org/papers/w8221).
- PEG ratio origin (M. Farina, *A Beginner's Guide to Successful Investing in the Stock Market*, 1969; P. Lynch,
  *One Up on Wall Street*, 1989): secondary source only, [Wikipedia, "PEG ratio"](https://www.wikipedia.org/wiki/PEG_ratio).
  The original texts were not checked.
- **Data**:
  - Kenneth R. French Data Library (Tuck School of Business, Dartmouth), ["Portfolios Formed on Earnings/Price" and
    "Fama/French 3 Factors"](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), file built
    from the 202610 CRSP database, downloaded 2026-12-18.
  - U.S. SEC, [EDGAR submissions API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
    (8-K item 2.02 filings and acceptance times; older pages downloaded 2026-12-18) and XBRL company facts (local
    cache).
  - Yahoo Finance earnings calendar via `signals/events/yahoo_earnings.py`: an unofficial, undocumented endpoint
    with no official documentation; backfill 2026-12-02.
  - Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars) (daily SIP closes, local
    cache), undated documentation.
