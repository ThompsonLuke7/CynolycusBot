# Runner study: biggest gainers, OTM strikes, story and context (2026-12-30)

**Bottom line.** Buying slightly out-of-the-money calls (0.35 delta, 1-2 months) on liquid stocks that just beat estimates
with sales up 20%+ beat similar stocks in 2024-26 and again in 2017-23, years the study had not touched. Narrowing to hot
leaders looked best in 2024-26 and failed in 2017-23.

| 0.35-delta calls, average per trade | 2024-26 (rule found here; estimated costs) | 2017-23 (one read; real bid/ask) |
|---|---|---|
| Story, held to expiry | +30% (n 5,246) | **+28% [+10, +49]** (n 11,975) |
| Story minus similar stocks, held | +26 pts [+10, +44] | **+22 pts [+9, +35]** |
| Story minus similar stocks, trend exit | +23 pts [+10, +37] | **+14 pts [+5, +23]** |
| Hot leaders with a story, trend exit | +33% | **-8% [-20, +5]**, -4 pts vs similar stocks |

- **Verdicts.** Primary pre-registered rule (hot leader + story): **Doesn't work**. Story alone was a pre-registered secondary
  comparison: **Works** on average, but it lost in 2018 (-5%) and 2022 (-36%) and once for 8 months running.
- **Win rate** 30% held. Without the best 1% of trades the average falls from +28% to +14%. It is a wide-basket edge
  (about 35-80 names a week), not a three-pick edge.
- **Exits (2024-26, story, 0.35 delta).** hold +30%, trend exit +15%, half off at 2x then trail +1%, rolling the same number
  of contracts -2%, sell all at 2x -17%.
- **Strikes.** With a story: 0.50 delta +19%, 0.35 +30%, 0.20 +45% held (2024-26). 0.10 delta is erratic.
- **Biggest gainers.** 1,064 stock-expiry pairs had a call reach 10x+. They are spread evenly from the weakest to the hottest
  stocks; 20% had a story versus 16% of all pairs. Story calls hit 10x 4.1% of the time, others 2.3%.
- **Model** trained on the biggest gain: rank correlation about 0; adding context did not help. Can't tell yet, not used.
- **SPY same-day options** (820 sessions, real quotes, 09:45-14:30): on 25% of days one of the options checked reached 10x.
  A given $0.10-0.20 option does so 1-5% of the time. No fixed time or price bought blind made money, nor (exploratory)
  did following the day's direction. SPX itself was not run.

## Data
Alpaca option trades (free, from 2024-02); Databento OPRA one-minute consolidated bid/ask (real quotes, from 2013; about $0.23
estimated spend); Yahoo earnings; SEC quarterly sales by filing date; SEC press releases; Alpaca SIP stock bars.

## Limits
- 2024-26 had been read before and many variants were tried there. The guidance feature was prompted by SNDK.
- Earnings and sales tables mostly hold surviving companies. Missing names are ~8% of high-growth months and had similar
  one-month stock returns (+0.03% vs +0.29% against the average), so the effect on the comparison should be small.
- Overlapping weekly trades: 11,975 trades are 5,490 distinct stock-expiry bets. Intervals resample whole months.
- Fills assume one small order at the noon quote. 2017-23 has no volume filter, only a spread limit.
- 2017-23 is now used up for this rule. The after-read splits (14) are exploratory.
- News headlines were not tested: our library has almost none for these names before spring 2026, and Alpaca returned none.

## Files
PLAN.md, PREREG_2017_2023.md (rules before results); 01-04 fetch, context, paths, exits; 05-06 SPY; 07, 09 robustness;
08 model; 10-11 real quotes; 12-13 the 2017-23 read; 14 after-read checks. Live log: `strategies/big_win_shadow/runner.py`.

## Sources
- [Alpaca historical option bars](https://docs.alpaca.markets/reference/optionbars), Alpaca.
- [Databento OPRA.PILLAR](https://databento.com/datasets/OPRA.PILLAR), Databento.
- [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), U.S. SEC.
- Yahoo Finance earnings calendar (unofficial endpoint; collected by `signals/events/yahoo_earnings.py`).
No papers or news articles were used.
