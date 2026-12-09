# Options flow and order flow: what the literature says, and what it means for our tracker

Date: 2026-12-05. Scope: published evidence on using option trading activity ("flow") and order-book imbalance to forecast stock and index prices, read against the live flow tracker built 2026-12-04/05 (Schwab LEVELONE_OPTIONS through `scripts/stream_recorder/schwab_book_recorder.py`, shown in Amethyst by `UI/amethyst_live_flow.py`; the 15-minute-delayed Alpaca tape in `UI/amethyst_flow.py`).

This is a literature review, not an experiment. No model or backtest was run. Findings below come from paper abstracts, publisher and repository records, and secondary summaries found by web search; where a number comes from a secondary source it says so. Full texts were not read.

## Short answer

1. **Option flow does carry information, but the strongest evidence uses data we don't have:** who traded (customer vs market maker), whether the buyer or seller started the trade, and whether it **opened** a new position. Built from those, a put-call ratio predicted single-stock returns of more than 40 bp the next day and more than 1% the next week, and the authors attribute it to non-public information ([Pan & Poteshman 2006](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908)). Opening call purchases are the strongest component ([Ge, Lin & Pearson 2016](https://econpapers.repec.org/RePEc:eee:jfinec:v:120:y:2016:i:3:p:601-622)).
2. **The documented horizon is days to weeks, in single stocks**, not minutes in index ETFs. Option quotes add no economically significant information about future stock prices beyond current stock prices ([Muravyev, Pearson & Broussard 2013](https://econpapers.repec.org/RePEc:eee:jfinec:v:107:y:2013:i:2:p:259-283)); the option market's share of price discovery is non-trivial but minor (about 18% per a secondary citation of [Chakravarty, Gulen & Mayhew 2004](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsjsr,edsjsr.3694735)).
3. **Informed option trading concentrates before corporate events** such as earnings and M&A ([Augustin & Subrahmanyam 2020](https://annualreviews.org/doi/full/10.1146/annurev-financial-012820-033052)).
4. **Most option volume is retail, and retail loses on average.** Retail is over 60% of option volume and favors cheap weeklies with wide spreads ([Bryzgalova, Pavlova & Sikorskaya 2023](https://lbsresearch.london.edu/id/eprint/2827)); retail buys ahead of high-expected-volatility earnings and loses 5-9% on average, 10-14% for the highest-volatility announcements ([de Silva, Smith & So 2025](https://www.gsb.stanford.edu/faculty-research/publications/losing-optional-retail-option-trading-expected-announcement)). A large print is not, by itself, "smart money".
5. **Order-book imbalance explains price changes over the same short interval** (a linear relation scaled by depth), which is not the same as forecasting the next interval ([Cont, Kukanov & Stoikov 2014](https://arxiv.org/abs/1011.6402)). Our own SPY result matches: 1-minute imbalance vs the same minute's return ρ 0.68, 10 minutes ahead +0.05, below the detectable level.

So the tracker is a sound place to look, but the literature points our tests toward **single stocks, multi-day horizons, opening trades and pre-event windows**. It points away from treating any big intraday print in SPY or QQQ as a signal on its own.

## Evidence by question

### Does option volume predict stock returns?

| Study | Data | Finding |
|---|---|---|
| [Easley, O'Hara & Srinivas 1998](https://rpc.cfainstitute.org/research/cfa-digest/1998/11/option-volume-and-stock-prices-evidence-on-where-informed-traders-trade-digest-summary), *J. Finance* 53(2) | 50 firms, 44 days | Signed option volume (positive vs negative news) is informative; raw volume is not. Later work notes the effect is mostly contemporaneous and the sample small ([Pan & Poteshman, NBER w10925](https://www.nber.org/papers/w10925)). |
| [Pan & Poteshman 2006](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908), *RFS* 19(3) | CBOE open-buy volume (proprietary) | Low open-buy put-call ratio stocks beat high ones by >40 bp next day and >1% next week, fading over weeks. The predictability comes from non-public information; the publicly observable part is weaker. |
| [Johnson & So 2012](https://ideas.repec.org/a/eee/jfinec/v106y2012i2p262-286.html), *JFE* 106(2) | Option/stock volume ratio | Lowest O/S decile beats highest by 0.34% per week (per the search summary). |
| [Hu 2014](https://ideas.repec.org/a/eee/jfinec/v111y2014i3p625-645.html), *JFE* 111(3) | Option order imbalance | Market makers hedge option imbalance in the stock; the option-induced stock imbalance predicts future returns cross-sectionally, while other stock imbalance is transitory. |
| [Ge, Lin & Pearson 2016](https://econpapers.repec.org/RePEc:eee:jfinec:v:120:y:2016:i:3:p:601-622), *JFE* 120(3) | Signed volume by component | Opening call purchases are the strongest predictor; leverage is the main channel. |

### Do options lead prices intraday?

- [Muravyev, Pearson & Broussard 2013](https://econpapers.repec.org/RePEc:eee:jfinec:v:107:y:2013:i:2:p:259-283), *JFE* 107(2): no economically significant price discovery in option quotes.
- [Chakravarty, Gulen & Mayhew 2004](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsjsr,edsjsr.3694735), *J. Finance* 59(3): about 18% of price discovery in options, varying with moneyness (figure from a secondary citation, [Hwang & Susmel](https://www.bauer.uh.edu/rsusmel/Academic/SSRN-id1404988.pdf); not checked against the paper).

### Where is informed option trading concentrated?

- Before earnings, M&A and other corporate events, including illegal insider trading ([Augustin & Subrahmanyam 2020](https://annualreviews.org/doi/full/10.1146/annurev-financial-012820-033052), *Annual Review of Financial Economics* 12). A related draft reports abnormal target-option volume before about 25% of takeovers ([Augustin, Brenner & Subrahmanyam draft](https://weinberg.udel.edu/files/2022/08/Informed-Options-Trading_June-12-20141.pdf); figure from the search summary).

### Who is behind the volume?

- Retail: over 60% of option volume, routed through three wholesalers taking nearly 90% of payment for order flow; prefer cheap weeklies (average spread 12.6% in the published version, 12.3% in an earlier draft) and lose money ([Bryzgalova, Pavlova & Sikorskaya 2023](https://lbsresearch.london.edu/id/eprint/2827), *J. Finance* 78(6)).
- Retail buying before earnings: concentrated before high expected volatility announcements, losses of 5-9% (10-14% at the highest), market makers absorb the demand ([de Silva, Smith & So 2025](https://www.gsb.stanford.edu/faculty-research/publications/losing-optional-retail-option-trading-expected-announcement), *Review of Finance*).

### Index option flow

- Weekly put order flow on ISE tracks subsequent weekly S&P 500 returns; the best explanation is retail downside protection ([Chordia, Kurov, Muravyev & Subrahmanyam 2021](https://econpapers.repec.org/RePEc:inm:ormnsc:v:67:y:2021:i:3:p:1758-1778), *Management Science* 67(3)). Weekly horizon.

### Dealer hedging (our levels)

- Hedge rebalancing by option market makers affects stock volatility and the probability of large moves ([Ni, Pearson, Poteshman & White 2021](https://ideas.repec.org/a/oup/rfinst/v34y2021i4p1952-1986..html), *RFS* 34(4)).
- Negative dealer gamma goes with intraday momentum: the rest of the day's return predicts the last 30 minutes, more strongly when gamma is more negative, and it reverses over following days ([Baltussen, Da, Lammers & Martens 2021](https://www3.nd.edu/~zda/intramom.pdf), *JFE* 142(1); 60+ futures, 1974-2020).
- 0DTE: high open-interest gamma in 0DTEs does not propagate volatility, per secondary summaries of Dim, Eraker & Vilkov (SSRN 4692190; [Cboe summary](https://www.cboe.com/insights/posts/volatility-insights-evaluating-the-market-impact-of-spx-0-dte-options/), [Quantpedia summary](https://quantpedia.com/do-sp500-0dtes-options-increase-market-volatility/?a=6080)). Not read in the original.

### Can we tell buys from sells?

- Classifying option trades is harder than stocks; with some trades excluded the quote rule reaches about 87% ([Savickas & Wilson 2003](https://ideas.repec.org/a/cup/jfinqa/v38y2003i04p881-902_00.html), *JFQA* 38(4); figure from the search snippet, attribution not confirmed). Newer rules improve accuracy by 9-47%, using a trade-size rule with quote rules applied first to the NBBO and then to the trading venue's quotes ([Grauer, Schuster & Uhrig-Homburg](https://karelze.github.io/tclf/option_trade_classification), SSRN 10.2139/ssrn.4098475).
- Our live side uses the quote just before a conflated Schwab update, so it is weaker than these rules, and the Alpaca tape has no quotes at all.

### Order book

- Order-flow imbalance at the best bid and ask is linearly related to the same interval's price change, with slope inversely proportional to depth, robust across stocks and time scales ([Cont, Kukanov & Stoikov 2014](https://arxiv.org/abs/1011.6402), *J. Financial Econometrics* 12(1)).
- Vendor material defines sweeps and "large" prints (for example over $100,000) but offers no evidence of predictive power ([Intrinio](https://intrinio.com/blog/how-to-find-use-maximize-unusual-stock-options-activity), [SoFi](https://sofi.com/learn/content/options-sweeps)).

## What this means for the tracker

1. **Test single stocks over days, not only index ETFs over minutes.** The tracker now streams the 16 core names plus the 65 most active others, which covers this. The flow test belongs next to the momentum and HTF swing horizons, as well as intraday.
2. **Opening vs closing is the missing variable, and we can recover it for free the next morning.** Open interest updates overnight, so the change in each contract's open interest against yesterday's flow says how much of it opened positions. This needs a nightly per-contract open-interest archive. The dealer snapshots store open interest per strike summed across expirations, which is not enough.
3. **Rank by delta-adjusted size as well as premium.** Premium ranking favors deep in-the-money contracts. Hu's measure weights flow by the stock exposure it creates (contracts × delta × 100). The recorder refreshes chains every 15 minutes, which could supply deltas.
4. **Treat cheap, short-dated out-of-the-money buying as likely retail** unless other evidence says otherwise; the retail papers show it loses on average.
5. **Tag flow by days to the next earnings date.** The event literature is the strongest; we already have the Yahoo bulk earnings calendar (`signals/events/yahoo_earnings.py`).
6. **Dealer levels: test the Baltussen momentum effect** (late-day continuation when net GEX is negative) instead of pinning. Our seven pinning forms were null on 2026-12-04 (`research/dealer_pin_2026-12-04/`).

## Next testable variants (to pre-register before running)

- **V1, single-stock opening flow, 1-5 days:** after the overnight open-interest change confirms it as opening, does ask-side call (put) premium in a name predict its 1- and 5-day return against matched names without it? Needs about 2-3 months of recording first; report the minimum detectable effect.
- **V2, big print at a level, intraday:** among touches of a magnet or high-volume strike, do touches with a top-1% ask-side print in the prior 5 minutes move differently over the next 15-30 minutes than touches without one? Use matched controls, following the 2026-12-04 pin-test lesson.
- **V3, negative-gamma late-day momentum:** in SPY, QQQ and IWM, does the 09:30-15:30 return predict 15:30-16:00 more strongly when our net GEX is negative?

## Data sources

| Source | What it gives | Limits | Status |
|---|---|---|---|
| Schwab streamer, LEVELONE_OPTIONS | Real-time conflated last trade, cumulative volume, bid/ask | 3,000 contracts per stream (code 19, observed 2026-12-05); one stream per account; no time-and-sales | In use |
| Alpaca `/v1beta1/options/trades` | Every print from all US option exchanges | 15 minutes late; no quotes, so no side | In use; 94-100% of Schwab day volume (2026-12-04 check) |
| [Cboe Open-Close](https://datashop.cboe.com/volume-summary-data) | Volume by origin (customer, professional, broker-dealer, market maker), buy/sell and open/close, 10-minute or end-of-day | Cboe exchanges only; historical, paid; a 1-minute version proposed in 2026 ([SEC filing](https://www.sec.gov/files/rules/sro/cboe/2026/34-104796.pdf)) | **Optional / Outside Roadmap**: same data class as Pan & Poteshman |
| [Cboe trade-by-trade execution detail](https://datashop.cboe.com/enhanced-us-options-trade-by-trade-execution-detail) | Transaction-level data behind Open-Close | Paid | Optional / Outside Roadmap |
| [Databento OPRA](https://databento.com/options) | Real-time and historical trades; NBBO at each trade (TCBBO) | History from 2023-03-28; a $199/month Standard plan was announced for June 2025 ([blog](https://databento.com/blog/opra-data)), price unverified | Optional / Outside Roadmap: would allow proper trade signing |
| [NYSE Open-Close volume summary](https://nyse.com/market-data/historical/open-close-volume-summary) | Open/close volume for NYSE option venues | Paid, historical | Optional / Outside Roadmap |

The optionable universe: an SEC options market structure roundtable counted 8,439 unique underlyings with at least one option trade in 2025, up from 3,452 in 2012 ([SEC roundtable](https://www.sec.gov/files/roundtable-options-market-structure.pdf)). Activity is concentrated: in our nightly dealer capture (about 1,460 names, 2026-11-30 to 12-04), the top 16 names held 72% of near-week option volume and the top 100 held 91%.

## Sources

- Augustin, P., & Subrahmanyam, M. G. (2020). Informed Options Trading Before Corporate Events. *Annual Review of Financial Economics* 12, 327-355. https://annualreviews.org/doi/full/10.1146/annurev-financial-012820-033052
- Augustin, P., Brenner, M., & Subrahmanyam, M. G. Informed Options Trading prior to M&A Announcements (draft, 2014). https://weinberg.udel.edu/files/2022/08/Informed-Options-Trading_June-12-20141.pdf
- Baltussen, G., Da, Z., Lammers, S., & Martens, M. (2021). Hedging Demand and Market Intraday Momentum. *Journal of Financial Economics* 142(1), 377-403. https://www3.nd.edu/~zda/intramom.pdf
- Bryzgalova, S., Pavlova, A., & Sikorskaya, T. (2023). Retail Trading in Options and the Rise of the Big Three Wholesalers. *Journal of Finance* 78(6), 3465-3514. https://lbsresearch.london.edu/id/eprint/2827
- Chakravarty, S., Gulen, H., & Mayhew, S. (2004). Informed Trading in Stock and Option Markets. *Journal of Finance* 59(3), 1235-1257. https://katalog.lib.cas.cz/KNAV/EdsRecord/edsjsr,edsjsr.3694735 (18% figure via Hwang & Susmel, https://www.bauer.uh.edu/rsusmel/Academic/SSRN-id1404988.pdf)
- Chordia, T., Kurov, A., Muravyev, D., & Subrahmanyam, A. (2021). Index Option Trading Activity and Market Returns. *Management Science* 67(3), 1758-1778. https://econpapers.repec.org/RePEc:inm:ormnsc:v:67:y:2021:i:3:p:1758-1778
- Cont, R., Kukanov, A., & Stoikov, S. (2014). The Price Impact of Order Book Events. *Journal of Financial Econometrics* 12(1), 47-88. https://arxiv.org/abs/1011.6402
- de Silva, T., Smith, K., & So, E. C. (2025). Losing is Optional: Retail Option Trading and Expected Announcement Volatility. *Review of Finance*. https://www.gsb.stanford.edu/faculty-research/publications/losing-optional-retail-option-trading-expected-announcement
- Dim, C., Eraker, B., & Vilkov, G. 0DTEs: Trading, Gamma Risk and Volatility Propagation (working paper, SSRN 4692190). Not read; summaries: https://www.cboe.com/insights/posts/volatility-insights-evaluating-the-market-impact-of-spx-0-dte-options/ and https://quantpedia.com/do-sp500-0dtes-options-increase-market-volatility/?a=6080
- Easley, D., O'Hara, M., & Srinivas, P. S. (1998). Option Volume and Stock Prices: Evidence on Where Informed Traders Trade. *Journal of Finance* 53(2), 431-465. https://rpc.cfainstitute.org/research/cfa-digest/1998/11/option-volume-and-stock-prices-evidence-on-where-informed-traders-trade-digest-summary
- Ge, L., Lin, T.-C., & Pearson, N. D. (2016). Why Does the Option to Stock Volume Ratio Predict Stock Returns? *Journal of Financial Economics* 120(3), 601-622. https://econpapers.repec.org/RePEc:eee:jfinec:v:120:y:2016:i:3:p:601-622
- Grauer, C., Schuster, P., & Uhrig-Homburg, M. Option Trade Classification (working paper, SSRN 10.2139/ssrn.4098475). Tutorial: https://karelze.github.io/tclf/option_trade_classification
- Hu, J. (2014). Does Option Trading Convey Stock Price Information? *Journal of Financial Economics* 111(3), 625-645. https://ideas.repec.org/a/eee/jfinec/v111y2014i3p625-645.html
- Johnson, T. L., & So, E. C. (2012). The Option to Stock Volume Ratio and Future Returns. *Journal of Financial Economics* 106(2), 262-286. https://ideas.repec.org/a/eee/jfinec/v106y2012i2p262-286.html
- Muravyev, D., Pearson, N. D., & Broussard, J. P. (2013). Is There Price Discovery in Equity Options? *Journal of Financial Economics* 107(2), 259-283. https://econpapers.repec.org/RePEc:eee:jfinec:v:107:y:2013:i:2:p:259-283
- Ni, S. X., Pearson, N. D., Poteshman, A. M., & White, J. (2021). Does Option Trading Have a Pervasive Impact on Underlying Stock Prices? *Review of Financial Studies* 34(4), 1952-1986. https://ideas.repec.org/a/oup/rfinst/v34y2021i4p1952-1986..html
- Pan, J., & Poteshman, A. M. (2006). The Information in Option Volume for Future Stock Prices. *Review of Financial Studies* 19(3), 871-908. https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908 (working paper: https://www.nber.org/papers/w10925)
- Savickas, R., & Wilson, A. J. (2003). On Inferring the Direction of Option Trades. *Journal of Financial and Quantitative Analysis* 38(4), 881-902. https://ideas.repec.org/a/cup/jfinqa/v38y2003i04p881-902_00.html
- U.S. Securities and Exchange Commission. Options market structure roundtable materials (2025 underlying counts). https://www.sec.gov/files/roundtable-options-market-structure.pdf
- Cboe DataShop. Open-Close volume summary data. https://datashop.cboe.com/volume-summary-data ; trade-by-trade execution detail: https://datashop.cboe.com/enhanced-us-options-trade-by-trade-execution-detail ; SEC filing on a one-minute version (2026): https://www.sec.gov/files/rules/sro/cboe/2026/34-104796.pdf
- Databento. Options data and OPRA announcement. https://databento.com/options ; https://databento.com/blog/opra-data
- NYSE. Open-Close volume summary. https://nyse.com/market-data/historical/open-close-volume-summary
- Vendor definitions (no predictive evidence): Intrinio, https://intrinio.com/blog/how-to-find-use-maximize-unusual-stock-options-activity ; SoFi, https://sofi.com/learn/content/options-sweeps
- Data used in the tables: Alpaca Market Data API `/v1beta1/options/trades` (2026-12-04 comparison) and the Schwab Trader API streamer and option chains (2026-12-04/05); nightly dealer snapshots in `Data/dealer_positioning/historical_snapshots/` (2026-11-30 to 12-04).

## Addendum (same day): retail flow, what we already collect, and a swing design

### How the retail share is known, and can we separate retail from informed flow?

- Bryzgalova, Pavlova & Sikorskaya identify retail option trades with an OPRA trade flag added in November 2019: single-leg price-improvement auctions ("SLAN"), where wholesalers execute paid-for retail orders. Their measure correlates with the usual small-trade (10 contracts or fewer) proxy, falls when a ticker stops being popular, and drops during broker outages ([CCAF conference version](https://www.jbs.cam.ac.uk/wp-content/uploads/2022/06/2022-ccaf-conference-version-paper-bryzgalova-pavlova-sikorskaya-final.pdf); method details from the search summary). The "over 60% of volume" figure is from the paper's summary; I did not confirm how it was computed.
- **Alpaca's tape carries that flag as condition `a`**, so we can apply the same tag. Friday 2026-12-04, near-the-money strikes of the Friday expiry:

| Name | Prints | SLAN share of contracts | SLAN share of top-1% prints | Prints of 10 lots or fewer | ISO sweeps (contracts) | Multi-leg (contracts) |
|---|---|---|---|---|---|---|
| QQQ | 1,169,607 | 24% | 30% | 91% of prints, 42% of contracts | 8% | 7% |
| NVDA | 359,040 | 28% | 25% | 90% of prints, 32% of contracts | 2% | 14% |
| MU | 263,028 | 33% | 26% | 96% of prints, 63% of contracts | 1% | 7% |

  SLAN is a lower bound on retail (not every retail order goes through an auction), and a quarter or more of the largest prints carry it, so "big print" does not mean "not retail".
- Size alone is a weak separator: informed traders split orders into small or medium trades depending on contract volume ([Anand & Chakravarty 2007](https://ideas.repec.org/a/cup/jfinqa/v42y2007i01p167-187_00.html), *JFQA* 42(1)).
- Evidence on retail flow as a signal leans contrarian. Equity retail order imbalance has predicted weekly returns in some samples, with results sensitive to period and identification method ([replication](https://arxiv.org/html/2403.17095v1)); an options sentiment index that forecasts lower market returns is reportedly strongest in retail-driven options (secondary summary, [WealthManagement](https://www.wealthmanagement.com/alternative-investments/the-contrarian-predictive-power-of-retail-option-trading)).
- Price-improvement auctions fill **between** the bid and ask, so the quote rule leaves much retail flow unsigned ("mid"). That is one reason signing needs care.

### What we already collect (checked 2026-12-05)

| Data | Since | Covers | Feeds |
|---|---|---|---|
| `Data/dealer_positioning/iv_surface/*/iv_contracts.parquet`: per-contract OI, day volume, delta, IV, bid/ask, nightly | 2026-09-11 (47 nights) | ~1,460 stocks, expirations within 120 days; **the streamed ETFs added from 2026-12-07** | `signals/options_flow/daily_flow.py` (built 2026-12-05) → Amethyst's swing view |
| Dealer snapshots: per-strike OI x gamma per scope, nightly | earlier | same stock universe, no ETFs | Dealer Ranker (rule-based), nervous system context |
| `build_level_dynamics.py`: `oi_change_by_dte` (per scope), `call_oi_change` / `put_oi_change` per strike | from snapshots | same | Dealer Ranker, nervous system adapter |

No trained model uses option features today: the SPY retrain drops them (84 sessions of our own chains), and Meta's `options_score` was removed as all-NaN.

**OI timing, verified:** the open interest in snapshot *t* is the overnight figure as of the start of day *t*. The change from snapshot *t* to *t+1* is bounded by day *t*'s volume in 92-98% of contracts, against 65-74% for day *t+1*'s volume; the 75% exception is the Thanksgiving gap. So positions opened on day *t* are known on the morning of *t+1*. With our evening capture, a feature built from them is available at the *t+1* capture time unless a premarket open-interest capture is added.

**Alpaca history, verified:** prints are served for past dates on contracts that had not yet expired (an NVDA 2026-12-18 call on 2026-11-20 returned 907 prints with condition codes). There are no historical option quotes on our plan, so a backfill can be signed only by the tick rule, which the classification literature rates below the quote rule.

### Swing design (draft, to pre-register before any test)

Daily per name, built after the close and stamped with its availability time:

- **Signed prints:** the Alpaca tape signed by the Schwab quote recorded just before each print (quote rule; trades between the quotes stay unsigned). Streamed names only, from 2026-12-07.
- **Opening confirmation:** a contract's next-morning open-interest change (above).
- **Features:** open-buy put/call ratio (Pan & Poteshman proxy: buyer-initiated volume on contracts whose open interest rose); opening call-buy share (Ge, Lin & Pearson); delta-weighted signed imbalance scaled by stock dollar volume (Hu); option/stock volume ratio (Johnson & So); SLAN share; dealer net GEX sign and distance to the flip.
- **Test:** do names with low open-buy put/call ratios beat matched names over 1 and 5 days, overall and split by SLAN vs non-SLAN flow and by net GEX sign? Report the minimum detectable effect; expect months of forward data before it can be measured.
- **Earlier variant on history:** tick-signed Alpaca prints plus open-interest changes for 2026-09-11 onward (stocks), with the same rules. It is weaker but can run sooner.

The SPY day trader needs 0DTE and 1DTE: the stream's two nearest expirations for SPY, QQQ and IWM are exactly those (Monday 12-07 and Tuesday 12-08 on the first session).

### Addendum sources

- Bryzgalova, Pavlova & Sikorskaya, CCAF conference version (2022), https://www.jbs.cam.ac.uk/wp-content/uploads/2022/06/2022-ccaf-conference-version-paper-bryzgalova-pavlova-sikorskaya-final.pdf (identification method, via search summary)
- Anand, A., & Chakravarty, S. (2007). Stealth Trading in Options Markets. *JFQA* 42(1), 167-187. https://ideas.repec.org/a/cup/jfinqa/v42y2007i01p167-187_00.html
- Revisiting Boehmer et al. (2021): replication of retail order-imbalance predictability (2024). https://arxiv.org/html/2403.17095v1 (authors not recorded; flagged incomplete)
- WealthManagement, The Contrarian Predictive Power of Retail Option Trading (secondary summary). https://www.wealthmanagement.com/alternative-investments/the-contrarian-predictive-power-of-retail-option-trading
- Data: Alpaca `/v1beta1/options/trades` for 2026-12-04 (QQQ, NVDA, MU) and past-date probes; nightly `iv_contracts` archive 2026-11-23 to 12-04.

### Built 2026-12-05: daily OI-confirmed flow (swing view)

`signals/options_flow/daily_flow.py` turns the nightly archive into `Data/options_flow/daily/options_flow_daily_v1.parquet` (one row per name per night: call/put volume, opened positions per side from the next night's open interest, P/C of each, opening share, volume z against the name's own previous 20 nights, a cheap short-dated share as a retail proxy) and an unusual-contracts table. Amethyst shows it under Flow → "Daily · OI-confirmed (swing)", with an all-names scanner and markers on the daily chart.

Data rules found while building it, all documented in the module: older nights store missing open interest as 0, so a rise larger than the day's volume is excluded; catch-up captures after midnight are dropped; nights with an abnormal zero-volume share are rejected. After these, 25 of the 43 nights have usable opening data (9 outside the sealed Oct-Nov window). It is unsigned and untested: a display for manual confluence until the pre-registered test can run.

### Checked 2026-12-07: first recorded session, and an all-names page

**Capture check** (`scripts/stream_recorder/check_option_stream.py`, Schwab stream vs Alpaca's full delayed tape, QQQ/NVDA/AMD/MU/PLTR). The recorder was dark 10:36-14:58 ET (the stale-token bug fixed that afternoon), so the check was repeated on the minutes it was up.
- Final per-contract day volume matched the tape: median ratio 1.00-1.01 on every name. Volume, premium and the unusual-contract rule are therefore reliable for streamed contracts, gap or not.
- During uptime, recorded events covered 93-100% of tape volume for QQQ, NVDA, AMD and PLTR, and 69% for MU.
- Big prints (top 1% by premium) arriving as one update of at least full size within 10 s: 64% QQQ, 54% NVDA, 35% MU, 33% PLTR. The 2026-12-05 replay estimate was 99%. Misses by cause:
  - a smaller update within 10 s, i.e. the print's volume arrived split across updates (17-29%);
  - the contract was not subscribed at that moment, since the set is re-chosen every 15 min (3-4%, MU 18%);
  - the reader's 120 s silence rule reset the baseline and swallowed the print (1-11%);
  - no update at all within 10 s (2-8%, PLTR 41% on 87 prints).
- So big-trade counts undercount and must not be read as a print tape. Side was not checked: there are no historical option quotes on our plan.
- Next testable variant: re-run the catch rule summing all updates in 0-10 s, and drop or lengthen the silence rule only if subscription snapshots always carry open interest (true on 2026-12-05). Then re-check on a full session.
- **Correction (2026-12-08):** the "split across updates" misses were mostly a fault in the *check*, not the stream. The check matched updates by local receive time 0-10 s after the print, but the WSL clock runs up to ~1 s off exchange time (receive minus trade time p10 −1.1 s), so the update carrying a print was often received "before" it. Matched on Schwab's exchange trade time, the first update at or after a top-1% print held it in full for 91% (MU), 95% (NVDA) and 98% (QQQ); summing updates within 3 s added nothing. The silence rule was confirmed unnecessary (open interest appears only in subscription snapshots) and removed. Details: [options_flow_unusual_2026-12-08](../options_flow_unusual_2026-12-08/README.md) § 3.

**Options Flow page** (`UI/options_flow_dashboard.py`, port 8781): one page over the live stream (all 81 streamed names: premium, estimated lean, pace vs earlier today, unusual contracts) and the nightly table (all ~1,500 names: volume and put share vs own normal, net open-interest change, unusual contracts tagged opened/not opened, repeat, earnings before expiry, lottery, deep in the money). Deep in-the-money contracts (|Δ| ≥ 0.90) are hidden by default: on 2026-12-04 the top unusual contract by premium was a UNH 250C at Δ 1.0 ($449M), the profile of dividend or stock-replacement trades. Display only; no test was run.

No external source was used in this addendum. Data: Schwab LEVELONE_OPTIONS recordings and Alpaca `/v1beta1/options/trades`, as listed under Data sources above.
