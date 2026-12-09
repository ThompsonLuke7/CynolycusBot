# What makes an unusual option trade worth reading, and what our capture can see (2026-12-08)

Status: research note plus data-quality fixes. **No outcome test was run.** Everything below is either a
literature summary, a data-quality check, or a descriptive study on data before the sealed Oct–Nov 2026
window. The planned tests are in [PREREGISTRATION.md](./PREREGISTRATION.md).

Scope: the Options Flow page (port 8781), the live reader `UI/amethyst_live_flow.py`, the recorder
`scripts/stream_recorder/schwab_book_recorder.py`, and the nightly table `signals/options_flow/daily_flow.py`.
No trading module uses option flow.

## 1. Volume versus open interest: what "unusual" does and does not prove

**Our "unusual" rule** (at least 500 contracts traded and at least 2× the day's starting open interest) is a
screen for attention, not proof of positioning.

**Volume above open interest does not mean new positions were held.** Every trade has a buyer and a seller,
and each side is either opening or closing. Open interest (OI) is the number of contracts still held at the end
of the day. It changes only when both sides open (+1) or both sides close (−1).
- **Closing is capped by the starting OI.** Only contracts that already exist can be closed. So volume far above
  OI does prove that many *opening* trades happened during the day.
- **Same-day round trips leave no OI.** A position opened at 10:00 and closed at 14:00 adds two trades of volume
  and zero OI. Day traders do exactly this. Example: the QQQ 643 call expiring the same day traded about
  320,000 contracts on 2026-12-07 against a starting OI of 123. Almost none of it could still be open at the
  close, because the contract expired that afternoon.
- **So the next morning's OI is the only evidence of what was held overnight.** OI(t+1) − OI(t) is the net number
  of positions opened on day t. The page's OPENED tag means OI rose by at least half the volume.

**Volume equal to OI can mean four different things:**
1. Every existing holder closed, so OI falls toward 0.
2. The same number of new positions were added, so OI doubles.
3. Positions moved from one holder to another (one side opens, the other closes), so OI is unchanged.
4. The volume was all day trading, so OI is unchanged.

Only the next day's OI separates cases 1–2 from 3–4, and only the side (bought at the ask or sold at the bid)
separates "someone bought" from "someone sold".

**What OI cannot tell us:** direction. An OI rise of 5,000 calls is 5,000 calls bought *and* 5,000 sold. Whether
the aggressive side was the buyer comes from the side estimate (live stream only), not from OI.

## 2. What makes a good unusual option for a directional read

The literature and our own checks point to a short list. Strength of evidence in brackets.

| Marker | Why it matters | Evidence |
|---|---|---|
| **Opening, not closing** | The predictive information is in *opening* trades. New buy volume predicts next-week returns; closing trades do not. | Strong ([Pan & Poteshman 2006](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908); [Ge, Lin & Pearson 2016](https://econpapers.repec.org/RePEc:eee:jfinec:v:120:y:2016:i:3:p:601-622)) |
| **Signed: bought at the ask vs sold at the bid** | Unsigned volume says little. Signed volume ("positive" = bought calls + sold puts) leads the stock. | Strong ([Easley, O'Hara & Srinivas 1998](https://rpc.cfainstitute.org/research/cfa-digest/1998/11/option-volume-and-stock-prices-evidence-on-where-informed-traders-trade-digest-summary)) |
| **Weighted by delta (stock exposure), not contract count** | The imbalance in *delta-weighted* option orders predicts stock returns. A 0.10-delta lottery call carries a tenth of the exposure of an at-the-money one. | Strong ([Hu 2014](https://ideas.repec.org/a/eee/jfinec/v111y2014i3p625-645.html)) |
| **Before a known event** | Unusual out-of-the-money call buying before M&A announcements and before earnings carries information. | Strong for M&A ([Augustin & Subrahmanyam 2020](https://annualreviews.org/doi/full/10.1146/annurev-financial-012820-033052)) |
| **Aggressive: swept across exchanges** | Intermarket sweep orders carry more information than other orders in *equities*. Options sweeps are assumed to behave the same, but this is not tested. | Moderate, by analogy ([Chakravarty, Jain, Upson & Wood 2012](https://econpapers.repec.org/RePEc:cup:jfinqa:v:47:y:2012:i:02:p:415-435_00)) |
| **Implied volatility moves with it** | Calls priced rich relative to puts (put–call parity deviation), and rising call IV, predict stock returns. | Strong ([Cremers & Weinbaum 2010](https://ideas.repec.org/a/cup/jfinqa/v45y2010i02p335-367_00.html); [An, Ang, Bali & Cakici 2014](https://drupalgsb-test.paas.cc.columbia.edu/sites/default/files-efs/pubfiles/3954/The%20Joint%20Cross%20Section%20of%20Stocks%20and%20Options.pdf)) |

**Red flags: volume that looks unusual but is usually not a directional bet**

| Pattern | Why it is not a directional bet | Evidence |
|---|---|---|
| **Lottery calls** (short-dated, far out of the money) | This is the retail profile, and it loses on average. Lottery-like options and stocks are overpriced. | [Bryzgalova, Pavlova & Sikorskaya 2023](https://lbsresearch.london.edu/id/eprint/2827); [Boyer & Vorkink 2014](https://ideas.repec.org/a/bla/jfinan/v69y2014i4p1485-1527.html); [Bali, Cakici & Whitelaw 2011](https://econpapers.repec.org/RePEc:eee:jfinec:v:99:y:2011:i:2:p:427-446) |
| **Very high option volume relative to stock volume** | High option-to-stock volume predicts *lower* returns: short sellers use options when shorting stock is costly. | [Johnson & So 2012](https://ideas.repec.org/a/eee/jfinec/v106y2012i2p262-286.html) |
| **Deep in-the-money calls on the last day before an ex-dividend date** | This is dividend capture or arbitrage. Holders exercise early and traders churn exactly those calls; OI collapses the next day. | [Hao, Kalay & Mayhew 2010](https://doi.org/10.1093/rfs/hhp058) |
| **0DTE same-day volume** | Mostly round trips; no overnight position (section 1). | Our data |
| **Multi-leg spreads** | One leg bought and one sold, so the side of a single leg misleads. The quote rule is ~83% accurate overall and >87% once complex trades are excluded. | [Savickas & Wilson 2003](https://ideas.repec.org/a/cup/jfinqa/v38y2003i04p881-902_00.html) |

Vendor "unusual activity" screens use similar thresholds: Barchart uses volume over 500, OI over 100, a last price
over $0.10 and volume/OI of at least 1.25 ([Barchart](https://www.barchart.com/options/unusual-activity)). Those are
definitions, not evidence that the flagged trades predict anything.

**Putting it together for our goal (directional bets, positioning imbalance):** the best candidate is a contract
that is **opened** (OI confirmed), **bought at the ask**, carries real **delta dollars**, is **not a lottery**, **not
deep ITM into an ex-dividend date**, and ideally **repeats** or sits **before a catalyst**. The page already has every
one of these as a tag or filter except the side for nightly rows (the nightly chain has no trades).

### Stock replacement: directional, but hard to see

A stock-replacement trade buys a deep in-the-money call (delta near 1) instead of 100 shares. It is a **bullish
directional bet** with less capital and a capped loss. The problem is that one deep-ITM call print looks the same as:
- a dividend trade (now tagged DIV PLAY, below);
- a conversion or reversal (option plus stock, market-neutral);
- a covered-call buy-back.

Without the stock leg we cannot tell these apart. So the page keeps "hide deep ITM" on by default, and
pre-registered test U2 measures whether deep-ITM opened calls *outside* dividend windows carry any signal before
we treat them as directional.

## 3. Data-quality checks on the live capture (2026-12-07 session)

All checks are on the 12-07 recording (MU, NVDA, QQQ for the print checks) against Alpaca's consolidated tape,
which arrives 15 minutes late. The recorder was up 09:33–10:35 and 15:01–16:00 ET. The gap was a Schwab
refresh-token failure ("invalid_grant") from 10:37 until a manual re-auth.

| Check | Result | Action |
|---|---|---|
| Does `OPEN_INTEREST` appear outside subscription snapshots? | No. Every contract's first update carried it (3,644 of 3,644). It never appeared in any of 15.7M updates that came within 120 s of the previous one. It appeared in 47% of updates after a 15-minute-plus gap (re-subscriptions at the 15-minute refresh). | **Removed the 120 s silence rule.** It had thrown away 1,231 real trade updates in quiet contracts (10,899 contracts, about $2.0M premium). |
| Big prints (top 1% by premium) caught as one full-size update | MU 91%, NVDA 95%, QQQ 98% (first update at or after the print's **exchange** time; 538 / 1,535 / 3,627 prints) | **No reader bug.** The earlier "33–64% caught" came from the *check*, which matched on local receive time. The WSL clock is up to ~1 s off exchange time (receive minus trade time: p10 −1.1 s, p50 +0.1 s; 43% negative). Under the old 0–10 s receive window, MU was 44%, NVDA 58% and QQQ 67%. Fixed `check_option_stream.py` to match on trade time. |
| Side (ask/bid) vs the recorded quote in force at the print's own time (top-5% prints) | The reader's rule (prior quote) agrees 99.3% (MU), 95.4% (NVDA) and 91.3% (QQQ) when both call a side. It calls a side on 87–97% of the prints the reference signs. A same-update quote does much worse (52–73%). | Kept the reader's rule. |
| Contract churn at the 15-minute re-choose | 218–368 of ~2,836 contracts swapped per refresh around the open. A swapped contract loses its trades until the next snapshot. | **Added hysteresis**: a streamed contract stays while within 2 strikes beyond its band, using the room up to a 2,980 cap (Schwab's limit is 3,000). Takes effect at the next recorder restart. |

**Limits of the side check.** The reference uses the same conflated Schwab quote stream, timed with the exchange
timestamp. So the check tests the reader's *timing* approximation, not how good the quote rule is. Against true
trade initiators, the quote rule scores about 83% in the literature (Savickas & Wilson 2003). Price-improvement
auctions fill between the bid and ask, so much retail flow stays "mid".

## 4. Do the 65 most active names move together?

Question: are the 65 liquidity-ranked names streamed beyond the fixed 16 one diversified set, or a few bets? Could
each get its own trader?

Data: Alpaca daily bars 2025-10-01..2026-09-30 (before the sealed window). Bars with ≥4× price gaps were dropped.
The list is today's selection, so it is survivor-shaped. Comparison: the 1,000 most liquid names, plus 200 random
sets of 65 matched on volatility.

| Measure | 65 most active | Comparison |
|---|---|---|
| Median annual volatility | 71% | 33% (liquid 1,000) |
| Median beta to QQQ | 1.55 | 0.25 (liquid 1,000) |
| Average pairwise correlation | 0.206 | 0.105 (vol-matched random; 5–95%: 0.085–0.131) |
| Average residual correlation (after SPY and QQQ) | 0.064 | 0.030 (vol-matched random; 0.022–0.041) |
| Equal-weight basket vs QQQ | corr 0.82, beta 1.54, vol 38% | — |
| Share of up days / daily skew | 48.6% / +0.51 | — |

Clusters by residual correlation:

| Cluster | Avg residual corr | Names |
|---|---|---|
| AI infrastructure, crypto miners, quantum, space | 0.38 | CRWV IREN NBIS APLD ORCL MARA IONQ LAES RKLB CIFR WULF ASTS RIOT RGTI QUBT QBTS |
| Software / cloud | 0.40 | PLTR CRWD SNOW PANW CRM NOW MDB OKTA IBM |
| Crypto / fintech | 0.45 | MSTR HOOD SOFI COIN CRCL BMNR HIMS |
| Memory | 0.41 | MU SNDK LITE |

Pairs: NIO/BABA, RKT/AAL, BE/CRDO, SMCI/DELL. The other 22 names did not cluster.

**Answer.** The 65 are mostly **amplified market beta plus four themes**, not 65 independent bets. Their
co-movement is about twice that of random high-volatility names. Direction is not one-sided: under half of days
are up, with slightly fatter up-tails. So "most active" means more volatile and more market-sensitive, either way.
**Per-ticker traders are possible, but risk has to be capped per cluster and on total market beta.** Otherwise, five
"independent" AI-infrastructure trades are one trade five times over. Literature note: high option-to-stock volume
predicts *lower* returns (Johnson & So 2012), so membership itself is pre-registered as test A1, not assumed bullish.

## 5. Is the nearest expiry enough? No

26 archive nights with a next-session OI, the 81 streamed names. "Inside the live window" means the expirations
and strikes the stream covers.

| Share inside the live window | Value |
|---|---|
| Volume | 47.4% |
| Premium | 20.0% |
| Unusual premium | 43.7% |
| **Opened premium (OI-confirmed positioning)** | **8.8%** ($3.1B inside vs $32.1B outside) |

Opened premium by days to expiry:

| Days to expiry | 81 names | All names |
|---|---|---|
| 0 | 0% | — |
| 1–7 | 22% | 20% |
| 8–30 | 31% | 32% |
| 31–60 | 21% | 23% |
| 61–90 | 13% | 14% |
| 91–120 | 12% | 12% |

**Answer.** The live stream sees most of the *activity* but under a tenth of the *positioning*. Positions that are
held overnight sit mostly 1–60 days out, plus a real tail past 60 days.
- A March 2027 bet (about 100 days out) **is** in the nightly table, which covers 120 days.
- It is **not** in the live stream.
- LEAPS beyond 120 days are in neither, so their share is unknown.

Options for coverage, not built yet:
- **(a)** Poll full chains for the 81 names every 10–15 minutes over REST and difference `totalVolume`. Request
  count is well under Schwab's ~120/min. This gives far-dated volume intraday, with no side.
- **(b)** A nightly far-dated pass (121+ days) written to a separate file, so the IV-surface features keep their
  definition.

Test C1 in the pre-registration sizes the LEAPS share first.

## 6. Other changes in this pass

- **Dividend context.** `signals/options_flow/dividends.py` caches Alpaca cash dividends (`Data/options_flow/cash_dividends.parquet`).
  - Alpaca filters by process date. Declared dividends are listed ahead of the ex-date.
  - The nightly overview tags **DIV PLAY**: an in-the-money call on the last session before an ex-date, whose time
    value is below the dividend. The page hides these by default.
  - It also shows **EX-DIV** next to names going ex the next session. UNH 2026-12-04 (ex-date 12-07, $2.32) is the
    motivating case.
- **Morning OI.** OI for day t is computed in OCC's overnight batch and reaches vendors before the open
  ([OCC batch processing](https://prd-web.theocc.com/market-data/market-data-reports/other-market-data-info/batch-processing)).
  The "~6:30 AM ET" figure is common vendor guidance and was not verified here. A 07:30 ET chain capture would move
  "opened" from the next evening to the next morning. Check D2 verifies whether Schwab's chain OI has updated by
  then before anything is built.
- **How much of the unusual list is not a directional bet.** On the five nights 12-01..12-07:
  - deep-ITM contracts carried 24–82% of each night's top-400 unusual premium;
  - DIV PLAY explained 1–39% (UNH 12-04: the 250C and 260C, $449M and $350M);
  - the 12-03 peak (82%) was mostly NOT OPENED deep-ITM puts on names that had fallen (LULU, NKE, RDDT, COIN),
    i.e. positions being closed, not bets.

  This is why "hide deep ITM" stays on by default.
- **Fixed two unrelated test failures** from other uncommitted work:
  - the Amethyst footer wording;
  - the weekend-schedule test now exempts loops tagged `READ-ONLY` (the broker fill reconciliation is a read-only
    call).

## Sources

- Augustin, P., & Subrahmanyam, M. G. (2020). Informed Options Trading Before Corporate Events. *Annual Review of Financial Economics* 12, 327-355. https://annualreviews.org/doi/full/10.1146/annurev-financial-012820-033052
- An, B.-J., Ang, A., Bali, T. G., & Cakici, N. (2014). The Joint Cross Section of Stocks and Options. *Journal of Finance* 69(5), 2279-2337. PDF: https://drupalgsb-test.paas.cc.columbia.edu/sites/default/files-efs/pubfiles/3954/The%20Joint%20Cross%20Section%20of%20Stocks%20and%20Options.pdf (Columbia-hosted copy; publisher link not checked)
- Bali, T. G., Cakici, N., & Whitelaw, R. F. (2011). Maxing Out: Stocks as Lotteries and the Cross-Section of Expected Returns. *Journal of Financial Economics* 99(2), 427-446. https://econpapers.repec.org/RePEc:eee:jfinec:v:99:y:2011:i:2:p:427-446
- Barchart. Unusual Options Activity (screen definition). https://www.barchart.com/options/unusual-activity (accessed 2026-12-07)
- Boyer, B. H., & Vorkink, K. (2014). Stock Options as Lotteries. *Journal of Finance* 69(4), 1485-1527. https://ideas.repec.org/a/bla/jfinan/v69y2014i4p1485-1527.html
- Bryzgalova, S., Pavlova, A., & Sikorskaya, T. (2023). Retail Trading in Options and the Rise of the Big Three Wholesalers. *Journal of Finance* 78(6), 3465-3514. https://lbsresearch.london.edu/id/eprint/2827
- Chakravarty, S., Jain, P., Upson, J., & Wood, R. (2012). Clean Sweep: Informed Trading through Intermarket Sweep Orders. *Journal of Financial and Quantitative Analysis* 47(2), 415-435. https://econpapers.repec.org/RePEc:cup:jfinqa:v:47:y:2012:i:02:p:415-435_00
- Cremers, M., & Weinbaum, D. (2010). Deviations from Put-Call Parity and Stock Return Predictability. *Journal of Financial and Quantitative Analysis* 45(2), 335-367. https://ideas.repec.org/a/cup/jfinqa/v45y2010i02p335-367_00.html
- Easley, D., O'Hara, M., & Srinivas, P. S. (1998). Option Volume and Stock Prices: Evidence on Where Informed Traders Trade. *Journal of Finance* 53(2), 431-465. https://rpc.cfainstitute.org/research/cfa-digest/1998/11/option-volume-and-stock-prices-evidence-on-where-informed-traders-trade-digest-summary
- Ge, L., Lin, T.-C., & Pearson, N. D. (2016). Why Does the Option to Stock Volume Ratio Predict Stock Returns? *Journal of Financial Economics* 120(3), 601-622. https://econpapers.repec.org/RePEc:eee:jfinec:v:120:y:2016:i:3:p:601-622
- Hao, J., Kalay, A., & Mayhew, S. (2010). Ex-dividend Arbitrage in Option Markets. *Review of Financial Studies* 23(1), 271-303. https://doi.org/10.1093/rfs/hhp058
- Hu, J. (2014). Does Option Trading Convey Stock Price Information? *Journal of Financial Economics* 111(3), 625-645. https://ideas.repec.org/a/eee/jfinec/v111y2014i3p625-645.html
- Johnson, T. L., & So, E. C. (2012). The Option to Stock Volume Ratio and Future Returns. *Journal of Financial Economics* 106(2), 262-286. https://ideas.repec.org/a/eee/jfinec/v106y2012i2p262-286.html
- Options Clearing Corporation. Batch Processing (market data reports). https://prd-web.theocc.com/market-data/market-data-reports/other-market-data-info/batch-processing (accessed 2026-12-07; the exact morning release time was not confirmed)
- Pan, J., & Poteshman, A. M. (2006). The Information in Option Volume for Future Stock Prices. *Review of Financial Studies* 19(3), 871-908. https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908
- Savickas, R., & Wilson, A. J. (2003). On Inferring the Direction of Option Trades. *Journal of Financial and Quantitative Analysis* 38(4), 881-902. https://ideas.repec.org/a/cup/jfinqa/v38y2003i04p881-902_00.html
- Findings came from abstracts, repository records and secondary summaries; full texts were not read.
- Data/API: Schwab streamer `LEVELONE_OPTIONS` recording 2026-12-07 and recorder log; Schwab `/chains` (recorder); Alpaca `/v1beta1/options/trades` (12-07 prints for MU, NVDA, QQQ); Alpaca `/v1/corporate-actions` `cash_dividend` (fetched 2026-12-08); Alpaca daily bars 2025-10-01..2026-09-30 (65-name study); nightly `iv_contracts` archive 2026-09-11..2026-12-07 (coverage study).
