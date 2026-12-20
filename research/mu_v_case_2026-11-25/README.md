# MU's V-shaped reversal on 2026-11-25: what we knew, what caused it, what would have alerted

Case study written 2026-12-18 for the Swing Watchlist page.

**Status:** this is a descriptive look at one day. That day sits inside the sealed Oct–Nov 2026 test window, so nothing here was used to set or tune a rule. The page's rules (`swing-watch@1`, `watch-move@1`) were frozen before this replay. One day proves nothing about an edge.

## Short answer

- **News did not cause the V.** Our news ledger has no MU-specific catalyst near the 11:53 ET low. The day's gap and slide came from a sector-wide AI selloff plus macro headlines: hot inflation and new tariffs. The last headline before the low was bearish. Reuters ran "Trump unveils new tariffs to fight excess factory capacity" at 11:51, two minutes before MU bottomed. The first rebound headlines (13:08 and 13:56 ET) described the recovery after it had happened.
- **It was a group move, not one burst of buying.** Memory and semiconductor names made a second low together between 11:43 and 11:53. SNDK, WDC, AMAT, AMD, INTC, LRCX, MRVL, TSM, SMH and MU all bottomed in those 10 minutes. The broad market had already bottomed at 09:45. Then the group turned at once:
  - At MU's low, only 4 of its 25 theme peers sat in the top half of the day's range.
  - Half of them were there by 12:01, three-quarters by 12:06, and 23 of 25 by 12:15.
  - SPY and QQQ were at 97% of their day's range by 12:15.
  - The rebound kept going for days: MU closed 601.25 that day (+9.7% off the low) and 731.58 on 12-01 (+33% off the low).
- **There is no order book for that day.** Our Schwab book recordings start 2026-12-03. The closest substitute is every trade signed as a buy or a sell against the national best bid/offer (SIP trades and quotes). It shows **sellers giving up rather than buyers rushing in**:
  - Selling got aggressive into the low: from 11:40 to 11:45, sweep orders that cross several exchanges at once were 2.2× more on the sell side.
  - Then price rose about $17 by 12:15 (549 to 565) on flow that was barely net buying (52% buy share).
  - There were no block-sized buys at the turn.
- **What the bot did.** The HTF swing module picked MU (#4) at its 14:37 run and bought the Dec-18 600 call at 59.40. It sold on 12-01 at 109.45 (+84% on the option). The Swing Watchlist page's pivot rule would have flagged MU at **13:20 ET, near $583**: 87 minutes after the low and +6.4% off it. The page's "moving" alert would **not** have fired; why is below.

## Timeline (ET, regular session; SIP 1-minute bars)

| Time | MU | What else |
|---|---|---|
| 11-24 close | 629.79 | Fell 11% on the day (from 707.70) in the AI selloff |
| 11-25 pre-open | 575 (−8.7%) | 09:32: Yahoo, "Dow, S&P 500, Nasdaq futures sink on hot inflation, new Trump tariffs as chip rout continues" |
| 09:30–09:45 | flush to ~557 | Broad market bottoms at 09:45 (SPY −3.25%, QQQ −4.76% at the low) |
| 10:00 | 578 | 23 of 25 peers in the top half of their range (first bounce) |
| 10:00–11:53 | grind lower | 11:09: Reuters, "Nasdaq slides 4% as AI selloff, tariff proposals rattle Wall St" |
| 11:40–11:45 | 548.9 | Sweep sells 150k shares vs sweep buys 68k: the most one-sided 5 minutes of the day |
| 11:51 | | Reuters: "Trump unveils new tariffs to fight excess factory capacity" |
| **11:53** | **548.13 low (−13.0%)** | Memory/semis lows 11:43–11:53; only 4/25 peers in the top half of their range |
| 12:01 / 12:06 | 557 / 561 | ≥50% / ≥75% of peers in the top half of their range |
| 12:15 | 567.78 | 23/25 peers in the top half; SPY and QQQ at 97% of their range |
| 13:08 | ~569 | CNBC: "Dow turns positive on the day as Wall Street attempts sell-off recovery" (first rebound headline) |
| **13:20** | **583.13** | **Page pivot trigger** (flickers off 13:22–13:35, then holds) |
| 14:37 | 599.33 | HTF swing picks MU #4; buys MU 600C 12/18 (filled 14:42 at 59.40) |
| close | 601.25 | +9.7% off the low, −4.5% on the day; volume 53.1M (1.35× the prior day) |
| 11-27 (half day) | 646.95 | +7.6% |
| 12-01 | 731.58 | HTF sells the call at 109.45 (take-profit) |

## What each source had on MU before the V

| Source | On 11-25 before noon | Later that day |
|---|---|---|
| News ledger (Google News RSS, Yahoo, Alpaca news) | 318 records on 214 tickers since the 11-24 close. MU items were sector recaps ("Nvidia, AMD, and Micron stocks sink as investors flee AI trade", 09:41) and Yahoo option-quote pages (now filtered out of the page) | Nothing MU-specific |
| Economic calendar | No scheduled release at midday (the calendar holds major events only) | |
| Options dealers (11-24 snapshot, in force on 11-25) | Put wall 600 (all scopes), call wall 650 weekly / 700 monthly, gamma flip 637, magnet 635; dealers **short gamma** (total −7.2M), the conventional "moves tend to run" state | MU opened 4% below the put wall and flushed 8.6% under it, then **closed on it** (601.25). The 11-25 snapshot moved the call wall to 630 and the weekly flip to 605 |
| Meta | 09:35 run: score below its cutoff | 14:37 run: score 0.958, #71 eligible (top 10 are picked) |
| HTF swing | 09:37 run: blocked by its activity gate (the 4-hour bar was minutes old) | **14:37 run: picked #4 → bought the call** |
| Momentum | Failed its candidate filter in every run | same |
| 30m swing | Direction confidence too low / expected value not positive in every scan | same |
| Dealer Ranker | 11-24 #1004 of 1,476 | 11-25 #1017 of 1,475 |
| Swing Watchlist page (replayed) | Pivot "setting up" from the open | Trigger from 13:20; #1 of the Top 10 at the close |

Module rows come from the decision archive (`Data/research/decision_state/<module>/`), and orders and fills from the broker fill journal (`decision_orders()`).

## Would the page have alerted on the V?

Replay: `replay_alerts.py` rebuilds the page's forming daily bar every minute from SIP 1-minute bars, appends it to the daily cache history through 11-24, and runs the frozen rules. Volume is paced with the collector's time-of-day curve from 12-14..12-17; a flat clock gives the same timings.

- **Pivot rule (`swing-watch@1`): yes, at 13:20 ET.** The rule needs:
  - a new 10-day low that is deep (≥4 ATR below the 60-day high, ≥1.5 ATR under EMA20);
  - a close in the top 40% of the day's range;
  - a lift of at least 0.5 ATR off the low;
  - volume at least 1.2× normal for the time of day.

  With MU's ATR at $67.8, the lift alone needed $34. That came at 13:20, at 583.13. As of today, a watch note on MU waiting for a "reversal" turns *ready* at that moment, and with desktop alerts on it now pings once (added today).
- **Moving alert (`watch-move@1`): no.** It needs "up ≥0.5 ATR on the day, or ≥1 ATR off the low and above the open". MU's November swings had pushed its ATR to 11% of price, so the V came to only 0.77 ATR off the low and the day stayed 0.44 ATR down. Volume was there all day (1.7–1.8× paced), but the price test never passed.
- **Peers.** The confirmation the page now shows would have read 4/25 at 11:53, 17/25 at 12:05 and 23/25 at 12:15, with SPY and QQQ near their highs.

| Minute | MU | MU off low | Peers in the top half of their range | Median peer off low | SPY / QQQ position in their range |
|---|---|---|---|---|---|
| 11:53 | 548.96 | +0.2% | 4/25 | +0.8% | 35% / 24% |
| 12:00 | 554.63 | +1.2% | 10/25 | +1.9% | 63% / 52% |
| 12:05 | 560.98 | +2.3% | 17/25 | +3.0% | 93% / 79% |
| 12:15 | 567.78 | +3.6% | 23/25 | +4.1% | 97% / 97% |
| 13:20 | 583.13 | +6.4% | 25/25 | +6.8% | 99% / 99% |

## Trade flow (SIP trades signed against the NBBO)

`trade_flow.py`: 1.53M trades, of which 1.50M were kept after dropping non-regular prints, and 1.24M NBBO quotes. Each trade is signed with the Lee & Ready quote rule (above or below the midpoint of the quote just before it), with the tick rule for the 17% that printed exactly at the midpoint. Kept volume (44.9M shares) is within 3% of the 1-minute bars' 46.1M.

| Window | Volume (M) | Buy share | Net (M shares) | Sweep buy share | Price |
|---|---|---|---|---|---|
| 09:30–10:00 | 7.10 | 46% | −0.55 | 51% | 577 → 580 |
| 10:00–11:00 | 7.53 | 48% | −0.30 | 49% | 578 → 560 |
| 11:00–11:30 | 3.19 | 50% | 0.00 | 51% | 561 → 556 |
| 11:30–11:53 | 2.69 | **42%** | −0.44 | **42%** | 556 → 549 |
| 11:53–12:15 | 2.68 | 52% | +0.10 | 54% | 549 → 565 |
| 12:15–13:00 | 4.55 | 50% | −0.01 | 52% | 568 → 568 |
| 13:00–14:00 | 5.47 | 50% | −0.03 | 50% | 569 → 588 |
| 14:00–15:00 | 5.67 | 51% | +0.14 | 56% | 590 → 597 |
| 15:00–16:00 | 6.03 | 52% | +0.18 | 52% | 597 → 600 |

Reading:
- Selling was heaviest and most aggressive just before the low.
- The turn came when selling dried up, not when big buyers arrived. Cumulative net flow was −1.31M shares at 11:50 and still about −1.2M at 13:00, while price rose $24.
- Blocks of 10,000 shares or more were nearly absent around the turn.

Limits:
- Quote-rule signing is wrong on a meaningful share of trades.
- 56.5% of the volume printed off-exchange, where midpoint crosses are common.
- Shifts of a point or two in buy share are noise. Only the 11:40–11:45 sweep imbalance stands out, and it is a single observation.

## What this means for the page

1. **Built today:** a ticker-first view on the Swing Watchlist page, so all of this is visible in one place for any name:
   - each module's latest verdict and the bot's orders and positions;
   - options levels in force and the newest snapshot;
   - day and swing level ladders;
   - peer and market confirmation.

   Desktop alerts now also fire when a watch note's setup prints, which would have caught MU at 13:20.
2. **The gap the case exposes:** both page rules are daily-bar rules scaled by daily ATR. On a stock whose ATR has blown out to 11% of price, a 9.7% intraday V barely registers. This one case is not evidence that an intraday rule would make money.
3. **Next testable variant** (not built, not tuned on this day): an *intraday flush-reversal* alert.
   - Trigger: the session low is made after 10:30. Price then regains the top half of the day's range, and at least 75% of theme peers do the same within 30 minutes.
   - Test: pre-register the thresholds, then run them on 2025 1-minute SIP bars for the 100-stock pool. That is outside the sealed window.
   - Outcome: the 5-session return against same-volatility names on the same days.
   - Data: the research 1-minute store holds only 04:00–10:00 and post-close windows, so full-session bars must be fetched first (about 1,000 Alpaca requests, roughly 10 minutes off-hours).
   - First check: how often the trigger fires, before any outcome is looked at.

## Files

- `fetch_bars.py`: 1-minute SIP bars (raw, extended hours) for MU, 25 AI peers, 10 non-AI controls and 9 index ETFs, 2026-11-23..11-30. Output `Data/research/case_studies/mu_20261125/bars_1m.parquet`.
- `replay_alerts.py`: minute-by-minute replay of the page rules. Output `.../replay_minutes.parquet`.
- `trade_flow.py`: signed trade flow from `Data/research/sip_ticks/MU/2026-11-25_{trades,quotes}.parquet`, fetched with `scripts/research_data/fetch_sip_ticks.py`. Output `.../flow_1m.parquet`.
- Every output refuses to overwrite.

## Sources

- C. M. C. Lee & M. J. Ready, "Inferring Trade Direction from Intraday Data," *Journal of Finance* 46(2): 733–746 (1991), DOI [10.2307/2328845](https://doi.org/10.2307/2328845). Used for the quote rule and the tick rule.
- Alpaca, [Historical stock data](https://docs.alpaca.markets/docs/historical-stock-data-1) (undated documentation): SIP 1-minute bars, trades and NBBO quotes, pulled 2026-12-18. The trade condition codes follow the CTA/UTP plan definitions as Alpaca passes them through; the exclusion list is ours.
- Headlines from our intraday news ledger (`signals/news/data/processed/live_catalyst_records.parquet`; poller `scripts/intraday_catalyst_poll.py`), as captured with publication times. The ledger stores no article URLs, so these are flagged incomplete:
  - Yahoo Finance, "Stock market today: Dow, S&P 500, Nasdaq futures sink on hot inflation, new Trump tariffs as chip rout continues" (2026-11-25 09:32 ET);
  - Yahoo Finance, "Nvidia, AMD, and Micron stocks sink as investors flee AI trade" (09:41);
  - Reuters, "Nasdaq slides 4% as AI selloff, tariff proposals rattle Wall St" (11:09);
  - Reuters, "Trump unveils new tariffs to fight excess factory capacity, undeterred by midterms defeat" (11:51);
  - MarketWatch, "Oracle's stock sinks toward a 3-year low as the AI trade continues to unravel" (11:52);
  - Reuters, "AI stock rout deepens, with Anthropic hitting $74" (11:52);
  - CNBC, "Dow turns positive on the day as Wall Street attempts sell-off recovery: Live updates" (13:08);
  - Yahoo Finance, "Stock market today: Dow, S&P 500, Nasdaq pare losses as AI-fueled rout continues" (13:56).
- Local data:
  - shared daily bar cache;
  - nightly dealer snapshots `Data/dealer_positioning/historical_snapshots/20261124|20261125/`;
  - module decision archive;
  - broker fill journal;
  - Schwab minute collector days 2026-12-14..17 (volume pace curve only).
