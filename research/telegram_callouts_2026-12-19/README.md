# PrimeOption Telegram callouts: update through 2026-12-18 (2026-12-19)

Update of the [2026-12-02 study](../telegram_callouts_2026-12-02/README.md). Same channel, same frozen extraction
and scoring rules, 12 more trading days of posts. The December-expiry contracts excluded last time are now in.
Results are retrospective and gross of commissions.

## Verdict (free-channel member, which is the user's seat)

* **Following every alert: Doesn't work.** From Aug 14 to Dec 18 (89 trading days, 1,166 alerts) a free-channel
  member loses **-9.7% per trade** at mid fills (t = -3.4) and -20.6% at conservative fills. 36% of trades win.
  At $100 per alert that is **-$11.3k on $116.6k of premium** (-$24.0k at conservative fills).
  Four of the five calendar months lost money.
* **December on its own: Can't tell yet, and probably luck.** Dec 3-18 (12 days, 209 alerts) averaged
  **+11.1% per trade**. But the median trade still lost (-5.4%), only 40% won, and the 95% CI is -9% to +32%
  (t = 0.9). Without its five best trades December is **-6.1%**. At conservative fills it is -2.6%. The five
  winners were cheap out-of-the-money calls and puts, mostly expiring within two days, held to expiry
  through a sharp market swing: SPY fell from 728
  (Dec 4) to 689 (Dec 15) and was back at 727 on Dec 18. Holding *every* December alert to expiry, regardless
  of the channel's exit posts, averaged +36% per trade, against -12% before December. So the market paid
  options buyers that month, and the callers' entry timing adds nothing measurable on top: +12pp versus a
  random minute in the same contract, t = 1.6, with ~19pp the smallest gain this sample could detect.
* **Their own scorecard is still not reproducible.** On December trades with a posted close they claim +37% and
  80% winners. Mirroring those closes from the free channel gives +7% (mid) / -8% (conservative), 47% winners.

## The one open idea from 12-02 (pre-registered forward test)

The 12-02 writeup left one variant open: the bot-format copy-trading ledger, at the VIP post time, beats a random
entry in the same contract (R4 excess > 0). It was fixed before any December data was fetched.

* **Result on Dec 3-18 (55 trades, 12 days): +3.0pp, t = 1.0. Can't tell yet.** With this little data, only an
  edge above 37pp per trade would show up. Detecting the +4.3pp seen over the whole period needs about
  **320 trading days (~1,600 bot-format trades, ~15 months)** at the volatility seen so far.
* That variant needs the VIP post time, and the user no longer has VIP access. From the free-channel clock the
  same segment is **-1.1pp** versus random entry over the full period. For this user the idea is exhausted.

## Headline numbers

Follow-all (R4: sell at their first posted close or result, else hold to expiry or 15 trading days). "Settled"
values hold-to-expiry stock and ETF options at intrinsic value from the official close (see below). All other
columns use the frozen 12-02 rules.

| clock | period | trades (days) | mean, frozen | **mean, settled** | settled, conservative | median | win | t | without top 5 | 95% CI (settled) |
|---|---|---|---|---|---|---|---|---|---|---|
| free channel | Aug 14 - Dec 18 | 1,166 (89) | -7.5% | **-9.7%** | -20.6% | -12.1% | 36% | -3.4 | -15.0% | -19% to +1% |
| free channel | Aug 14 - Dec 2 | 957 (77) | -12.5% | **-14.2%** | -24.5% | -13.6% | 35% | -4.1 | -20.6% | -25% to -3% |
| free channel | **Dec 3 - Dec 18** | 209 (12) | +15.3% | **+11.1%** | -2.6% | -5.4% | 40% | +0.9 | -6.1% | -9% to +32% |
| VIP | Aug 14 - Dec 18 | 1,155 (90) | -3.2% | **-5.5%** | -16.9% | -10.8% | 41% | -1.4 | -10.3% | -14% to +3% |
| VIP | Aug 14 - Dec 2 | 948 (78) | -7.0% | **-8.9%** | -19.8% | -13.0% | 41% | -1.8 | -14.2% | -18% to +1% |
| VIP | **Dec 3 - Dec 18** | 207 (12) | +14.3% | **+10.4%** | -3.9% | -3.0% | 44% | +0.8 | -10.9% | -11% to +36% |

Calendar months, free-channel clock, settled (Dec includes Dec 1-2):

| month | trades | mean (mid / conservative) | median | win | $100 per alert (mid / conservative) |
|---|---|---|---|---|---|
| Aug | 35 | -17.4% / -24.5% | -4.8% | 37% | -$609 / -$859 |
| Sep | 220 | -18.3% / -26.5% | -11.8% | 33% | -$4,030 / -$5,833 |
| Oct | 285 | -6.4% / -17.5% | -16.0% | 36% | -$1,834 / -$4,996 |
| Nov | 376 | -15.5% / -26.9% | -14.8% | 35% | -$5,830 / -$10,120 |
| Dec | 250 | +4.0% / -8.7% | -7.4% | 38% | +$992 / -$2,171 |

Full segment tables: `run_03/summary_table.md` (VIP clock) and `run_04_seen/summary_table.md` (free channel);
December only: `summary_table_since_2026-12-03.md` in each run. Headline numbers: `headline.json` (`headline.py`).

## What changed since 12-02

* **New posts.** 1,363 messages (ids 5,068-6,455, Dec 3-18), 1,052 of them VIP forwards. That gives 266
  entries, 228 closes and 97 claims, which become 207 December ideas on the VIP clock and 209 on the
  free-channel clock.
* **Old posts.** No message from the 12-02 snapshot was deleted or edited. 25 new message ids are missing
  (deleted, content unknown). Subscribers went from 1,537 to 1,501.
* **Prices.** 1,414 of 1,456 contract keys resolved (97%). The 83 December-expiry keys excluded on 12-02 are
  now fetched. 30 keys are still listed and refused by Alpaca (15 expire Jan 15, 7 Dec 24), and 12 never printed.
* **Reproduction.** All 903 ideas from the 12-02 run reproduce exactly, field for field. Adding the 51
  December-expiry ideas from before Dec 3 moves the old VIP-clock follow-all from -7.6% to -7.0%.
* **Free-channel delay is unchanged.** 37% of December entries reached the free channel more than 5 minutes
  after the VIP post (35% before), and 14% more than an hour after (13% before). December entry prices that
  printed only before the post: 29% (about a third before).

## Recent window only (user request, 2026-12-19)

The user followed the channel over the last one to two months and asked for that period alone (`recent.py`,
`recent.json`, per-trade file `recent_ideas_free_clock.csv`). Settled follow-all returns, $100 per alert.

| window | clock | alerts | mean (mid / conservative) | median | win | $100 per alert (mid / conservative) | without top 5 |
|---|---|---|---|---|---|---|---|
| Nov 18 - Dec 18 | free channel | 416 | -4.5% / -16.1% | -9.1% | 36% | -$1,855 / -$6,701 | -13.2% |
| Nov 18 - Dec 18 | VIP | 414 | +2.9% / -9.9% | -5.4% | 44% | +$1,201 / -$4,102 | -8.9% |
| Oct 19 - Dec 18 | free channel | 759 | -11.2% / -22.4% | -12.9% | 35% | -$8,513 / -$17,007 | -18.5% |
| Oct 19 - Dec 18 | VIP | 750 | -6.9% / -18.7% | -12.3% | 41% | -$5,189 / -$14,053 | -13.6% |

* Weekly, free channel, $100 per alert. Only two of nine weeks made money, at mid fills:
  * week of Nov 2: +$1,011, from one SPX put up 2,240%;
  * week of Dec 14: +$2,428.
  * The other seven weeks ran from -$130 to -$3,104.
* **"It worked on the chart" is common, but not special.** 58% of alerts traded at least 50% above the
  follower's fill at some point, and 41% at least doubled. A random minute in the same contract on the same day
  does nearly as well: 56% and 38% (`recent_peak_control.py`; +2.7pp and +3.6pp, t 1.8 and 2.0, MDE 4-5pp;
  exploratory, rule set after the recent cut was seen). Can't tell yet whether the alerts' timing adds anything.
* Why chart wins did not become follower wins (free channel, Oct 19 - Dec 18):
  * 44% of alerts never got an exit or result post, and 34% went to about zero with no post.
  * 62 alerts doubled at some point and then finished at -50% or worse.
  * In 129 of the 274 trades where the channel posted a gain, a follower who bought at the alert lost money.
    Examples:
    * SPX 7270P 11/17: "Closed @ $7.78, +159%" was posted while the contract traded at $0.04-0.05. After the
      alert it never traded above $2.35.
    * SPY 724C 11/24: averaged down twice, then posted "+9.5%".
    * MU 910C 10/23: the new entry and its +91.7% close reached the free channel in the same minute.

## Exits, our own system, and what the winners had in common (2026-12-20)

The user asked three questions: can the winners be recreated, would any part of our system have caught them, and
would different exits have helped? Free-channel clock throughout; settled values; gross of commissions.

### 1. Different exits (pre-registered: `exits_prereg.md`, code `scripts/telegram/exit_rules.py`)

Nine fixed exit rules were applied to every alert. A rule was picked on Aug 14 - Oct 16 and judged on
Oct 19 - Dec 18. Each rule was also run on random entry minutes in the same contract, to separate the exit from
the picks. Full tables: `exits_summary.json` (`exits_summary.py`).

| rule (free channel, test Oct 19 - Dec 18, 759 alerts) | mean (mid / conservative) | median | win | $100 per alert (mid / conservative) | vs random entry (t) |
|---|---|---|---|---|---|
| E0 their exits, else expiry (baseline) | -11.2% / -22.4% | -12.9% | 35% | -$8,513 / -$17,007 | +2.0pp (0.1) |
| **E1 hold, sell at 15:45 (the pick)** | **+9.6% / -1.6%** | -44.7% | 27% | +$7,282 / -$1,229 | +23.2pp (1.8; MDE 33pp) |
| E2 take profit +25% | -8.8% / -22.8% | +25.5% | 58% | -$6,711 / -$17,339 | -4.9pp (-2.8) |
| E3 take profit +50% | -10.3% / -23.6% | -6.2% | 47% | -$7,855 / -$17,881 | -3.2pp (-1.5) |
| E4 take profit +100% | -8.8% / -22.3% | -25.1% | 38% | -$6,708 / -$16,904 | +0.4pp (0.6) |
| E5 +50% target / -50% stop | -4.3% / -18.2% | -19.7% | 42% | -$3,244 / -$13,810 | +0.4pp (-0.1) |
| E6 trail after +50% | +1.2% / -10.2% | -8.8% | 46% | +$895 / -$7,769 | +9.5pp (1.1) |
| E7 half at +50%, rest baseline | -9.5% / -22.3% | -8.6% | 38% | -$7,245 / -$16,928 | +2.3pp (0.4) |
| E8 take profit +100%, else baseline | -10.9% / -24.7% | -4.7% | 43% | -$8,248 / -$18,748 | -4.9pp (-1.1) |

* **Verdict on the pick (hold to 15:45): not "Works" by the pre-registered bar** (conservative mean > 0 and t >= 2
  vs random entry); really **Can't tell yet**.
  * It is a lottery: 27% of trades win, and the median trade loses 45%.
  * Two crash days carry it. Without Nov 2 and Nov 5 it is -8.9% (-18.4% conservative). The single best
    trade, XSP 760P on Nov 5, went from $0.39 to $23.
  * Confirming a +10% per trade edge would need about 680 trading days. Last month alone it was -0.9%.
  * At VIP timing the same rule shows +12.8% / +0.8%, t 2.1 versus random entry. Without Nov 2 and Nov 5 it
    is -3.2%.
* **Taking profits early makes it worse.** Every take-profit rule raises the win rate (58% at +25%) and loses
  more money. The few 10-50x payoffs pay for everything, and a target cuts them off. Against random entries, the
  +25% target is significantly worse (t -2.8).

### 2. Did any part of our system flag them? (`system_overlap.py`, Nov 17 - Dec 18, 430 alerts)

* Our modules scored the underlying on 89% of alert days, so we see these names. But no module bought the same
  thing at the same time:
  * **SPY Day Trader** was flat at every big index winner (Dec 10, 14, 18). When it pointed the same way as an
    alert, the alert did worse: -13.7% vs -4.6% when it pointed the other way (28 alerts each).
  * **Swing 30m** never selected the same ticker and side on an alert day.
  * **Intraday structure** had setups in both directions before most index alerts (same direction before 44% of
    alerts, opposite 40%, both 32%), so its agreement carries little information.
    * Exploratory: when it had *only* same-direction setups (53 alerts), holding to the close made +16%. With
      only opposite setups (34) it made -47%. Can't tell yet at this size.
  * **Momentum** held MU on Dec 14-18. MU calls won on Dec 16 (+848%, +580%) and went to zero on Dec 14 and
    Dec 18, so this is one ticker, not a signal.
* Alerts where any module agreed: -0.7% (follow their exits) vs -8.4% where none did. Holding to the close:
  -5.2% vs +2.0%. Agreement with our system does not improve the alerts.

### 3. What the winners had in common (`winner_traits.py`, 1,166 alerts)

* **Nothing knowable at the alert picks winners.** No trait gives a positive mean with t >= 2: premium, time of
  day, index vs stock, "lotto" tag, bot format, or SPY's move so far. Several traits reliably lose:
  * single stocks: -19% per trade;
  * more than 5 days to expiry: -34%;
  * holding to the close after a 13:00 entry: -21%.
* **What decides the outcome is not knowable at the alert.** It is whether SPY made a big move that day in the
  option's direction.
  * Right about the day's direction: +60% per alert held to the close (t 2.5).
  * Wrong: -45% (t -11).
  * Days when SPY moved more than 1% returned +106%. Days under 0.5% (60% of alerts) returned -25%.
* **His direction calls are close to a coin flip.** He was on the right side of the day 53% of the time (57% in
  the last two months).
* So the winners cannot be recreated as picks. They are cheap 0DTE index options bought on the days that turned
  into big trend days. Our day-type study ([`day_type_2026-12-08`](../day_type_2026-12-08/README.md)) found that
  morning data partly forecasts how big the day's move will be, but not its direction (trend-vs-chop AUC ~0.51).
* **Next testable variant, from that study's open list:** compare our rest-of-day move forecast with the 0DTE
  at-the-money straddle price at the same clock, and buy the straddle only when our forecast exceeds what the
  market charges. This is the direction-neutral version of "be long options on big days". SPY OPRA bars from
  2024-02 give about 600 sessions outside the sealed window. The FOMC-only version was already priced fairly
  (2026-12-10).

## Settlement correction (new)

The frozen R2 rule exits a held trade at the contract's *last trade print* on the final day. On thin single-stock
options that print can be stale or late.
* KR 71P (Dec 4) last printed at 14:36 for $1.08. KR closed at $70.30, so the put was worth $0.70: +846%, not
  +1,359%.
* MU 800C (Dec 16) printed $7.10 at 16:10, after the options close. MU settled at $801.79, so the call was worth
  $1.79: -32%, not +171%.

`scripts/telegram/settle_expiry.py` re-values every follow-all trade that ends on its expiry day: 373 stock and
ETF options on the VIP clock, 415 on the free-channel clock. The new value is intrinsic value at the
underlying's official close (Alpaca SIP daily bar, unadjusted). For 92% of these trades settlement is below the
last print, and the average held trade goes from -39% to -47%. The frozen rule favoured the callers, as the
12-02 writeup expected.
* Index options (SPXW, NDXP, XSP; 42 trades) keep their last print. Alpaca has no index bars, but those
  contracts trade until 16:15 and are liquid.
* The random-entry control was not re-valued. The "excess" figures use the frozen rule.

## Checks

* **Option prices track value** (AGENTS.md derivative-vs-underlying check). 40 random December contracts:
  1-minute option returns move with the underlying in the right direction in 40/40, median signed correlation
  +0.53 (12-02: 59/59, +0.55).
* **The five biggest December winners are real.** NVDA 128C, SPXW 7270C, SPY 705P, SPY 715P and QQQ 641P exit
  within a few cents of intrinsic value at the underlying's price. KR and MU are corrected by settlement above.
* **Extraction audit** (frozen rules, random December sample, seed 4243). Entries: 29/30 correct. One "Just sold
  some puts on AMD" post (a short sale) is scored as a long; it is the only such post in the whole history.
  Closes: 10/12. Two OCR-truncated bot closes ("…12/07\n$4.10) | Gain: -14.6%") read the entry price as the
  close price. This affects only the stated-close-price check, not any P&L, because exits are timed by the
  post. Claims: 12/12 parsed as written. Recall: 24 of 547 new contract-bearing posts were not parsed. All 24
  are entries with no price ("Entering NDX 26800c on reclaim"), which the rules exclude by design.
* **Tests:** `scripts/telegram/tests` 17 pass (2 new for the settlement re-valuation).

## Limitations

* Trade prints, not quotes. Conservative fills (bar high on buys, low on sells) only proxy the spread.
* December is 12 trading days with one large swing in the market. Its results are dominated by five
  lottery-priced trades.
* 30 contracts still listed are excluded: mostly January expiries, mostly hand-typed swing alerts (">5 days to
  expiry" lost -33% per trade over the full period). Leaving them out flatters December slightly.
* Settlement uses the 16:00 official close. Some single-stock options can still be exercised on after-hours
  moves, which is not modeled.
* Selection: the free channel shows only part of the VIP feed, and 180 free-channel posts are deleted. Images
  (735+) were not read.

## Next steps (Optional / Outside Roadmap)

* Nothing to do for the user's decision: following the free channel lost money over the whole record, and the
  one good month has a negative typical trade.
* If the user wants to keep watching, re-run this exact pipeline monthly. It is incremental: fetch, extract,
  fetch bars (unexpired keys retry), score, settle, then `headline.py`. Report the forward period (from Dec 3)
  separately. The bot-ledger idea needs about 15 months of data before it can say "works" or "doesn't work".

## Sources

* Telegram, [Telegram API (MTProto) documentation](https://core.telegram.org/api), accessed 2026-12-19: user
  API used to read the content-protected channel.
* Telethon project, [Telethon documentation](https://docs.telethon.dev/), v1.46.0, accessed 2026-12-19.
* Alpaca, [Historical option data](https://docs.alpaca.markets/us/docs/historical-option-data), accessed
  2026-12-19: 1-minute OPRA option trade bars (expired contracts only; listed contracts return HTTP 403).
* Alpaca, [Historical stock data](https://docs.alpaca.markets/docs/historical-stock-data-1), accessed 2026-12-19:
  SIP 1-minute bars (underlying sanity check) and SIP daily bars, unadjusted (settlement closes).
* PrimeOption Trade / Free Trades Telegram channel, `t.me/primeoptionfreetrading`, messages 2026-08-14 to
  2026-12-18, snapshot `messages_20261219T073133Z.jsonl` (primary data, personal research; kept local).
