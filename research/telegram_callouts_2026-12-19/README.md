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
