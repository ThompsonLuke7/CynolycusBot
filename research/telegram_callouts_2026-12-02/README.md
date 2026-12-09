# PrimeOption Telegram callout verification (2026-12-02)

**Question.** Are the option callouts posted by "PrimeOption Trade" profitable? The user was removed from the VIP
channel, so the evidence is the free channel (`t.me/primeoptionfreetrading`), which mostly forwards VIP posts.

**Answer (retrospective, all trades Aug 14 to Dec 2, 2026; gross of commissions).** No. The channel's own posts
claim an 88% win rate and +44% per closed trade. Repricing the same trades with real 1-minute option prints gives:

* **Free-channel member** (acting when the post appeared in the free channel), following every alert:
  **-15.4% per trade** (VWAP fills) / -26.2% (conservative fills), 34% winners, t = -4.9 over 76 trading days,
  day-bootstrap 95% CI -23% to -7%. This is a measurable loss.
* **VIP member** (acting at the original VIP post time), following every alert: **-7.6% per trade** / -19.1%,
  40% winners, CI -16% to +2%. Not profitable after any realistic spread.
* **Timing skill.** Entering at the alert beats a random minute in the same contract on the same day by
  +3.4pp at VIP time (t = 1.2, MDE 5.7pp) and -0.7pp at free-channel time (t = -1.0, MDE 5.8pp). There is no
  detectable timing edge. An edge smaller than ~6pp per trade is not measurable here.
* **Their own trades, mirrored.** On the 391 trades where they posted closes, the posts claim +32% average and
  88% winners. A follower selling when they posted gets +14.4% (VWAP) / **-1.2% (conservative)** with 56% winners.
  From the free channel the same mirror gives +4.1% / -10.6%, 46% winners.

Why the gap? Four mechanisms, each measured below:
1. **Silent losers.** 41% of alerts never get a close or a result post. Held to expiry, those average -51%
   (median -97%, 11% winners).
2. **Back-dated entries.** One in three stated entry prices (296 of 903) printed only *before* the alert was
   posted. A reader could not buy there; on those trades the next-minute fill was a median 16% above the stated
   price.
3. **Peak-price results.** 81% of the brag prices ("$0.45 ➡️ $2.90, 545%") really did print, but they are
   highs posted after the fact, not exits anyone could time.
4. **Inflated exits.** 11% of the stated close prices sit above every print within ±5 minutes of the close post.

## Data

* **Messages.** All 4,912 messages in the free channel (ids 1-5,067, 2026-08-14 to 2026-12-02), fetched
  2026-12-03 01:12 UTC through the Telegram user API with Telethon 1.46.0, read-only
  (`scripts/telegram/fetch_channel.py`). The channel has content protection, so the public web preview and
  embeds hide all text; only a logged-in account can read it. Raw snapshot and 735 images are kept locally and
  gitignored.
  * 3,015 messages are forwards from the VIP channel (id 4473103810). Forward headers carry the VIP post time
    and the VIP message number. The free channel shows 2,984 of the 5,052 VIP message numbers in its range (59%).
  * 155 free-channel message ids are missing (deleted posts; content unknown).
  * Forwarded posts can arrive late. For entries, 30% arrived more than 5 minutes after the VIP post and 11%
    more than an hour after. Opens and closes are often forwarded together, after the trade was over.
  * The trade posts look like OCR transcriptions of screenshots ("NDXP 2830OC" for 28300C, "otal Protit: 5+8790").
* **Prices.** Alpaca `/v1beta1/options/bars`, 1-minute OPRA *trade* bars, for every resolved contract from the
  alert day to min(expiry, +15 trading days). Index options (SPXW, NDXP, XSP) are included. 895 contract files,
  53 MB.
  * Alpaca refuses contracts that have not expired yet (HTTP 403 "OPRA agreement is not signed"). The 83
    affected contract keys, all December expiries, are excluded.
  * 10 further keys never printed.
  * 1,057 of 1,150 contract keys resolved (92%).
* **Sanity check (AGENTS.md: derivative vs underlying).** For 59 random contracts, the 1-minute option return
  correlates with the underlying's return in the right direction in 59/59 cases: median signed correlation +0.55,
  p10 +0.25, +0.59 for contracts with more than 300 bars. Index options use SPY/QQQ as the underlying; underlying
  prices are Alpaca SIP 1-minute bars. A value of ~0.5 at one-minute resolution is what bid/ask bounce in trade
  prints allows. Nothing resembles the +0.09 of the retracted options study, so the prints track value.

## Method

1. **Extraction** (`scripts/telegram/extract_callouts.py`, schema `telegram_callouts_rules_v1`; regex rules, no LLM).
   * Entry formats: the copy-trading bot format ("Opened 100 SPXW 7740C 09/23 @ $5.15"), "BTO …", one-line
     alerts ("SPY 771 CALL @.44 0DTE") and block alerts ("$ULS / 16 OCT 26 $70 CALL / $1.05").
   * Closes: "Closed / Partially Closed … (Entry: $x) | Gain: y%", "SOLD … @ x".
   * Claims: "✅ SPY 778c +23%", "$1.40 on DOX here! 16% return", "a ➡️ b N% GAINER", "40% LOSS ❌".
   * Exclusions: third-party flow alerts, watchlist and "looking at" posts, multi-contract recaps.
   * OCR fix: a capital O between strike digits and C/P is read as 0, then checked against listed contracts.
   * Output: 2,144 records (1,106 entries, 660 closes, 378 claims).
   * **Audit** (frozen rules, seed 4242): entries 40/40 correct (contract, expiry, price), closes 15/15, claims
     12/15. Claim errors inflate claimed %, so claim medians are used.
   * Recall: about 30 contract-bearing posts with a price were not parsed, out of ~1,100 entries.
2. **Ideas** (`scripts/telegram/score_callouts.py`).
   * One idea per contract from its first entry. Re-posts and adds fold into it, and closes attach until a full
     close.
   * Contract-bearing claims attach to the open idea. Ticker-only claims attach to the latest idea on that root
     within 7 days.
   * Result: 903 ideas, of which 371 are bot format and 532 hand-typed.
3. **Checks on their prices.** Did the stated entry print within ±5 min of the post? Did it print from the post
   minute to +2 min ("actionable": what a reader could get)? Same ±5 min check for each stated close. Was each
   claimed peak printed between the alert and the claim?
4. **Follower P&L.** Same contract, gross of commissions, equal premium per idea.
   * **Fill**: the first 1-minute bar after the post minute, priced at its VWAP ("mid") or at its high for buys
     and low for sells ("conservative", a proxy for crossing the spread). Median fill 0.5 min after the post.
   * **R1**: sell at each of their posted closes.
   * **R3**: sell at their first close *or* result claim.
   * **R2**: hold to expiry, or 15 trading days.
   * **R4 follow-all** (headline): R3 where they posted something, else R2. R1 and R3 alone cover only the trades
     the channel chose to report.
5. **Control.** Same contract and day, entries at every minute with a print from 09:35 to 15:45 ET, held to the
   same exit (R2/R4) or for the same duration (R1/R3). Excess = follower minus mean control.
   * Significance is a t-statistic on per-day means (ideas on one day are not independent). MDE = 2.8 x SE
     (80% power, 5% two-sided).
   * Rules were fixed before aggregates were computed. The "actionable" check and R3 were added after one trade
     was inspected in a code smoke run, before any aggregate. R4 combines R3 and R2 and was added after the R3
     survivorship problem was noticed in the first table. It is the only rule that does not let the channel pick
     its own sample.
   * Two clocks: `run_01` (VIP post time) and `run_02_seen` (free-channel repost time).

## Results (`run_01`, VIP clock unless stated)

| | n | their claim | follower mean (VWAP / conservative) | median | winners | excess vs random entry (t, MDE) |
|---|---|---|---|---|---|---|
| R1 mirror their closes | 393 | +32% / 88% win (n=391) | +14.3% / -1.3% | +6.1% | 56% | +6.6pp (2.7, 9.2pp) |
| R3 first close/claim | 522 | | +19.5% / +3.4% | +7.2% | 61% | +10.2pp (4.6, 6.6pp) |
| R2 hold to expiry | 898 | | -11.6% / -21.0% | -97% | 18% | +1.7pp (-1.3, 16pp) |
| **R4 follow-all** | **898** | | **-7.6% / -19.1%** | -13% | 40% | +3.4pp (1.2, 5.7pp) |
| **R4, free-channel clock** | **903** | | **-15.4% / -26.2%** | -13% | 34% | -0.7pp (-1.0, 5.8pp) |

The positive R1/R3 excess does not survive the unselected sample. R1 and R3 exist only when the channel posts a
close or a brag, and brags are posted after a price spike. R4 adds back the silent 41%, and the excess falls to
+3.4pp (t 1.2).

R4 robustness (VIP clock):
* Winsorized at 1/99%: -10.7%.
* Without the five best trades (+1,451%, +1,198%, +832%, +824%, +759%; all lottery-priced, four held to expiry):
  -13.4%.
* By month: +0.2%, -12.7%, +0.2%, -11.1% for Aug, Sep, Oct and Nov. Conservative fills are negative in every
  month.

| R4 by segment (VIP clock) | n | VWAP / conservative | excess (t) | free-channel clock |
|---|---|---|---|---|
| bot-format copy-trading ledger | 368 | +1.6% / -11.7% | +4.5pp (2.3) | -11.2% / -23.4% |
| hand-typed alerts | 530 | -14.1% / -24.3% | +2.7pp (-0.7) | -18.5% / -28.2% |
| index/ETF options | 361 | +4.1% / -10.2% | +10.6pp (2.2) | |
| single-stock options | 537 | -15.5% / -25.1% | -1.7pp (-0.5) | |
| 0DTE | 476 | +1.9% / -13.6% | +5.8pp (1.2) | |
| >5 days to expiry | 121 | -28.9% / -35.4% | -2.0pp (-1.1) | |

The two segment t-stats above 2 (bot ledger, index options) come from about 20 segment x rule cuts. Neither
survives a multiple-testing correction, and neither is profitable at conservative fills. Full tables:
`run_01/summary_table.md` and `run_02_seen/summary_table.md`. Per-trade ledger: `run_01/callout_ledger.csv` (local).

## Limitations

* **Trade prints are not quotes.** Historical option bid/ask is not available here. "Conservative" (bar
  high/low) only proxies the spread; true fills on thin contracts would be worse.
* 18% of hold-to-expiry exits use a last print before 15:30 ET on the final day. For contracts that expired
  out of the money this flatters the callers (true value 0).
* Position sizes and their "Total Profit" dollar claims ($2.08M across 431 lines) cannot be checked without
  account statements. Results are per idea with equal premium.
* **Selection.** The sample is what the free channel chose to forward: 59% of VIP message ids, plus 155 deleted
  free-channel posts. If the free channel is a curated showcase, the full VIP record is unlikely to be better,
  but that cannot be verified.
* The 735 images (P&L screenshots, charts) were not read. Any callouts that appear only in images are missing.
* 83 December-expiry contract keys are excluded until they expire.

## Next steps (Optional / Outside Roadmap)

* Re-run after the December contracts expire (`fetch_option_bars.py` resumes; then `score_callouts.py` and
  `summarize_callouts.py`). That adds the excluded ideas without changing any rule.
* The one variant that could still hold an edge: bot-format ledger trades at VIP timing (+4.5pp excess, t 2.3,
  not multiplicity-robust). To test it, pre-register "bot-format, VIP clock, R4 excess > 0" and score it on new
  trades from 2026-12-03 onward. Free-channel members never get VIP timing, though, and at the free-channel
  clock that segment loses -11% per trade. So for this user the hypothesis class is effectively exhausted.

## Sources

* Telegram, [Telegram API (MTProto) documentation](https://core.telegram.org/api), accessed 2026-12-02: user API
  used to read the channel history.
* Telethon project, [Telethon documentation](https://docs.telethon.dev/), v1.46.0, accessed 2026-12-02: Python
  MTProto client.
* Alpaca, [Historical option data](https://docs.alpaca.markets/us/docs/historical-option-data), accessed 2026-12-02:
  1-minute OPRA option trade bars (expired contracts only, as observed: listed contracts return HTTP 403).
* Alpaca, [Historical stock data](https://docs.alpaca.markets/docs/historical-stock-data-1), accessed 2026-12-02:
  SIP 1-minute bars for the underlying sanity check.
* PrimeOption Trade / Free Trades Telegram channel, `t.me/primeoptionfreetrading`, messages 2026-08-14 to
  2026-12-02 (primary data, collected for personal research).
