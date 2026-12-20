# Swing Watchlist rules: does the daily Top 10 beat similar stocks?

December 18, 2026 · [Pre-registration](PREREGISTRATION.md) · [Script](check.py) · [Full numbers](results.json) · [Page](../../UI/README.md#swing-watchlist-port-8782)

> **Update, same afternoon: read the [addendum](#addendum-100-stock-pool-and-one-feed-liquidity) first.** The
> original run ranked liquidity on volume that mixes two data feeds across names before June 2026. With that
> fixed, the Top 10 is **flat against its control, not negative** (0.00% on the page's new 100-stock pool, +0.11%
> on the original 1,000-name pool). The verdict is the same, though: **Doesn't work as a stock picker.** The
> sections below are the original run, kept as it was.

## Verdict

**Doesn't work as a stock picker.** From July 2021 to September 2026, the Top 10 underperformed same-volatility
names by **-0.20% per 10-session trade** (95% range -0.44% to +0.03%, t = -1.7). The 95% range rules out
the +0.5% per trade a useful swing edge would need. The test could have seen anything bigger than about 0.34%.
It finished below its control in all five full years (2021-2025). The only positive period was January-September
2026: +0.43%, too noisy to count (t = 0.9).

**One lead, can't tell yet: pivots while SPY is below its 50-day EMA.** Those picks beat their control by
**+0.43% per trade** (95% range -0.12% to +0.99%, 1,601 picks over 359 sessions). It is one of eight splits
looked at, so a result this size could be luck. If the edge is real at this size, telling for sure would take
about 240 more weak-market sessions. SPY sits below its EMA50 on about 29% of sessions, so that is roughly 3 years. The sealed Oct-Nov 2026 window was a weak
market and is the faster check once it opens (about mid-2027).

**What the page is good for.** It reliably finds the setups described: on Nov 25, 2026 it lists **MU at #7**,
a pivot trigger with a stop at 531.18 and a first target at 737.82 (EMA20, with the EMA200 at 762.01). It also
keeps notes and watches them. As a class, though, these setups do not pick stocks that do better than other
stocks of the same volatility. Any edge has to come from the user's judgment of narrative and macro.
The page now logs the user's notes and its own completed-session lists, so that judgment can be measured.

## What was tested

The exact page code (`core/swing_watchlist`, rules `swing-watch@1`) was replayed on every session. Two spot
checks (2024-08-07, 2026-09-30) produced Top-10 lists **identical** to the page's own scan of the same bars.

- **Pool:** each session's 1,000 most-traded names (prior 20-session dollar volume, close >= $5, >= 221 sessions
  of history). Names with a split-like jump in the last 250 sessions are skipped. Files: all 4,357 in the shared
  daily cache.
- **Sessions:** 1,296. The window is 2021-07-01 to 2026-09-30, minus 22 sessions whose volume baseline straddles
  the IEX->SIP switch. The sealed Oct-Nov 2026 window was not touched.
- **Trade:** buy the next session's open and sell the close of the 10th session. That is 12,955 picks.
  Three forward windows that contained a share-count jump were dropped.
- **Control:** the same session's pool names in the same ATR-to-price decile. This removes the
  "volatile stocks moved more" effect that faked top-k edges before.

## Results (10-session hold, excess return over the matched control, per pick)

| Group | Picks | Mean | t | 95% range |
|---|---:|---:|---:|---|
| **Top 10 (primary)** | 12,955 | **-0.20%** | -1.69 | -0.44% to +0.03% |
| Top 10, 5-session hold | 12,957 | -0.18% | -2.45 | -0.32% to -0.04% |
| Top 10 vs the whole pool (no volatility match) | 12,955 | -0.24% | -1.70 | -0.51% to +0.04% |
| Every live setup, not only the Top 10 | 157,776 | -0.09% | -1.26 | -0.22% to +0.05% |
| Pivots in the Top 10 | 3,612 | -0.02% | -0.11 | -0.41% to +0.36% |
| Continuations in the Top 10 | 9,343 | -0.25% | -1.61 | -0.56% to +0.06% |
| of which pullbacks / breakouts | 7,683 / 1,660 | -0.24% / -0.36% | -1.39 / -1.42 | |
| Trigger day / confirmed follow-through | 8,874 / 4,081 | -0.19% / -0.39% | -1.38 / -2.15 | |
| SPY above / below its EMA50 | 9,157 / 3,798 | -0.28% / -0.03% | -1.94 / -0.13 | |
| Pivots, SPY below EMA50 | 1,601 | **+0.43%** | 1.55 | -0.12% to +0.99% |
| Pivots, SPY above EMA50 | 2,011 | -0.24% | -1.00 | |
| Continuations, SPY above EMA50 | 7,146 | -0.34% | -1.98 | -0.68% to -0.00% |

By year (Top 10): 2021 (Jul-Dec) -0.62%, 2022 -0.23%, 2023 -0.42%, 2024 -0.13%, 2025 -0.23%, 2026 (Jan-Sep) +0.43%.

**The score does not help.** On the same days, the Top 10 did 0.13% worse than live setups ranked 11 and below
(t = -1.3). The raw 10-session return of a Top-10 pick averaged -0.08%, with 50.3% of picks up.

**The plan, traded literally** (next open, stop vs first target on daily bars, stop first when both print the same
day, else exit after 10 sessions): 43% stopped, 23% reached the first target, 32% timed out, 2% gapped through the
stop. That averages **-0.02R per trade before costs** (pivots +0.08R, continuations -0.06R).

Exploratory, not a finding: pivots among the 5% most-traded names averaged +0.19% (894 picks) vs -0.03% for the rest.

Per-session means use Newey-West errors with 10 lags, because 10-session holds overlap.

## Limits

- Fills at the open with no spread or slippage. On these liquid names that costs about 5-10 bp a side, which would
  make the results slightly worse.
- The cache is survivor-shaped (dead companies are mostly missing) and mostly unadjusted. Split-like jumps are
  screened, but the flag cannot catch adjusted files. Comparing picks with same-session peers limits the survivor
  bias, but does not remove it.
- Volume before 2026-06-03 is IEX-only, so liquidity is used as a rank, never an absolute level.
- The live page holds the 1,500 most liquid names in today's universe file, while this check used every cached
  file. Their Top 10s can differ on days when a name outside today's list ranked.
- **Found later the same day:** before 2026-06-03 the cache's volume is not uniformly IEX. 355 of the 1,498 loaded
  names carry SIP volume all along, so the per-session liquidity rank mixed feeds. See the addendum.

## Next

1. **Forward test of the lead:** pivots only, SPY below its EMA50, same control, scored from the page's own
   completed-session record (`Data/research/swing_watchlist/scans/`) and from the sealed window when it opens.
   Registered here before any forward data exists. *Addendum:* on clean liquidity the weak-market effect sits in
   the whole Top 10, not only pivots, and differs by pool size. The forward test therefore scores the page's own
   list as logged: the 100-stock Top 10, `liquid` rows only, SPY below its EMA50, pivots reported separately.
2. **The user's judgment:** score watch notes that turned ready (`Data/personal/swing_watch/events.jsonl`) against the
   same control after a few months (about 100 ready notes). That tells whether narrative and macro choice adds what
   the rules alone do not.
3. No rule or weight changes from these results: that would be fitting the rules to this history.
4. **Moving alerts** (`watch-move@1`, added the same day, hand-set): once about 100 `alert` events exist, score the
   price at the alert against the next 1, 5 and 10 sessions. Use the same-volatility control, and compare with the
   same watched names on days they did not alert.

## Addendum: 100-stock pool and one-feed liquidity

Run the same afternoon. Design written down first ([pre-registration addendum](PREREGISTRATION.md#addendum-2026-12-18-afternoon-written-before-these-runs)).
Results: [100-stock pool](results_pool100_sip.json) · [1,000-name pool, corrected](results_pool1000_sip.json).

**What changed.**
- **The user's request:** the page now ranks only the 100 most-traded stocks each day, plus any names in the
  user's watch notes.
- **The data fix:** a cross-sectional check showed that before the June 2026 feed switch, about a quarter of the
  cache's files carry full-market (SIP) volume, while the rest carry IEX volume, 15-40x smaller. Ranking on that
  put AZN, PBR and W above AAPL in 2024.
  - Liquidity now comes from the SIP research daily cache before the switch. It is used per name only where both
    sources agree after the switch: 1,493 of the 1,495 loaded names match at a ratio of 1.000.
  - A name whose two sources disagree is not ranked at all. That covers 282 cache files that still carry IEX-sized
    volume after the switch, among them FICO, FIX, BYND, VOO and SOXX.
- **Funds left out:** ETFs and other funds are left out of the pool.

Everything else is unchanged. The setups use each name's volume against its own history, so they are untouched.
On 2024-08-07, 2025-04-08 and 2026-09-30, the page's own scan of the 600 loaded names gives the **same** Top 10
as this check.

### Verdict

**Doesn't work as a stock picker, but it is flat, not negative.** On the page's 100-stock pool, the Top 10 matched
same-volatility stocks: **0.00% per 10-session trade** (95% range -0.25% to +0.24%, 10,596 picks over 1,283
sessions). The test could have seen an effect of about 0.35% or more. The 95% range rules out the +0.5% a useful
swing edge would need. Ranking by score still does not help: the Top 10 did 0.09% worse than live setups ranked
lower on the same days (t = -0.5).

The original run's -0.20% was partly the data problem. On the same 1,000-name pool with clean liquidity, the
Top 10 is **+0.11%** (95% range -0.16% to +0.39%). That is still short of +0.5%.

**Weak markets: can't tell yet.** With SPY below its 50-day EMA, the setups beat their control on both pools.
The size is not stable:

| SPY below its EMA50 | 100-stock pool | 1,000-name pool (corrected) |
|---|---|---|
| Whole Top 10 | +0.27% (t = 1.4, 2,880 picks) | +0.52% (t = 2.4, 95% range +0.09% to +0.95%) |
| Pivots | +0.12% (t = 0.5) | +0.62% (t = 2.5) |
| Continuations | +0.43% (t = 1.5) | +0.49% (t = 1.5) |

These are secondary splits, picked out of several, and the two pools disagree on which setup carries the effect.
At the 100-stock size (+0.27%), telling for sure would take about 370 more weak-market sessions, roughly 5 years
at the historical rate. The sealed Oct-Nov 2026 window, a weak market, adds about 40 when it opens.

### Results, 100-stock pool (10-session hold, excess over same-session same-volatility pool names)

| Group | Picks | Mean | t | 95% range |
|---|---:|---:|---:|---|
| **Top 10 (primary)** | 10,596 | **0.00%** | -0.03 | -0.25% to +0.24% |
| Top 10, 5-session hold | 10,596 | -0.09% | -1.10 | -0.25% to +0.07% |
| Pivots / continuations | 2,855 / 7,741 | -0.10% / +0.06% | -0.47 / +0.36 | |
| Pullbacks / breakouts | 7,159 / 582 | +0.11% / -0.77% | +0.67 / -1.84 | |
| SPY above / below its EMA50 | 7,716 / 2,880 | -0.11% / +0.27% | -0.76 / +1.39 | |

By year: 2021 (Jul-Dec) -0.04%, 2022 +0.32%, 2023 -0.61% (t = -2.3), 2024 -0.06%, 2025 +0.19%, 2026 (Jan-Sep)
+0.24%.

The raw 10-session return of a pick was +0.40% (51.6% up), which is the market's drift, not an edge.

The plan traded literally: 37.5% reached the first target, 37.3% were stopped, 23.9% timed out and 1.3% gapped
through the stop. That averages **+0.02R per trade before costs** (pivots +0.06R).

### What this means for the page

The page is a way to cut the market down to a short list and keep track of setups. It is not a source of edge
by itself. The user's own notes, and the alerts on them, are logged so that their judgment can be scored
separately (Next, item 2). The new moving alert (`watch-move@1`: a climb on volume or news) uses hand-set
thresholds and has not been tested. Every alert is logged with its price so that it can be.

## Sources

No external papers or articles were used. Data:

- Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars), undated documentation. Daily
  bars in the shared cache (`Data/shared/bars/1d`; volume IEX before 2026-06-03 for most files, SIP for about a quarter
  of them, SIP after). Local cache only, no new pulls.
- Alpaca SIP daily bars, split- and dividend-adjusted, in the local research caches `Data/research/bars_1d_sip_adj`,
  `_pit` and `_extra` (fetched 2026-09-25 by `scripts/research_data/fetch_research_bars_1d.py`; same documentation
  as above). Used for pre-switch liquidity in the addendum only. No new pulls.
- Point-in-time symbol table `Data/research/pit_universe/symbols.parquet` (fund/stock identity from Tiingo, Alpaca
  asset names and curated lists; built by `scripts/research_data/build_pit_universe.py`). Used to leave funds out.
- The intraday news ledger `signals/news/data/processed/live_catalyst_records.parquet` (Alpaca news, Google News RSS,
  Yahoo, written by `scripts/intraday_catalyst_poll.py`). Used by the page's moving alert only, not in this check.
- Charles Schwab Trader API streaming (LEVELONE_EQUITIES) minute bars from the local collector, used by the page
  for today's forming bar only (not in this check). See the [live feed study](../live_feed_sip_vs_schwab_2026-12-14/README.md#sources).
- Yahoo Finance earnings calendar (`signals/events/yahoo_earnings.py`), shown on the page as context only (not in this check).
