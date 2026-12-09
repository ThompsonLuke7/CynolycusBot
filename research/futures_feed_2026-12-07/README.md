# Futures feed: what Schwab and Alpaca give, and the futures recorder (2026-12-07)

Question (user, 2026-12-07): record futures (ES, NQ and other markets that add breadth and context) from Schwab and/or
Alpaca, including the order book if either offers it. The alternative is buying depth from Databento.

## 1. Answer: no free futures order book

| Source | Futures? | Order book (depth) | Time and sales | What it does give |
|---|---|---|---|---|
| Alpaca | **No CME futures.** The Market Data API covers stocks, options, crypto and crypto perpetuals [1][2] | no | no | nothing for futures |
| Schwab streamer | yes, real-time (`delayed: false` on every symbol) | **no.** `FUTURES_BOOK` refused, code 11 "Service not available or temporary down" | **no.** `TIMESALE_FUTURES` refused, same code 11 | `LEVELONE_FUTURES` (best bid/ask + sizes, last price/size, cumulative volume, open interest, settlement, active contract), `CHART_FUTURES` (1-minute bars) |
| Schwab REST | yes | no | no | quotes; **1-minute bars, latest ~40,000 bars or ~48 days** (about 6 weeks); daily bars back to 2000 |

- The refusals come from the live probe `01_stream_probe.py` on our account, 2026-12-07 01:52 ET. TD Ameritrade's old
  streamer documented `FUTURES_BOOK` and `TIMESALE_FUTURES`. Schwab's streamer guide lists only `NYSE_BOOK`, `NASDAQ_BOOK`
  and `OPTIONS_BOOK` as book services [3][4]. The code 11 refusal matches that, so the services are gone, not
  temporarily down.
- Schwab's equity "book" is not depth either. It shows one best quote per venue (measured 2026-12-03,
  `research/order_flow_2026-12-02`).
- Schwab's Level 1 is conflated to about one snapshot a second. On 2026-12-04 the ES snapshot carried a new last trade
  in 14,860 of the 23,106 regular-session seconds. That is enough for a rough signed-volume estimate (tick rule on
  `TOTAL_VOLUME` changes). It is not a tape, and it cannot show resting liquidity ("walls").

**So:** neither Schwab nor Alpaca sells depth for futures; no recorder on our current feeds can capture it, and no
broker feed gives *historical* depth. For history, Databento (or another licensed vendor) is still the only route.
For live depth from now on, the cheapest routes found (vendor pages; prices not re-checked with the vendors;
non-professional CME rates need a funded futures account):

| Route | CME depth, per month | API | Notes |
|---|---|---|---|
| TradeStation futures account | "Real-time Globex and E-mini data including market depth" free for non-professional futures account holders [5] | WebAPI v3 market-depth streams (quotes, aggregated levels) [6] | Check the entitlement on a real account before relying on it |
| Rithmic through a futures broker (e.g. AMP) | $17 depth + $25 Rithmic user ID + $100 Rithmic API [7] | R|Protocol (full order book) | About $142 a month |
| Other brokers | Ironbeam $15.50, StoneX $13.00, Sierra Chart $11.50 [8][9][10] | varies | CME's own non-professional depth fee is cited as $12.10 per exchange [11] (third-party citation) |

Nothing was bought; this table is input for the user's decision.

## 2. What is now recorded (all free, Schwab only)

**Live, in the existing book recorder** (`scripts/stream_recorder/schwab_book_recorder.py`). Schwab allows one stream
per account, and a second login closes the first (measured 2026-12-05), so the futures recorder runs on the same
connection instead of as a separate process. Output goes to `Data/stream_recordings/schwab/{ET date}/`:

- `LEVELONE_FUTURES.jsonl`: 27 roots plus the explicit front and next /ES and /NQ contracts (resolved at each daily
  login, so the roll and calendar spread are recorded whatever contract Schwab's root points to):
  - equity index: /ES /NQ /RTY /YM, plus micros /MES /MNQ (micro share of volume as a retail-participation gauge)
  - rates: /ZT /ZF /ZN /ZB /UB and /SR3 (policy-rate path)
  - FX: /6E /6J /6B /6C (about 92% of the dollar index weight) and /6A (risk appetite)
  - energy: /CL /NG /RB /HO
  - metals: /GC /SI /HG /PL
  - crypto: /BTC /ETH
- `LEVELONE_EQUITIES.jsonl` also carries index symbols: $SPX $NDX $RUT $DJI, the VIX term structure ($VIX9D $VIX $VIX3M
  $VVIX), and NYSE/Nasdaq internals ($TICK $TICKQ $ADD $TRIN $TRINQ $VOLD $UVOL $DVOL). These are the real
  intraday breadth gauges.
- Health: `Data/runtime/schwab_stream_recorder_status.json` lists `symbols_last_seen` / `symbols_never_seen`.

Schwab refused (`/quotes` invalidSymbols): /DX (ICE dollar index), /VX and /VXM (CFE VIX futures, including the
explicit months), $ADDQ and $VOLDQ. The VIX term structure comes from the VIX indices instead.

**Nightly bar archive** (`scripts/stream_recorder/futures_bars.py`, nightly step 9c): one-minute bars for the 27 roots
and 16 indices are archived to `Data/stream_recordings/schwab_bars_1m/{futures|indices}/{NAME}/{ET date}.parquet`. Each
file is written once and never overwritten. Schwab keeps only the latest ~40,000 minute bars or ~48 days, whichever is
shorter (about 29 Globex days for liquid contracts), so this archive is the permanent copy and must run at least every
four weeks. It also fills gaps in the stream recording at bar level, for outages shorter than about four weeks.
`--daily` writes an as-of snapshot of daily bars since 2000 to `Data/stream_recordings/schwab_bars_1d/{fetch date}/`.

## 3. Traps (verified 2026-12-07)

- **Price history follows the active contract only.** Asking for /ESH27 history returns /ESZ26's bars under the
  /ESH27 label (identical closes and volumes at 2026-12-04 15:00 ET, while the live quotes were 7,278 vs 7,346).
  Archive roots only; deferred months exist only in the live Level-1 recording.
- A root's history is a front-month series rolled by Schwab's own (unknown) rule, unadjusted. `contract_at_fetch` is
  the contract the root pointed to when the bars were fetched. For the first backfill (bars from before a roll,
  e.g. /ZN, which rolled to H27 in late November) it can name the wrong month. A level gap at a roll is not a market move.
- One minute-history response is silently capped at 40,000 candles. The archive pages in 10-day windows and refuses a
  capped response.
- Minute bars are keyed by the **ET calendar date** of the bar start. A futures Sunday holds 18:00-24:00 ET. Regroup to
  the CME trade date (18:00-17:00) in research.
- The REST quote endpoint keys a root request by the active contract (`/ES` comes back as `/ESZ26`).
- `$TICKQ` and `$TRINQ` stream live but Schwab has no price history for them at all (minute or daily). They are left out of
  the archive (`NO_HISTORY`); only the live recording keeps them.
- A futures daily bar is labeled with its session date and starts forming at 17:00 CT the evening before. The daily
  snapshot keeps only days before the fetch date (Chicago time).

## 4. Validation

- Tests: `scripts/stream_recorder/tests/` (24 pass). Covered: contract-month logic, micro/mini disambiguation,
  universe excludes refused symbols, per-symbol health, archive paging/cap refusal/finished-day rule/no overwrite/resume,
  empty history (no-history symbol fails, weekend window does not), forming daily bar dropped.
- Live: recorder restarted 2026-12-07 01:53 ET (01:51:48-01:53:42 gap in the overnight session, about 2 minutes; the bar archive covers it). It subscribed 31 futures,
  16 indices and 2,836 option contracts with no errors; all 47 futures and index symbols updated within the first minute.
- Backfill: see section 5.

## 5. First backfill (2026-12-07 01:54-02:09 ET)

- Minute bars: 41 symbols, 1,447 day files, 36 MB. Liquid futures (ES NQ RTY YM MES MNQ 6E 6A CL GC SI) start
  2026-10-27: their history began at 2026-10-26 18:12 ET (40,000-bar limit), and that cut day was dropped. Thinner
  contracts (/ZT /ZB /UB /SR3 /6B /6C /RB /HO /PL /BTC /ETH) and every index start 2026-10-22 (48-day limit; the first,
  possibly cut, day was dropped). The last day is Sunday 2026-12-06 for futures and Friday 2026-12-04 for the indices.
- Checks: /ES 2026-12-04 has 1,020 bars (00:00-16:59 ET) and Sunday 2026-12-06 has 360 (18:00-23:59); $TICK
  2026-12-04 has 391 bars from 09:30 to 16:00 with a range of -1,015 to +840. Bar timestamps are bar **starts**. The close of
  each ES bar (10:00-15:00 ET, 300 bars) matched the last trade the live recorder saw in that minute in 45% of bars
  exactly and 83% within one tick. Under the bar-end reading it was 4% and 13%. The gap from 100% is the stream's
  one-second conflation missing the minute's final trade.
- Daily snapshot (as of 2026-12-07): 41 symbols. ES NQ ZB CL NG GC SI $SPX $NDX $RUT $DJI $VIX $TRIN go back to 2000;
  ZN, FX and HG go back to 2003; $TICK $UVOL $DVOL to 2006; $ADD $VOLD to 2012; RTY to 2017; BTC to 2017. ES's five
  largest daily moves are real market days (2008-10-13 +14.1%, 2008-10-28, 2020-03-12/24), not roll gaps.
- The nightly command run as the pipeline runs it: exit 0 (futures up to date; index windows over the weekend are
  empty and not an error).

## Sources

1. Alpaca, [About Market Data API](https://docs.alpaca.markets/docs/about-market-data-api) (accessed 2026-12-07).
2. `alpaca-data` Rust crate, [API coverage notes from Alpaca's OpenAPI spec as of 2026-04-04](https://docs.rs/crate/alpaca-data/0.9.0/source/docs/api-coverage.md) (third-party; lists crypto perpetuals, no CME futures).
3. Charles Schwab, *Trader API Streamer Guide* ([Scribd upload](https://www.scribd.com/document/756325334/Schwab-Trader-API-Streamer-Guide); provenance unclear; the official guide is behind developer.schwab.com login).
4. schwab-py, [Streaming Client documentation](https://schwab-py.readthedocs.io/en/latest/streaming.html), and the installed schwab-py 1.5.1 source (no futures book or time-and-sales service).
5. TradeStation, [Market Data Pricing](https://tradestation.com/?p=80406) (accessed 2026-12-07).
6. TradeStation, [Web API](https://www.tradestation.com/platforms-and-tools/web-api/), and the [TradeStation streaming AsyncAPI listing](https://apis.io/asyncapis/tradestation/tradestation-streaming-asyncapi/) (market-depth quotes and aggregates endpoints; endpoint paths via a third-party listing).
7. AMP Futures, [Monthly Exchange Market Data Fees](https://www.ampfutures.com/trading-info/platform-data-fees/) and [R API](https://www.ampfutures.com/platforms/r-api/) (accessed 2026-12-07).
8. Ironbeam, [Rithmic market data fees](https://www.ironbeam.com/knowledge-base/rithmic-market-data-fees/).
9. StoneX Futures, [Market Data Pricing](https://futures.stonex.com/market-data-pricing).
10. Sierra Chart support board, [CME data pricing post](https://www.sierrachart.com/SupportBoard.php?PostID=353983).
11. CME non-professional depth fee as cited by [PickMyTrade, Rithmic exchange data fees](https://pickmytrade.io/help/rithmic/rithmic-exchange-data-fees/) (third-party; check against [CME market data](https://www.cmegroup.com/market-data)).
- Data/API: Schwab Trader API (`/quotes`, `/pricehistory`, streamer `LEVELONE_FUTURES`, `LEVELONE_EQUITIES`,
  `CHART_FUTURES`, raw `FUTURES_BOOK`/`TIMESALE_FUTURES` requests); existing recorder files 2026-12-04/05.
