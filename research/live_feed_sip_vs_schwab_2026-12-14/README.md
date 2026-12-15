# Live data at SIP quality for free: Schwab's stream matches SIP, and it has room for the live universe

Date: 2026-12-14 (evening, after the close), with the build on 2026-12-14/15. Agent: Claude. No trading module
changed: the book recorder (a data collector) now also builds the minute bars; nothing live reads them yet.

## The request

> "so since sip is the full feed I want that to be used for as much as possible, and if we need to use schwab to
> get the fuller data then please figure out if we can stream using it cause i think i am streaming other data from
> it but nto sure the limit." Also: do the SIP modules not need to decide within 15 minutes, and can exits use
> Schwab's current bid/ask instead of the features?

## Short answer

- **Yes, Schwab can stream SIP-quality minute data for free.** Schwab's level-one stream carries a running day
  volume for each stock. Cut into minutes, it matched Alpaca SIP volume at 98.9-101.5% per day, with minute-by-minute
  correlation 0.993-1.000 (8 names, 4 full sessions). Minute closes were within 0-1.2 bp of SIP at the median. Data
  arrived within about 0.1 s. IEX, our current live intraday feed, carries 1-6% of SIP volume.
- **Use the level-one stream, not Schwab's minute candles or chart stream.** Schwab's 1-minute candles (REST) carry
  only 69-92% of SIP volume (a few large prints are missing,
  [../history_backfill_2026-12-14/schwab_volume_probe.py](../history_backfill_2026-12-14/schwab_volume_probe.py)),
  and the chart stream (CHART_EQUITY) is capped at 300 symbols.
- **Limits, measured tonight:** one stream connection per account (a second login closes the first, measured
  2026-12-05), and per connection 3,000 stock symbols (LEVELONE_EQUITIES), 3,000 option contracts
  (LEVELONE_OPTIONS) and 300 chart symbols (CHART_EQUITY). The book recorder already holds the connection and uses
  32 stock slots and 2,848 option slots. That leaves **2,968 stock slots**. The shared live universe has 2,903
  eligible names, so it fits, with 65 to spare.
- **The 15-minute question:** the SIP modules (Momentum, HTF, Meta) do wait. They decide at 14:20-16:25 ET, 20-25
  minutes after their bar closes, because the free SIP feed refuses the newest 15 minutes. But their training labels
  fill at the next bar's open, the minute the bar closes. So live trades 20-25 minutes later than the backtest
  assumed (checklist row 46). Bars built from the Schwab stream would remove the wait.
- **Exits:** stops between bars already run without the model features (the risk pass, every 5 minutes). They price
  with Alpaca IEX quotes, which are one venue's quote, not the national best bid and offer. The Schwab stream carries
  the national bid and ask, so the risk pass could use those.

## What was checked

### 1. Stream volume and prices vs SIP ([01_stream_vs_sip.py](01_stream_vs_sip.py))

Source: the book recorder's LEVELONE_EQUITIES recording (since 2026-12-03, 16 fixed names). For each name and
regular session, the minute volume is the last TOTAL_VOLUME received in the minute minus the last one before it,
cut on Schwab's message time (what a live reader would see). Minute close/high/low come from LAST_PRICE updates.
Compared with Alpaca SIP and IEX 1-minute bars.

Clean sessions 2026-12-08..12-11, SPY QQQ AAPL NVDA AMD TLT GLD SLV (32 symbol-days):

| Measure | Result |
|---|---|
| Stream volume / SIP volume, per day | 0.989-1.015 |
| IEX volume / SIP volume, per day | 0.011-0.060 |
| Minute volume correlation with SIP (same minute) | 0.993-1.000 (one minute off: 0.01-0.75) |
| Minute volume ratio, 10th-90th percentile | 0.955-1.030 |
| Minute close vs SIP close | median 0-1.2 bp, 95th percentile 0.6-6.9 bp |
| Minute high/low missed vs SIP (95th percentile) | up to 5.5 bp |
| Price updates per minute (median) | 10-54 |
| Receive time minus Schwab message time | median -82 ms, 90th percentile 48 ms (WSL clock is ~0.1-1 s off) |

The stream sends a fresh snapshot of changed fields several times a second (conflated), not every trade, so a
minute's true high or low can be missed by a few basis points. Volume is not affected, because the running total
includes every trade.

Two sessions show what a disconnect does: 2026-12-07 (the recorder was down for 261 minutes; daily totals still
matched, but the missed minutes land in one minute, correlation ~0.1) and 2026-12-14 (4 silent minutes;
correlation 0.94-0.99). A live minute builder must mark the minutes it missed and fill them from Alpaca SIP once
they are 15 minutes old.

### 2. Stream symbol limits ([02_stream_symbol_limits.py](02_stream_symbol_limits.py))

Run 2026-12-14 22:54-22:59 ET with the book recorder stopped (the two logins would close each other) and restarted
straight after: about 4 minutes of overnight futures and after-hours quotes were not recorded. The probe logged in
with the recorder's full load (books and level one for 16 stocks and 16 indices, 27 futures roots, 2,848 option
contracts), then added stocks in chunks of 250:

| Service | Cap (Schwab's code 19 message) | Notes |
|---|---|---|
| LEVELONE_EQUITIES | 3,000 ("LEVELONE_EQUITIES=3000") | 3,000 symbols delivered data; the 3,001st chunk was refused |
| LEVELONE_OPTIONS | 3,000 ("LEVELONE_OPTIONS=3000") | same as seen 2026-12-05 |
| CHART_EQUITY | 300 ("CHART_EQUITY=300") | too small for a universe |

Two client-side lessons for building it:
- Our websocket library's default 1 MB message cap closed the connection (code 1009) on the snapshot after about
  2,300 symbols. Raise it at login (`websocket_connect_args={"max_size": ...}`). Ask only for the fields a minute
  builder needs: last price, bid/ask and sizes, running volume, and their times.
- Schwab sometimes answers subscriptions out of order. The recorder already tolerates late replies, and any new
  subscriber must too.

### 3. The minute-bar builder replayed on recorded days ([03_replay_builder.py](03_replay_builder.py))

The builder ([scripts/stream_recorder/minute_bars.py](../../scripts/stream_recorder/minute_bars.py)) was fed the
recorded LEVELONE_EQUITIES messages of 2026-12-10 and 12-11 in order, as it receives them live, and its regular-session
bars were compared with Alpaca SIP (8 names x 2 days):

| Measure | Result |
|---|---|
| Bars per symbol-day | 390 of 390, all flagged complete |
| Volume / SIP volume | 0.989-0.9998 |
| Minute volume correlation | 0.9976-0.9998 |
| Close vs SIP close | median 0-1.19 bp, 95th percentile 0.78-6.9 bp |

Two rules came out of the first replays. (a) Schwab lowers the running volume by a few thousand shares 2-5 times a
day (a correction); treating every drop as the daily reset gave 1.3-2.7x SIP volume, so only a drop to under half,
or a new ET day, is the reset. (b) The stream stalled for 29 s on 12-11 and then delivered a 1.8M-share SPY block;
cutting minutes on the wall clock put it in the wrong minute (correlation 0.75), so minutes are cut on Schwab's
message time, with a 45 s wall-clock fallback only when nothing arrives.

### 4. Speed and storage of the builder

Processing: 605k level-one items a second in the builder, 281k a second for JSON parsing (the slower step). The
busiest minute for the 16 recorded names had 944 items; scaled to ~2,900 names that is roughly 175k items a minute
(~3k a second), about 1% of capacity. The recorder's status file now shows the stream lag (Schwab send time to
processing): ~0 s at rest. It also exposed one real stall: the 15-minute option refresh fetched ~80 chains while the
loop waited, so no message was handled for ~30-40 s (41.5 s seen at a restart). The chains are now fetched in a
background thread while messages keep flowing, and at login they are fetched before the universe is added.

Storage: the universe names are kept as bars only, not raw messages. Raw level one for the 16 recorded names is
~40 MB a day compressed; for ~2,900 names it would be GBs a day. The bars are about 1M rows a day, 15-25 MB as zstd
parquet (estimate; the first full day is 2026-12-15).

## What it means for each live module

| Module | Live intraday feed today | Trained on | Effect of switching live to Schwab-stream bars |
|---|---|---|---|
| SPY day trader | IEX stream (1-minute) | IEX features, SIP prices for fills | Volume features would be ~30x larger than training: **retrain on SIP first** (SIP minutes for SPY go back to 2016, which also removes the 2020 warm-up trim) |
| swing_30m | IEX stream (30-minute) | IEX bars | Same: retrain on SIP 30-minute bars first (built from the free SIP 1-minute history) |
| Momentum, HTF | SIP REST bars, decided 20-25 min late | SIP bars, entry at the bar's close | Same data; could decide at the bar's close as trained |
| Meta | SIP REST bars, 14:20 and 16:20 | SIP | Same as above |
| Risk pass (stops) | Alpaca IEX quote, every 5 min | (no model) | National bid/ask, could run on every update |
| Daily regime panel | SIP daily (free) | SIP | No change needed; its old IEX year is the separate fix in the backfill writeup |

## What was built (user 2026-12-14: "please implement the new data collection from the full feed ... look into saving storage with this. also we need to update spy day trader and swing 30min to the full sip feed")

1. **Collector, live since 2026-12-14 23:33 ET.** The book recorder adds the top ~2,890 eligible names of
   `Data/shared/universe/shared_universe.csv` (by 20-day dollar volume; SPY QQQ IWM DIA VIXY TLT USO GLD always)
   to its level-one subscription: 2,888 accepted, none refused, beside its own 16 stocks, 16 indices and 2,848
   option contracts. Out:
   - `Data/stream_recordings/schwab_equity_bars_1m/{day}/` 1-minute bars (symbol, minute, OHLC, volume, trade
     updates, last bid/ask, `complete`), appended live as Arrow parts and compacted to `bars_1m.parquet` (zstd) at
     the day's end; `gaps.json` lists minutes the stream did not fully cover (kept across recorder restarts);
   - `Data/runtime/schwab_quotes_latest.feather`: every name's latest national bid/ask/last, every 5 s (for the
     risk pass, step 4);
   - the recorder status (`Data/runtime/schwab_stream_recorder_status.json`, `minute_bars`): names subscribed,
     refusals, rows today, gaps, stream lag.
   The field list question is settled: the recorder already asked for every level-one field, so its 16 names record
   exactly as before.
2. **Nightly check against SIP** ([scripts/stream_recorder/sip_check.py](../../scripts/stream_recorder/sip_check.py),
   stage 9d of `scripts/nightly_market_data.sh`, best effort). Every recorded day is compared with Alpaca SIP
   1-minute bars for every name (~100 requests a day): volume, minute correlation, closes, names the stream missed.
   Verdict in `_checks/{day}.json` (OK = volume within 3% of SIP, median close difference <= 2 bp, no name with
   >= 1M SIP shares missing). Minutes the stream did not cover (gaps, flagged minutes, minutes with no rows at all,
   e.g. a crash) get SIP's bars in `{day}/sip_fill.parquet`; `read_bars(day, fill=True)` swaps them in. The regular
   session is checked that night (16:45 ET), the full 04:00-20:00 ET window the next night. Smoke test on the
   replayed 2026-12-11 (16 names): regular session volume 0.995 of SIP, median close difference 0.2 bp, minute
   correlation 0.999, verdict OK; full window 1.001, 0.4 bp, OK. Outside regular hours the stream has bars in some
   minutes where SIP has none (AAPL 956 vs 823 bars over 04:00-20:00) with the same daily volume: thin pre/post
   trades land in different minutes. Regular-session use is the validated one.
3. **SIP training data for the two retrains** (see "SIP training data" below).
4. **Not built yet:** the risk pass on the national bid/ask (the quote file exists; the risk pass still reads Alpaca
   IEX quotes), and the live input switch of SPY and swing_30m to these bars. That switch must ship WITH the
   SIP-trained models: the live models are IEX-trained, so feeding them SIP-sized volume now would break them.
   Momentum/HTF/Meta deciding at the bar's close (checklist row 46) can use the same bars later.

Paid real-time SIP ($99/month) stays unnecessary on this route.

## SIP training data for the SPY day trader and swing_30m (user: "they are getting retrained in the new bundle so make sure they have the right data")

**SPY day trader: SIP minute grid built.** `minute_grid --feature-feed sip` (spy-minute-grid@2) builds the same 10-phase
recipe from Alpaca SIP 1-minute SPY/VIXY bars (2016-01..2026-11) into `Data/processed/spy/minute_grid_sip`: 2,743
sessions, ~104k rows a phase, the same 1,562 features and the same 47 all-empty ones as the IEX grid; labels and
fills from SIP as before. Build 95 min. Check ([04_spy_sip_grid_check.py](04_spy_sip_grid_check.py), out
`out/spy_sip_grid_check.json`, phase 0, the 1,446 features the unit keeps):

| Measure | Result |
|---|---|
| Every normally-filled feature warm from | 2016-05-27 (IEX grid: 2020-12-17; same last feature, `CRSI_3_2_100__1d`; the rule reproduces the IEX date) |
| Structurally sparse (excluded from the date) | `vwap_slope__1h`, `vwap_slope__4h`; `vwap_slope`, `vwap_slope__30m` never run 60 clean sessions (as on IEX) |
| SIP vs IEX feature values, same rows (61,897, 2020-07..2026-11) | correlation median 0.993, 69% of features above 0.95, 5th percentile 0.41 (candle patterns, HWPCT, TSV) |
| Volume-type features, SIP / IEX | normalized ones ~1.03x; raw price-times-volume `PVOL` 52-54x (the feed gap a live IEX input would bring back) |
| Pivot labels, SIP vs IEX bars | agree on 98.8% (long) and 98.6% (short) of rows; rates 7.4% vs 7.5% and 7.1% vs 7.2% |

The grid features are warm from 2016-05-27, but the shared context block (arm X, context-block@2) starts
2017-01-03; a 2016 left blank there would mark the era for arm X alone, so the rows start with the block (the @5
rule counts every kept feature). Done 2026-12-15: `spy-daytrader-retrain@7` (grid @2, `data_start` 2017-01-03; early
stopping and hygiene from @6 unchanged) and the kit's SPY bundle re-exported (see the numbers below). Its inputs
differ from IEX mainly in raw volume levels. Found on the way, shared by every unit's arm X and not changed here:
the block's two sector columns are blank on 108 sessions of 2020 (and 28 more in 2017-2025): after the March 2020
crash the share of confidently assigned names halved, so most sectors fell under 20 members (checklist #51).

Kit bundle (2026-12-15 02:10 ET): 929,449 rows, 2017-01-03..2026-09-30 (@6: 550,120 from 2020-12-18), 1,196 of
1,446 features after hygiene (250 constant, near-constant or duplicate), arm-X coverage 99.9% (breadth, votes) and
94.3% (sector columns), config hash 5a36d2c5eaa04289; the kit is 18.2 GB. For the SIP run's judging, the audit
session's IEX folds put label (b)'s fold test AUC at 0.49-0.53.

**swing_30m: SIP 30-minute store being fetched.** `scripts/research_data/fetch_swing_30m_sip.py` pulls Alpaca SIP
30-minute bars (split-adjusted, bar start 09:30-16:00 ET, as the IEX store) for the matrix's 1,152 names from
2021-01 into `Data/research/bars_30m_sip_split`. Measured ~77 requests a name (Alpaca pages by the underlying
traded minutes), ~88k in all at 144/min, paused 09:00-16:45 ET on trading days and while a nightly job holds
the data lock: done the evening of 2026-12-15. The rebuild then runs the unchanged pipeline on it
(`rebuild_swing_30m --raw-dir ... --universe-csv Data/research/swing_30m_wide_20261214/universe.csv`, so the two
matrices differ only by feed; a 2-name smoke run read the store correctly), then swing30 @4 with only its source
changed. IEX vs SIP on one name (RCAT, March 2024): 104 vs 279 bars, closes 46 bp apart at the median.

## Storage (measured 2026-12-15 00:00 ET; nothing deleted or rewritten)

**Where it is.** The D: drive (932 GB) has 494 GB free. On it: the Ubuntu disk file `D:\WSL\Ubuntu\ext4.vhdx`
387 GiB, `swap.vhdx` 24 GiB, Docker's disk 26.5 GiB. Inside Ubuntu 347 GiB are in use, so ~40 GiB of the disk file
is already free space that Windows has not got back (the file grows but never shrinks on its own). The repo holds
301 GB:

| Where | Size | Biggest parts |
|---|---|---|
| `Data/research` | 131 GB | swing matrices 20261214 (31) and 20261203 (30), databento (17, paid), stage3_pit (11), SPY ticks (9.6), 1-minute SIP bars (9.2), session bars (8.5) |
| `strategies/momentum_expansion/data` | 54 GB | 1h-clock work dir (25), training exports (20), processed (9.6) |
| `strategies/multi_ticker_swing/data` | 30 GB | the June production matrix and features (17.7: the alignment audit's live reference) |
| `signals/news/data` | 18 GB | news embeddings (8.8, embeddings stored as JSON text) and loser news library (7.0) |
| `Data/retrain_kit` | 12 GB | the Colab bundles |
| `Data/stream_recordings` | 8.7 GB | raw Schwab recordings since 2026-12-03 |

**Growth.** Raw stream recordings are ~0.6 GB a trading day compressed (2026-12-11: options 360 MB, NASDAQ book 154,
equities 40, futures 37, NYSE book 35), ~150 GB a year. The new minute bars add ~15-25 MB a day (~5 GB a year): the
universe is stored as bars, never as raw messages, so the new collection barely moves the total. At this rate the
free space lasts about three years without any cleanup.

**Ways to save, measured, none applied (each needs your OK):**

1. **Delete superseded builds, ~36 GB now:** `Data/research/swing_30m_wide_20261203` (30 GB; it has the 30m
   gap-feature leak and was replaced by 20261214), `Data/research/swing_30m_rebuild_20261201` (5.6 GB),
   `stage3_results.tar` (0.26 GB, a copy of the `stage3_results` folder). Once the SIP swing matrix is validated,
   the IEX matrix 20261214 (31 GB) can go too. Keep: the June production matrix (alignment audit reference),
   databento (paid), sealed stage exports.
2. **zstd instead of gzip for the recorder's day files:** zstd level 10 with a long window, at gzip's speed, is
   16-19% smaller on options, equities and the NYSE book and 61% smaller on the NASDAQ book (2026-12-11 files):
   ~0.6 -> ~0.45 GB a day, ~40 GB a year. Every reader of `*.jsonl.gz` (research scripts, the Level Replay page)
   would need a small shared reader first. zstd level 19 saves ~35% but runs at ~1 MB/s: too slow for ~6 GB a day.
3. **zstd instead of snappy for big parquet files (lossless):** -17% on feature matrices, -44% on the news
   embeddings file (its embeddings are JSON text). The news files are rewritten every night, so their writer would
   have to change; ~7 GB there.
4. **Give freed space back to D:.** Deleting files inside Ubuntu does not shrink `ext4.vhdx`. On a weekend, with
   the live server, the recorder and Docker stopped: run `sudo fstrim -av` in Ubuntu, then in an administrator
   PowerShell (one line):

       wsl --shutdown; "select vdisk file=`"D:\WSL\Ubuntu\ext4.vhdx`"`r`nattach vdisk readonly`r`ncompact vdisk`r`ndetach vdisk" | Out-File -Encoding ascii $env:TEMP\compact.txt; diskpart /s $env:TEMP\compact.txt

   (~40 GiB now, more after step 1). WSL's sparse-disk mode (`wsl --manage Ubuntu --set-sparse true`) is
   reported to be disabled behind a data-corruption warning and to block later compaction, so it is not
   recommended ([Microsoft Q&A](https://learn.microsoft.com/en-us/answers/questions/1658998/how-do-i-resolve-my-wsl-virtual-disk-compression-i),
   [Docker forum](https://forums.docker.com/t/docker-desktop-wsl2-vhdx-grows-by-1-5gb-after-every-update-no-way-to-reclaim-space/151729)).

## Reproduce

    PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/01_stream_vs_sip.py
    # only with the book recorder stopped, and restart it afterwards (see the script's docstring):
    PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/02_stream_symbol_limits.py

    PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/03_replay_builder.py
    PYTHONPATH=. .venv/bin/python -m pytest -q scripts/stream_recorder/tests      # builder, recorder wiring, SIP check
    PYTHONPATH=. .venv/bin/python -m scripts.stream_recorder.sip_check [--day YYYY-MM-DD --window rth|full]
    PYTHONPATH=. .venv/bin/python -m strategies.spy_intraday.Features.minute_grid --feature-feed sip --out Data/processed/spy/minute_grid_sip
    PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/04_spy_sip_grid_check.py
    PYTHONPATH=. .venv/bin/python -m scripts.research_data.fetch_swing_30m_sip      # resumable

Outputs in `out/`: `stream_vs_sip.csv` and `.json`, `01_stream_vs_sip.log`, `stream_symbol_limits.json`,
`replay_builder.json`, `spy_sip_grid_check.json`, `minute_grid_sip_build.log`.

## Sources

- Data/API: Charles Schwab Trader API streamer via schwab-py 1.5.1 (LEVELONE_EQUITIES, LEVELONE_OPTIONS,
  CHART_EQUITY, books, futures); the book recorder's raw recordings `Data/stream_recordings/schwab/2026-12-07..14`;
  limits measured 2026-12-14. schwab-py streaming documentation: https://schwab-py.readthedocs.io/en/latest/streaming.html
  (service list; it gives no symbol caps).
- Schwab Trader API Streamer Guide, copy hosted on Scribd (unofficial copy; author Charles Schwab, date not shown):
  https://www.scribd.com/document/756325334/Schwab-Trader-API-Streamer-Guide (one streamer connection per user;
  REACHED_SYMBOL_LIMIT response). The caps above were measured, not taken from it.
- Data/API: Alpaca Market Data API, SIP and IEX 1-minute bars (`adjustment=split`) for the same sessions, fetched
  2026-12-14; Alpaca, "About Market Data API", https://docs.alpaca.markets/docs/about-market-data-api (free plan
  refuses the newest 15 minutes of SIP; Algo Trader Plus $99/month).
