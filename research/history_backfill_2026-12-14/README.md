# History backfill for the retrain: no feature is missing in the early years any more

2026-12-14. Follow-up to the [retrain leak audit](../training_leak_audit_2026-12-10/README.md) (open item 1, "era
markers", and item 3, the context loader's young-stock filter). Scope: the four units of the unified retrain kit
(`Data/retrain_kit/cynolycus_retrain`). No model was trained or scored. This is a data change, so there are no
in-sample or out-of-sample results.

## The request

> back fill the history we need for training better. ... we only need as far back as 2015 for modern-ish training.
> and its probably going to drift with the new market hours anyways.

## Short answer

Every regime, macro-calendar and context feature now exists from each unit's first training row. Before, several
of them were blank in the early years. A tree can split on "blank" and learn that era's base rates; that is an
**era marker**, the reason Meta already leaves news out.

| Unit | Feature block | Was blank | Now |
|---|---|---|---|
| Meta | 17 market-regime features | 2019-07 .. mid-2021 | filled from the first row (2019-07) |
| Meta | 8 macro-calendar features | until 2022-01 | filled from the first row |
| Meta, momentum, swing_30m | `ctx_*` context features (arm X) | momentum 2017-18 and 42% of 2019; regime votes until mid-2021 everywhere | filled from 2017 |
| SPY | arm X market context (`ctx_mkt_regime_votes`) | all of 2020, most of 2021 | filled from the first row (2020-07) |

The SPY gap was not in the audit's list. The audit's scan also read SPY's minute file, which has no context
columns, so SPY's coverage never rose above 0.49 and stayed under the 0.5 flag. The new
[check_coverage.py](./check_coverage.py) reads only the decision files.

**2015 is the floor, and only for warm-up.** Alpaca has no bars before 2016-01-04: SIP daily and hourly both start
there (probed 2026-12-14). The regime z-scores need a year of history, so 2015 comes from Yahoo. It is used only as
warm-up and checked against SIP on the 2016 overlap (below). With it, the regime votes exist from 2016-03-14. With
Alpaca alone they would start around 2017-03, blank for momentum's first months. Momentum's rows start
2017-01 because its 4H/1h features need 2016 for their own warm-up, and no unit's rows move earlier. Going back
past 2015 would not help: Alpaca has no stock bars there, and, as you said, older data drifts further from
today's market.

## What was built

### 1. Economic calendar from 2015 ([signals/events/economic_calendar.py](../../signals/events/economic_calendar.py))

- The FOMC list now holds the scheduled 2015-2021 meetings. 2016-2021 moved here from
  `signals/market_regime/intraday_state.py`, which now reads this one list. 2015 was added from the Fed's
  historical pages. The 2015-2026 list matches the statements scraped from federalreserve.gov in
  `Data/research/fomc/events.parquet` exactly. Unscheduled actions stay out: nobody knew about them in advance, so
  listing them would let `days_to_macro_event` see an emergency cut coming. March 2020 has no entry. The
  scheduled meeting was replaced by the unscheduled Sunday 03-15 action, the same choice `intraday_state` made.
- The calendar starts at `HISTORY_START = 2015-01-01` (was 2022-01-01). NFP and CPI use the same date rules as
  the 2022+ rows, so the rule is the same in every era.
- `signals/news/data/processed/economic_calendar.parquet` was rebuilt: 414 events, 2015-01-02 .. 2027-12-13. All
  189 earlier rows are unchanged. Live only reads the events near today, so live features don't change.
- **Superseded later the same day:** the NFP/CPI rules were wrong in 27/114 of 144 months; the calendar now holds
  BLS's published release dates and Meta was re-exported as @5
  ([econ_calendar_fix_2026-12-14](../econ_calendar_fix_2026-12-14/README.md)).

### 2. Market-regime panel for training ([signals/market_regime/training_panel.py](../../signals/market_regime/training_panel.py))

The live panel (`Data/shared/market_regime/daily_regime.parquet`) is built from the live daily cache, which starts
2020-07-27. Its trailing-252-session z-scores therefore begin mid-2021. The training panel runs the same function
(`build_daily_regime`) on a longer history from one source:

- **Alpaca SIP daily bars, split-adjusted only**, 2016-01-04 .. 2026-12-11, for the 18 regime ETFs
  (`Data/research/regime_bars/alpaca_sip_split`).
  - **Split-only, like live.** The live cache is not adjusted for dividends: HYG closed at 85.07 live vs 61.23 in
    the dividend-adjusted research cache on 2020-08-03. A dividend-adjusted HYG/IEI ratio trends differently
    from the one live computes.
  - **SIP volume.** The live cache held IEX volume (2.9-7.4% of SIP, drifting up) until 2026Q2 and SIP since.
- **Yahoo daily bars (split-adjusted, not dividend-adjusted)** for 2015 only (`Data/research/regime_bars/yahoo`).
  Splice check over the 252 overlapping sessions of 2016: for all 17 ETFs with 2015 data, the median close
  difference is 0-0.02% (max 0.17%), the volume ratio 0.96-1.00, and the daily-return correlation >= 0.9996.
  The build stops if any ETF fails.
- **Found: Alpaca does not adjust XLF for its 2016-09-19 distribution.** XLF paid out its real-estate holdings as
  XLRE shares, ex-date 2016-09-19 ([State Street, 2016-06-08](https://www.businesswire.com/news/home/20160608006488/en/State-Street-Global-Advisors-Announces-that-Changes-to-the-Financial-Select-Sector-Index-will-Result-in-Modifications-to-The-Financial-Select-Sector-SPDR%C2%AE-Fund);
  [etf.com](https://www.etf.com/sections/news/xlf-investors-face-tax-bill-after-index-revamp)).
  SIP shows a −18.3% "drop" that day (23.63 → 19.31), which holders never lost. The splice check caught it (Yahoo vs SIP
  −18.8% before the date). The research PIT cache `bars_1d_sip_adj_pit` has the same drop (19.55 → 16.07),
  because Alpaca's `all` adjustment misses it too. The panel back-adjusts XLF before the ex-date by Yahoo's
  factor, 0.812348. The code measures that factor and checks it is one clean step. Left in, the drop would have
  pushed `sector_dispersion_z` off by up to 3.4 sd, by more than 0.25 sd on 94 sessions through 2017-10-02, and
  changed the 7-vote count on 3 sessions. A scan of all 18 ETFs (split-only vs fully adjusted returns, 2016-2026)
  found no other such event; the only other >1% day differences are XLE and XLRE ex-dividend days.
  The context block is not affected: it starts 2017-01, and its longest XLF window, 50 sessions, never reaches
  September 2016.
- **Result:** 3,004 sessions, 2015-01-02 .. 2026-12-11. All z-scores exist from 2015-12-31 .. 2016-03-14, and the
  regime votes from 2016-03-14.
- **Parity with the live panel** on the 1,348 sessions where the live z-scores are warm (2021-08-02 .. 2026-12-11).
  Agreement is measured in standard deviations (sd) of each feature:

  | Features | Correlation | Median difference |
  |---|---|---|
  | Risk appetite (5), credit (2), breadth (2), sector dispersion (2), SPY volatility (2), liquidity credit and volatility legs | 0.998-1.000 | 0.000-0.014 sd |
  | SPY trend, QQQ trend flags | 0.998-1.000 | 0 |
  | **Volume-based: `liquidity_stress_amihud_z`, `liquidity_stress_dollar_vol_z`, `liquidity_stress_z`** | **0.59, 0.41, 0.69** | **0.31, 0.47, 0.34 sd** |
  | 7-vote regime count | same on 98.0% of sessions, never more than 1 vote apart | |

  The three volume-based features differ because the live panel uses IEX volume (below). Everything built
  from prices matches.

### 3. Context block @2 ([signals/group_state/feature_block.py](../../signals/group_state/feature_block.py))

- Starts 2017-01-03 (was 2019-06), when the point-in-time sector history starts.
- The regime votes come from the training panel, so `ctx_mkt_regime_votes` is blank on 0% of sessions (was 32%).
- **Young names counted as of each date (audit item 3).** @1 kept a stock that had 60 bars by the *end* of the
  cache, so a name that had just listed could join a sector before it had 60 bars. @2 keeps every stock and
  counts its bars as of each date. A name enters its own rows, the month's liquid list, sector membership and
  market breadth only from its 60th bar. A new test builds the block on cut and full data with a name that lists
  late; @1's rule fails that test.
- 11,161,683 stock rows and 2,445 market sessions, 2017-01-03 .. 2026-09-24 (`context_block_v2_*.parquet`). The @1 files
  are kept. Consumers read the path from `feature_block.STOCK_FILE` / `MARKET_FILE`, not a hard-coded `v1` name.

### 4. Matrices and kit bundles

- **Momentum/HTF 1h-clock matrix → `momentum-htf-1h@2`.** Its matrix stage was re-run on the same work rows with
  the new block. [compare_matrices.py](./compare_matrices.py) checked it against the @1 matrix: same rows, same
  order, and no column outside `ctx_*` changed (results below). The label rates are identical in every year.
  `ctx_*` stock coverage by year:

  | | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | @1 | 0.000 | 0.000 | 0.578 | 0.992 | 0.988 | 0.997 | 0.998 | 0.997 | 0.996 | 0.997 |
  | @2 | 0.988 | 0.992 | 0.993 | 0.990 | 0.984 | 0.996 | 0.997 | 0.997 | 0.995 | 0.997 |

  The small drops from 2020 on are newly listed names that no longer get context before their 60th bar.
- **Meta → `meta-ranker-retrain@4`.** Reads the training regime panel (`regime_panel` in its config; the export
  fails if the file is missing instead of filling blanks), the 2015 calendar and the @2 matrix.
- **SPY and swing_30m** record `context_block: context-block@2` in their configs and were re-exported. The SPY
  feature grid and swing's 30m features were not rebuilt; only the arm X columns change.
- The @1 matrix is kept at `strategies/momentum_expansion/data/training_export_1h_clock_v1_ctx1_20261202` (6 GB).
- `kit.py` keeps the manifest's update log, notes and the entries of units not rebuilt (a partial build used to
  drop them), and takes `--note`.

## Results

**Bundles vs the ones they replace** ([compare_matrices.py](./compare_matrices.py); `out/compare_*.json`):

- Momentum matrix: in all 10 years, same rows in the same order, and every column outside `ctx_*` identical
  (`closes.parquet` too).
- Meta @4 vs @3: same 2,569,500 rows and 38 features. Only regime, macro and `ctx_*` columns changed.
  - The macro features changed only in 2019-2021: 2022+ is identical.
  - The regime columns differ on every row, because the whole training span now uses the SIP-built panel.
  - The @3 bundle is archived at `Data/retrain_kit/_archive/meta_ranker_v3_20261210`.
- Where `ctx_*` values changed:
  - 2017-2020: blank before, filled now.
  - 2022-2025: the vote count differs on 2-5% of rows (the days the two panels disagree by one vote).
  - Sector-scale features differ on 4-24% of rows. 2021 has the most, because the IPO/SPAC wave put many young
    names into sectors before their 60th bar.

**Coverage by year after the backfill** ([check_coverage.py](./check_coverage.py): decision files only; a
feature is flagged when its yearly coverage spread is > 0.10, stricter than the audit's 0.5):

| Unit | Regime / macro / context features | Lowest yearly coverage |
|---|---|---|
| Meta (2019-2026) | all 17 regime and 8 macro features 1.000 in every year; votes and stock context ≥ 0.98 | sector-scale context in 2020 (below) |
| Momentum (2017-2026) | stock and market context ≥ 0.96 in every year (2017: 0.96-0.99) | sector-scale context in 2020 (below) |
| SPY (2020-07 .. 2026) | market context 0.995-1.000 in every year (votes were 0% in 2020) | `ctx_mkt_sectors_*` 0.74 in 2020 (below) |
| swing_30m (2021-02 .. 2026) | votes and market breadth 0.995-1.000 in every year (votes were 0.27 in 2021); stock context 0.94-0.96 (ETFs have no stock rows) | its own gap features (below) |
The remaining flags are not missing history:

- **Sector-scale context in 2020** (`ctx_mkt_sectors_weak`/`_breakdown` 0.57, `ctx_sec_*` about 0.70, against 0.89-1.00
  in other years; @1 had the same 0.57). A sector counts only with 20 confident members (correlation margin ≥ 0.05),
  and the market share needs 8 sectors. In 2020 everything moved together, so fewer names had a clear sector. The
  blank values describe a real, knowable state of the market (one-factor, high-correlation), not a gap in the
  data. Left as is.
- **swing_30m's own gap features** (`distance_to_gap_above` 0.73 in 2021 vs 0.87-0.95 later, `gap_fill_rate_60d`/`_20d`). These are blank when no open gap exists, which varies every year, plus a 60-day warm-up at the data's 2021-02 start. They are swing's own features and were not touched here. The 2021 gap is small, and swing's first test fold starts 2022-01.
- **SPY's own slow indicators in 2020 (new finding, not part of this backfill).** 1,287 of SPY's 1,446 features need
  history before the grid's first session (2020-07-27, the start of IEX minute data, which is what live uses).
  90% are warm by 2020-08-18 and 99% by 2020-12-02. The slowest, `CRSI_3_2_100__1d`, needs 100 daily bars and is
  warm from 2020-12-17. Under the strict scan 206 features are flagged, the worst at 0.09 in 2020. The audit missed
  this because it read SPY's minute file. No backfill exists: IEX history starts there, and warming up from SIP
  would break parity with live. SPY's first test fold starts 2022-01, so only training rows carry it.


## Not fixed: your call

1. **The live regime panel's volume features are off until about 2027-06.** The live daily cache stored IEX volume
   until 2026Q2, then SIP, which is 14-35x larger. The live `liquidity_stress_dollar_vol_z` jumped to 7.9 at the
   switch (2026-06-17), and the trailing 252-session window will mix the two feeds until about mid-2027. A
   retrained Meta reads three of these features (`liquidity_stress_z`, `_amihud_z`, `_dollar_vol_z`), trained here
   on SIP. Before it goes live, either rebuild the live panel's history on SIP volume (the training panel's raw
   bars already hold SIP for every regime ETF), or drop the three features. The deployed Meta model is frozen
   exits-only, so nothing trades on them today.

   *Follow-up (user question 2026-12-14: "any way to mitigate this besides paying for SIP?").* The daily problem
   needs no paid feed: daily SIP bars are free on Alpaca's Basic plan (only the newest 15 minutes of SIP are
   refused, [Alpaca docs](https://docs.alpaca.markets/docs/about-market-data-api)), and the live cache has used
   them since 2026Q2. Only the leftover IEX year inside the 252-session window is wrong. The intraday units are
   matched by design: SPY and swing_30m train on IEX bars and trade on the IEX stream. A free source of near-full
   volume was checked ([schwab_volume_probe.py](schwab_volume_probe.py), `out/schwab_volume_probe.json`):
   - Schwab daily candles equal Alpaca SIP daily volume (51 sessions, 4 names, ratio 0.986-1.020).
   - Schwab 1-minute candles carry 69-92% of SIP regular-session volume (IEX: 2-7%) on 2026-11-20 and 11-24 for
     SPY, AAPL, SOFI and CELH. The per-name minute ratio is steady across the two days (SPY 0.87/0.87, CELH
     0.70/0.68). The missing part is a few large prints: on 2026-11-20 one SPY minute (11:47) had 7.24M SIP vs
     0.18M Schwab. Minute correlation is 0.72-0.997.
   - Not checked: whether Schwab's real-time stream (CHART_EQUITY / level-one total volume) matches these
     candles, and how many symbols it allows at once.

   Paid real-time SIP is Alpaca's Algo Trader Plus, listed at $99/month (same docs page). It is included at no cost
   with a $100k deposit in a funded Alpaca account ([Alpaca Elite](https://alpaca.markets/elite)), which does not
   apply to a paper-only setup.
2. **XLF in the research cache.** `bars_1d_sip_adj_pit/XLF.parquet` keeps the −17.8% step on 2016-09-19. None of
   the four units reads it across that date (momentum's features and the context block start 2017-01), but any
   new study using XLF in 2016 should adjust it the same way.
3. **SPY's warm-up months: decided and done (user 2026-12-14, "for spys first months, thats fine").**
   `spy-daytrader-retrain@5` keeps rows from 2020-12-18, when every feature is warm (`data_start` in
   [spy.py](../../strategies/model_training/retrain/spy.py), applied to the grid rows and the SIP minutes). That
   drops about 100 of the first fold's ~360 training sessions. The folds, the arm-X rule and every row from
   2022 on are unchanged. The bundle was re-exported through the kit (`out/kit_spy_v5.log`).
4. **The first session of 2017.** The block's first row is 2017-01-03 and joins use the previous session, so
   momentum's decisions on 2017-01-03 (7 of 1,751 that year) have no context.

## Reproduce

    PYTHONPATH=. .venv/bin/python -m signals.events.economic_calendar --build
    PYTHONPATH=. .venv/bin/python -m signals.market_regime.training_panel --fetch --build
    PYTHONPATH=. .venv/bin/python -m signals.group_state.feature_block
    PYTHONPATH=. .venv/bin/python -m strategies.momentum_expansion.ablation.build_1h_clock --stage matrix \
        --export-dir strategies/momentum_expansion/data/training_export_1h_clock_v2
    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/compare_matrices.py \
        strategies/momentum_expansion/data/training_export_1h_clock strategies/momentum_expansion/data/training_export_1h_clock_v2 \
        --glob 'matrix_*.parquet' --key timestamp entity --out research/history_backfill_2026-12-14/out/compare_momentum_matrix.json
    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit --units spy_daytrader swing_30m --note "..."
    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit --units momentum_htf_1h meta_ranker --reexport --note "..."
    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/check_coverage.py --out research/history_backfill_2026-12-14/out
    PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.kit --units spy_daytrader --note "..."   # @5
    PYTHONPATH=. .venv/bin/python research/history_backfill_2026-12-14/schwab_volume_probe.py

Logs and JSON are in `out/`. The panel manifest (splice checks, first valid dates, parity table) is
`Data/research/market_regime_training/manifest.json`.

## Sources

- State Street Global Advisors, "State Street Global Advisors Announces that Changes to the Financial Select Sector
  Index will Result in Modifications to The Financial Select Sector SPDR Fund", Business Wire, 2016-06-08:
  https://www.businesswire.com/news/home/20160608006488/en/State-Street-Global-Advisors-Announces-that-Changes-to-the-Financial-Select-Sector-Index-will-Result-in-Modifications-to-The-Financial-Select-Sector-SPDR%C2%AE-Fund
  (XLF special dividend paid in XLRE shares).
- etf.com, "'XLF' Investors Face Tax Bill After Index Revamp" (2016; exact date not checked):
  https://www.etf.com/sections/news/xlf-investors-face-tax-bill-after-index-revamp (ex-date 2016-09-19, record 09-21,
  pay 09-22).
- Board of Governors of the Federal Reserve System, FOMC meeting calendars and statements,
  https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm and fomchistorical{YEAR}.htm (2015-2021 dates;
  checked against the scrape in `Data/research/fomc/events.parquet` from research/fomc_reaction_2026-12-08).
- Data/API: Alpaca Market Data API, SIP daily bars (`adjustment=split`) for 18 ETFs, 2016-01-04 .. 2026-12-11
  (fetched 2026-12-14); Yahoo Finance daily bars via `yfinance` 1.1.0 (`auto_adjust=False`), 2015-01-02 .. 2016-12-30
  (fetched 2026-12-14; unofficial API); research PIT cache `Data/research/bars_1d_sip_adj_pit` and sector history
  `Data/research/sector_history_pit`; live 1d cache via `load_1d` and the live regime panel (parity only).
- Alpaca, "About Market Data API" (documentation, accessed 2026-12-14):
  https://docs.alpaca.markets/docs/about-market-data-api (Basic plan: real-time IEX, SIP refused for the newest
  15 minutes; Algo Trader Plus $99/month with real-time SIP and OPRA). Pricing should be confirmed on Alpaca's live
  pricing page before buying.
- Alpaca, "Alpaca Elite" (product page, accessed 2026-12-14): https://alpaca.markets/elite (free Algo Trader Plus
  for personal use with a $100k deposit); launch post 2024:
  https://alpaca.markets/blog/introducing-alpaca-elite-low-cost-advanced-algorithmic-trading-with-white-glove-support/
- Data/API: Charles Schwab Trader API price history (`get_price_history_every_minute`, `get_price_history_every_day`
  via schwab-py), 4 names, fetched 2026-12-14; Alpaca SIP and IEX 1-minute bars for the same days.
