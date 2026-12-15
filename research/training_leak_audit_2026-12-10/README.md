# Retrain units: does any of them train on the future?

2026-12-10. Follow-up to the [SPY feature audit](../spy_feature_audit_2026-12-08/README.md). Scope: the four
units of the unified retrain kit (`Data/retrain_kit/cynolycus_retrain`, the bundles that go to Colab):
`spy_daytrader` (spy.py@4), `swing_30m` (swing30.py), `momentum_htf_1h` (momentum_htf.py + xsec.py) and
`meta_ranker` (meta.py), plus the shared `ctx_*` context block every unit carries as ablation arm X.
The live models deployed today are out of scope; they are the old models, and they are being replaced.
No model was trained or scored. This is a data-integrity audit, so there are no in-sample or out-of-sample results.

## The question

> so is this leakage in any other of the training modules. please verify so we dont accidentally train with leakage

## Short answer

| Check | Unit | Verdict |
|---|---|---|
| Features use data after the decision | swing_30m (152 features incl. SPY location) | **Clean**: 6 tickers x 16 cuts, every feature identical |
| | momentum_htf_1h (own features + hourly block) | **Clean**: 6 securities x 16 cuts, every feature identical |
| | Meta regime panel (17 features) | **Clean**: 12 dates; stored panel = fresh build |
| | context block `ctx_*` (stock, sector, market) | **Clean**, with one tiny loader quirk (below) |
| Labels reach into the next test fold | all four | **Clean**: every label stays inside its fold embargo |
| Meta earnings features | meta_ranker | **Leak. Fixed in meta@3** (bundle re-exported) |
| Feature missing in some years and present in others (marks the era; not a leak) | meta_ranker, momentum arm X | **Found, not fixed**: your call, options below |
| Same, plus look-ahead and short history | spy_daytrader | Fixed 12-09 (spy@4); coverage scan clean |

**Meta's earnings block leaked in two ways. Both are removed in meta@3.**

1. **The actual report schedule.** `days_to_earnings` counted calendar days to the next *actual* report, up to
   120 days ahead. A report is normally announced only a few weeks before it happens. Firms that set a
   later-than-expected date tend to report worse news, and that date is public weeks ahead
   ([Johnson & So 2018](https://doi.org/10.1017/S0022109018000492)). Beyond that horizon the training data held
   a date nobody knew yet. I split days_to into the part you could know (last year's same-quarter date + 364
   days) and the part you couldn't (actual minus that projection). At 29–120 days out, the unknowable part
   predicts Meta's labels: IC −0.019 with `y_L2_20` (t −8.3) and −0.026 with the 20-session return (t −10.7 to
   −13.7). That is two to three times the IC of the best momentum label in Stage 3 (+0.009), and the size
   of edge these models are chasing.
2. **A delisting marker.** Yahoo's bulk calendar drops delisted companies. 1,326 Meta names (8.3% of rows) have
   no earnings value at all, and **72% of them later stopped trading, against 11% of the names with values**.
   Within the same 16:00 decision those names returned 1.7 pp less over 20 sessions (t −20.7). Both day counts
   are NaN for them, so "no earnings data" meant "this name is going to die". Live, every traded name has data.

meta@3 drops `days_to_earnings` and `days_since_earnings` and keeps the three ±3-day flags (`is_earnings_today`,
`is_pre_earnings_3d`, `is_post_earnings_3d`). Those flags never read a far-off date and are never NaN, so a
single row can't tell a delisted name from a name between reports. A small residue remains: a row with a flag
set is always a covered name. Its share of the survivorship gap is about +0.14 pp of 20-session return.

**Era markers (not leakage, but the rule Meta already follows for news).** Meta's own docstring keeps news
out because "missing would mark the calendar". The same thing applies to most of its day-level block:

- **17 regime-panel features** (risk appetite, liquidity stress, credit, breadth, dispersion, SPY volatility):
  missing from 2019-07 through mid-2021. The panel is built from the live 1d cache, which starts 2020-07-27,
  and its z-scores need another year to warm up.
- **8 macro-calendar features:** missing until 2022-01. The rule-based calendar's FOMC list starts in 2022.
- **Momentum's arm X context features:** missing in 2017–2018 and 42% of 2019. The stored context block starts
  mid-2019, so momentum's first fold trains arm X almost without context.

No future data gets in this way. But a tree can split on "value missing = 2019–2021" and fit that era's base
rates, and test rows never take that branch.

## How each check works

**Feature look-ahead ("future" test).** Rebuild a unit's features on data cut at the decision and on all
data, then compare the decision row. Any difference is a feature that read a later bar.

- swing_30m ([audit_units.py](./audit_units.py)): `build_ticker_features` plus the location features (the SPY
  frame is rebuilt on the cut too). AAPL, NVDA, XLE, SOFI, MARA, COST, 16 random 30m cuts each since 2022.
  **152 features x 96 cuts: zero differences.**
- momentum_htf_1h ([audit_units.py](./audit_units.py)): `pit_features` plus the hourly block. The cut keeps
  1h/4h bars by bar end and context rows by `bar_end`. The daily row for the cut session is rebuilt as of the
  cut: the official open is kept, and high, low, close and volume come from the 1h bars so far. Dropping
  today's daily row instead produced false alarms in `h_*` and `daily_gap`. AAPL, NVDA, XOM, AMD, F, PLTR,
  16 cuts each. **85 features x 96 cuts: zero differences.** The cross-sectional ranks (`XSEC_COLS`) are ranks within one timestamp, which
  needs no test.
- Meta regime panel ([audit_meta_regime.py](./audit_meta_regime.py)): `build_daily_regime` with a bar loader
  cut at each of 12 random dates (2020-10..2026-02) vs all bars. No differences; the stored panel equals a
  fresh build on all 1,458 rows. Caveat: the first three dates fall before the z-scores exist, so for those
  dates only the raw columns were really compared.
- Context block ([audit_context_block.py](./audit_context_block.py)): `build_block` on all bars vs bars, ETFs
  and the regime table cut at four mid-month dates. Mid-month dates catch a monthly membership that peeks
  inside its own month. Stock rows and the market row match on 2024-03-14, 2025-08-13 and 2026-04-15. On
  2025-01-22 one sector's aggregates differ by 0.006–0.04 sd (959 rows; `ctx_sec_n_flags` flips on 278).
  The cause is confirmed ([check_context_member_filter.py](./check_context_member_filter.py)). With the cut build given the full build's stock set, 0 cells differ. The only route is the loader's ">= 60 bars" filter, which counts bars to the end of the cache. On that date it let in 69 young stocks (e.g. ADUR, PONY, SEPN) that had fewer than 60 bars yet. The stored block matches a fresh build. The largest gap is `ctx_sec_lower_high_share`:
  2.4% of rows differ by more than 0.01 sd, from bar-cache repairs made since the stored build.

**Start dependence ("start" test).** Build on a short recent history (what live keeps) and on all of it, then
compare the newest row.
- swing_30m: built from the live window (500 30m bars, about 38 sessions), only 4 daily features differ:
  `daily_ema_dist_50` up to 0.42 sd, `daily_rsi_14` 0.26, `daily_ema_dist_20` 0.05, and `daily_trend_state`
  flips once (MARA). With 2,000 bars (about 154 sessions) the largest gap is 0.003 sd. Live builds these
  from a separate 500-session daily history (`DAILY_HISTORY_SESSIONS`), so live matches training. Every
  other feature is identical.
- momentum_htf_1h: two years of history vs all of it, newest decision: no feature differs by 0.01 sd.

**Label reach vs fold embargo** ([audit_label_reach.py](./audit_label_reach.py)). Walk-forward folds train
only on sessions at least `embargo_sessions` before the test block. If a label needs prices further ahead,
the last training rows' labels contain test-period prices. That overlap inflates validation scores and steers
model and threshold choice. Pivot-style labels have no fixed horizon, so I built them on bars cut at a session
close and on all bars. Reach = how many sessions ahead the furthest-changed row needed.

| Unit | Label | Max reach (sessions) | Embargo |
|---|---|---|---|
| spy_daytrader | long/short_swing_label, mfe_up/down_atr (20 cuts) | 1 (same session) | 2 |
| swing_30m | target, soft_long/short_label (6 tickers x 5 cuts) | 1 (same session) | 4 |
| momentum_htf_1h | `piv_long` (HTF_PIV; 6 x 5 cuts) | 3 | 21 |
| momentum / Meta | L2_20, L1_20 (fixed 20 sessions) | 20 | 21 |

SPY's inner hyper-parameter split (`nested_hp_search`, the only caller) uses a 2-session embargo against labels
that end the same session. xsec units have no hyper-parameter search and no early stopping on the test fold.

**Stacking.** Meta reads momentum's and HTF's *out-of-fold* scores: each row's score comes from the fold model
whose training ended 21 sessions before that row's fold. Meta's folds use the same yearly starts, so a Meta
test row never sees a base model trained on its own period. Universe membership (1h clock: lagged close and
lagged 20-session dollar volume), the context liquid list (60 sessions before the month) and PIT sectors
(sessions strictly before the month) were read in code and are point-in-time.

**Meta earnings** ([audit_meta_earnings.py](./audit_meta_earnings.py),
[audit_meta_earnings_schedule.py](./audit_meta_earnings_schedule.py)). Report dates are recovered from the
bundle (session + days_to, session − days_since). The projection is last year's report closest to
date − 364 days (within ±21), + 364. Only 6% of rows miss the projection by more than 7 days, but those carry
the signal. Rank ICs are computed within each 16:00 decision, then averaged over sessions:

| days_to | rows | IC of the unknowable part vs y_L2_20 | vs 20-session return |
|---|---|---|---|
| 0–7 | 158k | +0.011 (t 2.7) | +0.024 (t 5.6) |
| 8–14 | 145k | +0.009 (t 2.3) | +0.023 (t 5.4) |
| 15–28 | 291k | −0.005 (t −1.6) | −0.008 (t −2.4) |
| 29–56 | 589k | −0.019 (t −8.3) | −0.026 (t −10.7) |
| 57–120 | 744k | −0.014 (t −7.3) | −0.027 (t −13.7) |

Inside about two weeks the date is normally announced, so that part is legitimately known. Past four weeks it
mostly isn't, and that is where the leak sits.

**Era markers** ([audit_coverage_markers.py](./audit_coverage_markers.py)). The non-null share of every model
and arm-X feature per calendar year, over the full bundles. A feature is flagged when its coverage spans more
than 0.5 across years holding at least 2% of rows. Flagged: Meta 26 (the 25 above + `ctx_mkt_regime_votes`),
momentum 21 (all `ctx_*`), swing_30m 1 (`ctx_mkt_regime_votes`, 27% in 2021), SPY 0. Per-year tables:
`out/coverage_by_year_<unit>.csv`.

## What changed

- [strategies/model_training/retrain/meta.py](../../strategies/model_training/retrain/meta.py): version
  `meta-ranker-retrain@3`. `days_to_earnings` and `days_since_earnings` are added to `DAY_EXCLUDE` and the
  docstring says why. 38 features (35 own + 3 stacked), config hash 0333631282d25b98.
- Kit: `bundles/meta_ranker` re-exported. Checked against the @2 bundle ([compare_meta_bundles.py](./compare_meta_bundles.py)): same 2,569,500 rows in the same order, the two columns gone, **0 other cells changed**. `code/meta.py` copied; `kit_manifest.json`
  Meta entry and `updates` note written. The @2 bundle is kept at
  `Data/retrain_kit/_archive/meta_ranker_v2_20261203`.
- Live code: unchanged. Live Meta still computes both columns. A model trained on @3 doesn't list them, so it
  doesn't read them.

## Not fixed: your call

**Update 2026-12-14:** items 1-3 below are done (history back to 2015/2016, context block from 2017, young names
counted as of each date). See [History backfill for the retrain](../history_backfill_2026-12-14/README.md).

1. **Era markers in Meta's day-level block (recommended next).** Fill history back to 2019:
   - Regime panel: build it for training from the research PIT cache (`bars_1d_sip_adj_pit`, ETFs from
     2016-01). First check it equals the live panel on the overlap. The research cache is dividend-adjusted SIP
     and the live 1d cache is mostly unadjusted IEX, so the HYG/IEI ratio and the volume z-scores may not match.
   - Macro calendar: run the rule-based calendar from 2019, with FOMC dates 2019–2021 from
     `intraday_state.fomc_statement_days`.

   Alternatives: start Meta's rows at 2022-01 (loses the 2020 and 2021 folds), or drop the day-level block.
2. **Momentum arm X context before mid-2019.** Build the context block from 2017 (the research cache starts
   2016-01), so the arm X vs base comparison isn't decided by a first fold with no context.
3. **Context loader filter.** `load_research_bars` keeps a stock with at least 60 bars counted to the end of the
   cache, so a young stock can join a sector's members before it has 60 bars. The effect is ≤0.04 sd on one
   date in four. The fix is to apply the filter as of each date.
4. **The deployed live Meta model** was trained on the date-mode `days_to_earnings` (same 120-day realized
   date). It is frozen exits-only until the retrain replaces it.

## Reproduce

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_units.py --unit swing_30m --cuts 16 --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_units.py --unit momentum_htf_1h --cuts 16 --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_regime.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_context_block.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/check_context_member_filter.py research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_label_reach.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_earnings.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_meta_earnings_schedule.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_coverage_markers.py --out research/training_leak_audit_2026-12-10/out
    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/compare_meta_bundles.py --out research/training_leak_audit_2026-12-10/out

Outputs (CSV/JSON) are in `out/`.

## Sources

- Travis L. Johnson and Eric C. So, "Time Will Tell: Information in the Timing of Scheduled Earnings News",
  *Journal of Financial and Quantitative Analysis* 53(6), 2431–2464, December 2018 (online 2018-10-05).
  DOI: [10.1017/S0022109018000492](https://doi.org/10.1017/S0022109018000492); accepted manuscript at
  [MIT DSpace](https://dspace.mit.edu/handle/1721.1/122364).
- Data/API: the retrain kit bundles (`Data/retrain_kit/cynolycus_retrain/bundles/*`); Yahoo Finance bulk
  earnings calendar (unofficial `query1.finance.yahoo.com/v1/finance/visualization` endpoint, via
  `signals/events/yahoo_earnings.py`) plus the shared yfinance earnings history as untimed fill; Alpaca daily
  bars (research PIT cache `Data/research/bars_1d_sip_adj_pit`, live 1d cache via `load_1d`) and the 1h/4h
  bars of the 1h-clock build; the 30m processed features of `Data/research/swing_30m_wide_20261203`; IEX
  1-minute SPY bars; the rule-based economic calendar (`signals/events/economic_calendar.py`: hard-coded FOMC
  dates 2022–2027, NFP first-Friday rule, rule-estimated CPI dates).
