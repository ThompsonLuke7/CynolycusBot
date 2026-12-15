# How many expiries do SPY options levels need? And do TA / options levels hold on 3 years of history? (2026-12-09)

**Question (user, 2026-12-09):** the live runner builds levels from 0–2 DTE, and the Amethyst page defaults to
"through Friday". Would the next 5 trading days be better than stopping at Friday, or would fewer expiries do? Does a
week behave differently from its single days, and has that changed over time? Use less data if it works as well.

**Label:** historical, 2023-03-01..2026-05-29. In-sample for the levels themselves, but no level test had used these
sessions before. The Oct–Nov 2026 sealed window is not touched. The 43 ES order-book holdout sessions are excluded
and stay unseen.

## Data

| Input | Source | Cost |
|---|---|---|
| 0–2 DTE ladder: ±45 strikes, open interest, full-day 1-minute quotes, 815 sessions | Databento `OPRA.PILLAR` (`definition`, `statistics`, `cbbo-1m`), [options_levels_2026-12-08](../options_levels_2026-12-08/README.md) | $26.93 |
| 3–4 DTE: same strikes, OI + 09:30–10:00 quotes, 815 sessions | same, tag `d34` | $4.15 |
| SPY 1-minute bars (regular session) | Alpaca SIP, `Data/research/minute_bars_sip_split` | free |
| SPY premarket bars 04:00–09:29 | Alpaca SIP, [`00_fetch_premarket.py`](./00_fetch_premarket.py) | free |
| SPY daily bars (prior high/low/close, ATR14) | Alpaca SIP, `Data/research/level_noise/spy_daily_raw.parquet` | free |

`01_scope_structure.py` and its two CSVs are superseded. They used the nightly IV-surface capture, which has SPY only
from 2026-12-07 (2 sessions).

**Open interest timing (checked 2026-12-10).** OPRA publishes OI once, at 06:30 ET. Before 2023-03-28 the backfill
stamps it 09:31 ET. Venues agree on every contract. The rebuild uses only OI received before 09:35 ET, the first
level mark. The only later messages in the whole history are post-close zeros on the 2023-07-03 and 2023-11-24 half
days, and both of those sessions are excluded as early closes.

## Method (frozen in [`03_preregistration.md`](./03_preregistration.md) at 2026-12-09 00:50 ET)

- **Levels** ([`02_history_levels.py`](./02_history_levels.py)), rebuilt every 5 minutes from 09:35 to 15:55 ET with
  the live code (`build_gamma_ladder` + `_core_levels_from_ladder`, ±4% strikes, magnet quantile 0.90):
  - IV for 0–2 DTE comes from the mid at each mark.
  - IV for 3–4 DTE comes from the 09:45 mid, held fixed.
  - Parity with the live runner on the check days: call wall 98%, put wall 92%, nearest magnet 92%. IV solver error
    below 3e-7.
- **Scopes:**
  - D0 = same-day expiry;
  - D01 and D012 (D012 is the live runner);
  - D5 = next 5 trading weekdays;
  - WEEK = through Friday, the page default. On Wednesday WEEK equals D012, on Thursday D01, on Friday D0.
- **TA levels:**
  - prior high, low and close;
  - premarket high and low;
  - opening-range high and low (from 10:00).
- **Test** ([`04_tests.py`](./04_tests.py)). It reuses the noise-filter study's chosen rule:
  - **Visit rule:** 1-minute closes, band 0.05 ATR. An event ends 0.10 ATR away. Events start 10:00–15:30.
  - **Held vs broke:** held = the first close 0.10 ATR back on the approach side.
  - **Fake levels:** 3 copies of the day's whole level set, each shifted ±0.15–0.50 ATR.
  - **Dwell:** time spent near a level vs its mirror image around the 10:00 price.
  - Interpretation, fixed before the run: for an options scope, "mirror within 2 bands of a real level" means a TA
    level or a level of the same scope.

## Results (single run 2026-12-10 01:40 ET; [`outputs/stdout_04.txt`](./outputs/stdout_04.txt))

- **Sample:** 764 sessions. Excluded: 43 holdout sessions and 8 early closes; none lacked ATR.
- **Events:** 162,740 visit events (real and fake); 1.4% were still open at the close.
- **Base rate:** real and shifted fake levels both "hold" about 62% of the time. That is geometry (an event starts on
  the approach side), not a level effect. Only the difference counts.

### Primary hypotheses (pre-registered, Holm over 4)

| Test | Real − fake | 95% interval | MDE80 | Verdict |
|---|---|---|---|---|
| H1 TA levels (prior H/L/C, premarket H/L, opening range) | −1.0 pp | [−2.2, +0.1] | 1.6 | **Doesn't work** |
| H2 options levels, D012 (live runner) | +0.9 pp | [−0.3, +2.0] | 1.7 | **Doesn't work** |
| H3 TA within 0.10 ATR of a D012 options level | −0.4 pp | [−1.9, +1.1] | 2.2 | **Doesn't work** |
| H4 dwell near D012 levels vs mirror | −0.5 pp | [−1.3, +0.3] | 1.2 | **Doesn't work** |

"Doesn't work" here means the interval rules out the smallest effect worth trading: +3 pp for H1–H3 and +1 pp for
H4. The test could see effects of about 1.6 pp. At 1-minute resolution, over three years, price does not
bounce off these levels more than off the same set of lines moved a quarter ATR away. It does not dwell near them
more than near their mirror image either.

### How many expiries? (secondary, decision rules fixed in the pre-registration)

| Scope | Events/day | Excess vs fake | Minus D012 (paired) | Same call wall as D012 |
|---|---|---|---|---|
| D0 (same-day only) | 13.7 | **+1.9 [+0.7, +3.0]** | **+1.0 [+0.1, +1.7]** | 77% |
| D01 | 12.7 | +1.1 [−0.1, +2.2] | +0.2 [−0.4, +0.8] | 90% |
| D012 (live) | 12.0 | +0.9 [−0.3, +2.1] | — | 100% |
| D5 (next 5 days) | 11.1 | +1.0 [−0.2, +2.3] | +0.1 [−0.5, +0.7] | 88% |
| WEEK (through Friday) | 11.5 | +1.1 [−0.1, +2.2] | +0.2 [−0.4, +0.8] | 88% |

- **More expiries do not help.** D5 and WEEK match D012 within ±0.7 pp, and so does their dwell. The pre-registered
  "more helps" rule fails.
- **Fewer are enough.** D01 meets the "fewer is enough" rule: within 2 pp of D012 on hold and on dwell, with a
  paired interval that includes 0.
- **Same-day only is slightly better** (exploratory follow-up, [`outputs/stdout_05_d0_robustness.txt`](./outputs/stdout_05_d0_robustness.txt)):
  - D0 is the only scope whose interval clears zero: one-sided p 0.0015, or 0.007 after correcting for five scopes.
  - It is positive in every year (2023 +0.7, 2024 +0.9, 2025 +3.5, 2026H1 +1.9) and on every weekday (+0.8 to
    +3.2).
  - It is still below the +3 pp tradeable floor. A +1.9 pp edge on a ±0.10 ATR bracket is worth roughly $0.02 per
    SPY share per event, before costs.
  - Verdict: **can't tell yet if it's tradeable.** It is small, consistent and looks real, and it needs forward
    confirmation.
- **Week vs its days (structure).** The Friday expiry carries a large block of near-spot gamma all week: 31% on
  Monday, 36% Tuesday, 41% Wednesday, 47% Thursday and 69% on Friday itself. Same-day expiries carry 36–41% Monday
  to Thursday. On Monday and Tuesday D012 leaves the Friday expiry out, which is why WEEK and D5 pick a different
  call wall on about 12% of marks. Including it does not change how price behaves at the levels.
- **Over time.** The same-day share of near-spot gamma rose from 41% (2023) to 46% (2025) and 45% (2026H1); the
  other expiries' shares are stable. The D0 edge is larger in 2025–26 than in 2023–24, but each year alone is too
  small to call a trend.
- **Descriptive** (D012, real − fake): by year +0.4 / +0.4 / +1.9 / +0.2. By gamma sign at the mark, negative +1.2
  vs positive +0.5, the opposite of "positive gamma pins", and both are small. TA is −2 to +1 in every split.

### What this means

- **Data scope:** less data is fine. D01 does everything D012 does, and same-day only (D0) is as good or slightly
  better. There is no reason to buy or stream days 3–5 for intraday levels. The page's "through Friday" view is a
  fine picture of where the big weekly open interest sits, but it is not a better level set.
- **The levels:** the bigger finding is that the visual "price respects the levels" impression does not survive a
  fair comparison at this resolution. Price touches and reverses at *any* line near it about 62% of the time.
  This agrees with the 62-day noise-filter study ([level_noise_2026-12-08](../level_noise_2026-12-08/README.md)) and
  rules out the confluence part of the ES study's TA+OPT+wall lead
  ([es_book_levels_2026-12-06](../es_book_levels_2026-12-06/README.md)): TA+OPT without a wall is −0.4 pp here.

### Next testable variants

1. **The order-book wall is the one untested piece of the confluence lead.** TA+OPT+wall had 33 of 34 holds (+12.5 pp,
   exploratory, 62 sessions). Since TA+OPT alone is null on 764 sessions, any edge must come from the wall. Test it
   on the ES holdout under the absorption pre-registration (7 of 43 sessions bought).
2. **D0 confirmation needs a new sample, and forward data is too slow.** The D0 standard error is about 0.6 pp on
   764 sessions. Confirming +1.9 pp at 80% power takes about 600 sessions, roughly 2.4 years of forward data. The
   faster route is an out-of-sample replication on 2016–2022, when SPY already had same-day expiries (Wednesday and
   Friday from 2016, Monday from about 2018).
   - Free quote, 24 sampled Mon/Wed/Fri sessions ([`outputs/d0_old_quote.txt`](./outputs/d0_old_quote.txt)): 20 had
     a same-day listing, at about $0.0094 per session for OI plus full-day 1-minute quotes.
   - About 870 such sessions would cost about $8, which fits the ~$11.50 of free credit left.
   - The same credit could instead buy about 10 more ES holdout sessions (variant 1), so this is the user's call.
   - Meanwhile, log D0 levels next to D012 in the nightly level-fade shadow at no cost.
3. **Bounce size instead of hold rate.** Options need bigger moves than ±0.10 ATR. Does price travel further (0.3–0.5
   ATR) from D0 levels than from fakes before breaking 0.10 ATR? Pre-register it on forward sessions, not on these
   764.

## Why the levels look respected but test null (2026-12-14, exploratory; [`06_explain.py`](./06_explain.py), [`outputs/stdout_06_explain.txt`](./outputs/stdout_06_explain.txt))

Data: the 764 sessions above. [`05_event_table.py`](./05_event_table.py) rebuilds the frozen test's events exactly:
TA 178/178 identical on a 5-session check, and options 230/230 with the same hold rate. It adds the level price, the
entry and exit, and context known at the touch.

1. **The ~62% "bounce" is the starting position, not the level.**
   - A touch is counted when a close lands inside the band, and it lands on the approach side.
   - So the hold barrier (0.10 ATR back) is closer than the break barrier (0.10 ATR through).
   - A coin-flip walk from those same entry points reaches the hold side first 64.2% of the time for real levels and
     63.7% for fake lines.
   - The actual rates are 62.0% (real) and 62.1% (fake): about 2 pp *below* a pure random walk, for both.
2. **The day decides, not the line.**
   - A session's real-level hold rate tracks its fake-line hold rate (correlation +0.55 over 664 sessions).
   - On the quarter of sessions where fake lines held least, real levels held 53% and fakes 49%.
   - Where fake lines held most, real levels held 70% and fakes 78%.
   - Choppy days make every line look respected, and trend days break every line.
3. **Fading every touch loses the cost.** Entry at the touch, exit at the barrier, $0.02/share round trip:
   - real levels: −$0.017/share [−0.030, −0.003] (gross +$0.003);
   - fake lines: −$0.011/share [−0.023, +0.001] (gross +$0.009);
   - next-minute-open fills give the same: −$0.017 and −$0.011.

**Dates that test it** (rule: the sessions with the best, median and worst real-level hold rate, at least 15 real
touches each; every chart draws the real levels solid and fake copy 1 dashed, with each touch marked):

| Session | Real levels held | Fake lines held | Chart |
|---|---|---|---|
| 2024-02-08 (real levels' best) | 27/29 = 93% | 26/28 = 93% | [`explain_2024-02-08.png`](./outputs/plots/explain_2024-02-08.png) |
| 2023-03-14 (median) | 23/37 = 62% | 60/100 = 60% | [`explain_2023-03-14.png`](./outputs/plots/explain_2023-03-14.png) |
| 2025-04-28 (real levels' worst) | 4/18 = 22% | 6/15 = 40% | [`explain_2025-04-28.png`](./outputs/plots/explain_2025-04-28.png) |
| 2026-12-08 (the user's annotated chart; live 0–2 DTE levels) | 8/19 = 42% | 11/15 = 73% | [`explain_2026-12-08.png`](./outputs/plots/explain_2026-12-08.png) |

- **The other top-5 real-level days had fakes nearly as good:**
  - 2024-03-13: 93% real vs 74% fake;
  - 2023-05-16: 91% vs 89%;
  - 2023-09-05: 90% vs 84%;
  - 2026-04-06: 89% vs 73%.
- **The bottom 5 had fakes better:**
  - 2023-12-04: 29% vs 70%;
  - 2023-10-17: 29% vs 68%;
  - 2024-07-18: 26% vs 51%;
  - 2023-03-03: 27% vs 44%.
- Ranking days by the real rate picks real-rate extremes, so the fakes sit closer to average on both ends. This is
  regression to the mean, not a sign that levels hurt.

## Do levels work in some contexts? (2026-12-14, exploratory; [`07_context_splits.py`](./07_context_splits.py), [`outputs/stdout_07_context.txt`](./outputs/stdout_07_context.txt))

- **Contexts tested:** 48 level-trading contexts:
  - first touch vs retest, approach speed, time of day;
  - quiet vs wide day, trended into the level vs away;
  - confluence count (0, 1, 2+ other lines within 0.25 ATR; TA and options both near);
  - the seven TA types, options level, call wall, put wall and magnet (0–2 DTE and same-day);
  - strike open interest, gamma sign, approach volume;
  - approaching at the day's extreme, VWAP side, weekday.
- **Rule set before reading:** real − fake must be above 0 in 2023–24 *and* 2025–26, with the 2025–26 interval
  above 0. Tercile cuts come from 2023–24 only.
- **Result:** no context beat the fake lines on 2023–24 (0 of 48 intervals above 0).
  - The one context that passed on 2025–26 is "options level" as a group: +0.5 then +1.9 [+0.4, +3.6]. That is the
    same small same-day effect found above, not a new pattern.
  - All effects are within ±3 pp.
- **The fade P&L moves with the period, not the context.**
  - Across contexts, real-level fades net −$0.07 to +$0.02/share in 2023–24 and −$0.05 to +$0.08 in 2025–26.
  - Overall: real −$0.033 and fake −$0.024 in 2023–24; real +$0.003 and fake +$0.006 in 2025–26.
  - Touches mean-reverted a little more in 2025–26 at every line. That is a market-period effect, not a level
    effect.

## Machine learning: Colab unit `spy_levels` (set up 2026-12-14; pre-registered in [`08_ml_preregistration.md`](./08_ml_preregistration.md))

- **What it asks.** Can a model using every context above, plus the shared market context block (breadth, weak
  sectors, regime votes), pick level touches worth fading? Three outcomes are possible:
  - it beats the same model trained on fake lines (a level edge);
  - it only matches it (a context or mean-reversion edge, levels irrelevant);
  - it finds nothing.
- **How.** XGBoost with a fixed recipe:
  - three models: R on real touches, F on fake touches, and R's twin T with shuffled labels;
  - quarterly walk-forward, 2024Q1..2025Q4, with a 2026 holdout read once;
  - a pick threshold set only from earlier folds;
  - net $/share after $0.02.
- **Verdicts:** fixed in the pre-registration. Size check: MDE about $0.045/share.
- **Where.** `strategies/model_training/retrain/levels.py` is unit 5 of the unified retrain kit, with tests in
  `retrain/tests/test_levels_unit.py`.
  - The bundle is `Data/retrain_kit/cynolycus_retrain/bundles/spy_levels/` (66,755 events, 8 MB).
  - A local smoke run (3 folds, 20 trees) passed as a code check. Its numbers were not read.
- **How to run in Colab:**
  1. In `MyDrive/cynolycus_retrain/`, replace `code/`, `retrain_all.ipynb` and `kit_manifest.json`, and add
     `bundles/spy_levels/`. The other units' bundles are not needed for this unit.
  2. Open `retrain_all.ipynb`. In the settings cell, set `ENABLED = ['spy_levels']`. A standard CPU runtime is enough.
  3. Run all. Download `results/results_spy_levels.tar`.
  4. Import it with `PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.import_results results_spy_levels.tar`.

## Data bought vs already owned for the level studies (as of 2026-12-11)

| Data | Used for | Bought / free | Cost |
|---|---|---|---|
| ES order book (MBO), 69 sessions: 62 study + 7 holdout | ES walls at levels ([es_book_levels](../es_book_levels_2026-12-06/README.md)) | bought, Databento `GLBX.MDP3` | $79.69 |
| SPY options ladder 0–2 DTE, 835 sessions (815 history + check days) | options levels, this study | bought, Databento `OPRA.PILLAR` | $26.93 |
| SPY options 3–4 DTE, 815 sessions | D5 / WEEK scopes | bought | $4.15 |
| SPY options on 85 FOMC days | FOMC straddle | bought | $0.82 |
| ES 1-minute bars on FOMC days 2010–2026 | FOMC reaction | bought, `GLBX.MDP3` `ohlcv-1m` | $1.91 |
| SPY 1-minute bars 2016+, premarket, daily; SIP trades and quotes for 216 sessions | TA levels, events, outcomes | free (Alpaca SIP) | $0 |
| Live Amethyst ladders since 2026-06-12, Schwab book recorder since 12-03, Schwab futures level one | rebuild check, live pages | free (Schwab) | $0 |
| FOMC statements, FRED, VIX | FOMC study | free | $0 |

Total spend: $113.49 of the $125 free credit.

**Live futures depth (user questions, 2026-12-09).**

- **Databento.** Live CME Globex data needs a subscription plan. The Standard plan is listed at $199/month after the
  2026-06-22 price update, up from $179. Databento's docs say the CME personal-use license is included in Standard
  for up to 2 devices. Confirm on the pricing page before buying.
  ([Databento: Introducing new CME pricing plans](https://databento.com/blog/introducing-new-cme-pricing-plans);
  [Databento: Updates to subscription pricing](https://databento.com/blog/updates-to-subscription-pricing);
  [Databento live data guide](https://databento.com/docs/portal/live-data).)
- **Schwab.** The streamer exposes order books only for NYSE, Nasdaq and options (`NYSE_BOOK`, `NASDAQ_BOOK`,
  `OPTIONS_BOOK`). For futures it has level one and charts only (`LEVELONE_FUTURES`, `CHART_FUTURES`).
  ([schwab-py Streaming Client docs](https://schwab-py.readthedocs.io/en/latest/streaming.html).)
  - Our 2026-12-07 probe of a futures book got code 11, "Service not available".
  - Futures-account approval is unlikely to add a service the API does not define. A one-time re-probe after
    approval is free and worth doing.

## Sources

- Data/API: Databento `OPRA.PILLAR` historical API (`definition`, `statistics` stat_type 9 open interest,
  `cbbo-1m`); Databento documentation, [OPRA Pillar dataset](https://databento.com/docs/datasets/opra-pillar) and
  [statistics schema](https://databento.com/docs/schemas-and-data-formats/statistics) (accessed 2026-12-08).
- Data/API: Alpaca Market Data API, SIP 1-minute and daily SPY bars.
- Databento, "Introducing new CME pricing plans" (blog), https://databento.com/blog/introducing-new-cme-pricing-plans
  (date not checked); Databento, "Updates to subscription pricing" (blog),
  https://databento.com/blog/updates-to-subscription-pricing (price change effective 2026-06-22); Databento, "Live data
  guide", https://databento.com/docs/portal/live-data (accessed 2026-12-10). The plan-to-price mapping for the $1,750
  and $4,500 rates was not confirmed.
- schwab-py (Alex Golec), "Streaming Client" documentation, https://schwab-py.readthedocs.io/en/latest/streaming.html
  (accessed 2026-12-10; third-party wrapper documentation, not Schwab's own API reference).
