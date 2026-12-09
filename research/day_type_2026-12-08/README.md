# What makes a chop day, and can it be called by 10:00? (2026-12-08)

**Question (user, 12-07 night).** X4 (`research/level_confluence_trades_2026-12-07`) found that the day type
decides credit-spread results: chop days paid +$22 per spread, while on trend days the side facing the move lost
−$33. Can volatility, breadth, regime, cross-asset, calendar and news data call the day type at the moment of the
trade, and update it during the day (for example, at a 14:00 FOMC decision)?

## Plan (fixed 2026-12-08 ~01:20 ET, before any result below was computed)

**Data.** The panel (`01_panel.py`, `Data/research/day_type/panel_clock.parquet`) has one row per SPY session and
30-minute clock (10:00..15:30). It covers 2016-02..2026-12-07. Oct–Nov 2026 is sealed and dropped.

**Splits.**
- Fit: 2016–2023, 1,975 sessions.
- Check: 2024–2025, 496 sessions.
- Test: 2026 excluding Oct–Nov, 192 sessions. These include the 61 X3 spread sessions.

**Targets**, measured from the clock price to the close:
- `rest_tr`, the trend ratio: |close − clock price| / rest-of-day range, where 1 means one-way and 0 means it came
  back.
- `rest_move_atr`: |close − clock price| / ATR20. This is what settles a 0DTE spread held to expiry.

**1. Screen.** For each feature at the 10:00 clock, the Spearman correlation with both targets in each period.
- A feature "holds up" if its sign is the same in all three periods and its check-period correlation is at least
  0.05 in size.
- This is descriptive: about 45 features are screened.

**2. Models.** Fit once on 2016–2023 with fixed settings (ridge alpha 1, logistic C 1), on all clocks plus minutes
left. No tuning on the check or test periods.
- M0: the frozen intraday range model's forecast alone (baseline).
- M1: ridge for log rest_move_atr, and logistic for chop vs trend (bottom vs top third of rest_tr in the fit
  period), on features available since 2016.
- M2: M1 plus the nervous-system regime z-scores, fit on 2020-07..2023.
- Metrics: Spearman of the prediction with rest_move_atr, and AUC for chop vs trend, in the check and test
  periods, at 10:00, 12:00 and 14:00.

**3. Spread bridge** (the decision that matters). For every X3 spread, use M1's prediction at the latest clock at
or before entry. Compute cushion ratio = distance to the short strike (ATR) / predicted rest-of-day move (ATR).
- Primary: spreads above vs below the median cushion ratio. The statistic is the difference in $ per spread,
  95% range clustered by session.
- Secondary: M1's chop probability, median split.

**4. Intraday update.** FOMC days vs other days: the morning range and the rest-of-day range and trend ratio
from 14:00. Also X3 spread results by entry hour × day type.

**5. News** (`03_news.py`; the archive is dense only from 2026-06). For June–Sept and December 2026 sessions:
- overnight and prior-day news counts (all, macro, SPY/QQQ-tagged, keyword groups);
- high-importance economic releases that day;
- correlation with the day's targets;
- the headlines behind each X3 trend and chop day.

**Verdict rule.**
- "Works": test AUC ≥ 0.60 with a range excluding 0.50, and the primary spread split's range excluding 0.
- "Doesn't work": test AUC range includes 0.50 and its upper end is below 0.60.
- Otherwise, can't tell yet.

## Results

**Headline.**
- The data can partly forecast how far SPY travels for the rest of the day (the size).
- None of it forecasts whether the day chops back or runs one way (the shape).
- For a spread held to expiry, the size matters, but the option premium already charges for it.

**1. Screen at 10:00** (`outputs/screen_10am.csv`).

Rest-of-day net move (size): 17 of 48 features hold up in all three periods. Correlations are given as
2016–23 / 2024–25 / 2026 test:

| Feature | Correlation |
|---|---|
| Frozen range-model forecast | +0.23 / +0.21 / +0.33 |
| Range so far | +0.20 / +0.19 / +0.28 |
| Realised vol so far vs normal | +0.18 / +0.20 / +0.24 |
| VIX vs realised vol | +0.12 / +0.22 / +0.23 |
| Premarket range | +0.20 / +0.21 / +0.16 |
| Nervous-system breadth | −0.15 / −0.17 / −0.15 (weak breadth, bigger move) |
| VIX/VIX3M (inverted term structure, bigger move) | +0.14 / +0.15 / +0.14 |
| VVIX | +0.12 / +0.12 / +0.12 |
| VIX level | +0.12 / +0.09 / +0.17 |

- Rest-of-day trend ratio (shape): 4 of 48 hold up, none above 0.15 in size: prior day chop, month-end, oil move,
  SPX move.
- VIX, VIX9D, VIX3M, VVIX, NYSE breadth, dollar, rates, credit and sector dispersion all say something about size
  and essentially nothing about shape.

**2. Models** (fit 2016–23 only).

Chop-vs-trend AUC for M1, as 2024–25 / 2026 test:

| Clock | AUC |
|---|---|
| 10:00 | 0.53 [0.46, 0.59] / 0.51 [0.41, 0.62] |
| 12:00 | 0.54 / 0.48 |
| 14:00 | 0.53 / 0.51 |

- M2, which adds the regime z-scores: 0.49–0.50 / 0.51–0.61.
- **Verdict on the shape: doesn't work.** On the 496 check-period sessions the AUC range stays below 0.60. The
  test-period ranges are wider, but none of their central values clears 0.53 except one M2 cell (0.61 at 12:00,
  0.49 in the check period).
- Net-move size correlation for M1: 0.25–0.28 in 2024–25 and 0.25–0.42 in the test. The frozen range model alone
  gets 0.21–0.44, so the extra features add almost nothing to it.

**3. Spread bridge** (X3, 493 spreads on 61 sessions, all in the test period).

| Split | Difference [95%] | Verdict |
|---|---|---|
| Cushion ÷ predicted move, high minus low | −6.6 [−17.1, +4.0] $/spread | Wrong sign, can't tell |
| Chop probability, high minus low | +2.3 [−12.5, +17.2] $/spread | Can't tell |

- Likely reason: credits are larger on days the market expects bigger moves, so knowing a day will be big only
  pays when the forecast beats the option price.
- **Next variant:** compare our rest-of-day move forecast with the 0DTE at-the-money straddle at the clock (the
  move the market charges for). Sell only when the forecast is below it.
  - Data: SPY OPRA bars exist from 2024-02, giving about 600 sessions outside the sealed window.

**4. Intraday update.**

| 10-year panel | Range 09:30–14:00 | Range after 14:00 | Net move after 14:00 | Trend ratio after 14:00 |
|---|---|---|---|---|
| FOMC days (84) | 0.53 ATR | 1.08 ATR | 0.57 ATR | 0.46 |
| Other days (2,579) | 0.76 ATR | 0.45 ATR | 0.23 ATR | 0.46 |

- FOMC days with a choppy morning (38) still moved 0.62 ATR after 14:00.
- The user's example (chop until the decision, then a move) is real and scheduled, so it can be planned for: no
  0DTE spread held through 14:00 on FOMC days. In X3 the two FOMC days lost $888 (−$27.7 per spread).
- The trend ratio after 14:00 is the same as on other days. The decision brings size, not a direction you can
  call.
- Across 10 years, FOMC and jobs-report days are not more often one-way days: trend share 36–37% vs 39% on
  other days. They are bigger days: full-day range 1.19 / 1.03 ATR vs 0.89.
- X3 spreads by entry hour on chop days: +$31 (10–11), +$21, +$16, +$10, +$9 (14–15:30). They paid all day,
  smaller later as there is less time value left. On trend days: −$18 at 10–11 and −$19 at 14–15:30, with the
  midday hours positive.

**5. News** (`03_news.py`, 90 sessions June–Sept and December 2026). A correlation needs to be about 0.21 in size
to stand out from noise.
- The archive is ticker-focused. Macro and index headlines appear in volume only from about September 2026, and
  most of those days are in the sealed Oct–Nov window.
- Raw overnight counts correlate at −0.13 to −0.23 with the rest-of-day move: more news, smaller move. That is the
  opposite of what one would expect. The archive-growth-adjusted versions exist on only 26 sessions.
- Treat both as noise until more days accumulate: 9 of 19 features cross the line, but they are the same few
  counts repeated in raw and relative form.
- High-importance releases (TradingView) that day:
  - Trend 20, chop 13 of 50 release days, vs trend 10, chop 16 of 40 other days (Fisher p = 0.12).
  - X3 spreads: +$6.8 on release days vs +$13.7 on other days (ranges overlap).
  - 6 of the 8 most one-way X3 days had a release: ISM ×3, JOLTS, FOMC ×2.

## What this means

- **What separates a chop day from a trend day is not visible by 10:00 in any data we hold**: volatility,
  breadth, regime, cross-asset, calendar, or overnight news counts. Intraday direction persistence is close to a
  coin flip, as E5 also found.
- **Usable now:**
  1. Size forecasts (the range model, VIX/VIX3M, premarket range, breadth).
  2. Scheduled-event rules: don't hold a 0DTE spread through FOMC; treat release days as bigger-move days.
  3. Chop days pay all day, so entries need not stop at 11:00.
- **Next testable variant:** forecast move vs straddle-implied move (above). Add a forward log of the user's
  discretionary chop calls with timestamps, so we can measure whether people call chop better than the data.

## Sources

No external papers. Data/API:
- Schwab `/pricehistory` daily `$VIX`, `$VIX9D`, `$VIX3M`, `$VVIX`, `$ADD`, `$TRIN`, `$SPX`, cached in
  `Data/research/day_type/raw/schwab_daily_indices_20261208.parquet`. `$VIX1D` has only 7 rows, so it is unused.
- Alpaca SIP 5-minute SPY/VIXY bars (research caches plus a 2026-12-07 fetch) and SPY extended-hours bars.
- The regime panel (`Data/research/regime_40y/panel_20261207T2252.parquet`) and the nervous-system daily regime.
- Yahoo earnings events, the internal news archive (`news_records.parquet`), and the TradingView economic calendar
  (2026-05-22+).
- The frozen `intraday-range-ols@1` model.

## Round 2 plan (fixed 2026-12-08 ~01:45 ET, before any result of 04/05 was computed)

**X6: published and practitioner claims** (`04_claims_events.py`). Same panel. Each claim is tested on 2016–2025
and on 2026 (excluding Oct–Nov) separately. None of them was fit here.

| Claim | Feature, as known at its clock | Predicted direction |
|---|---|---|
| Market Profile: a narrow initial balance leads to a trend day | 09:30–10:30 range ÷ its 20-session average, at 10:30 | narrower → higher rest-of-day trend ratio |
| Open drive leads to a trend day | first-30-minute trend ratio ≥ 0.8, at 10:00 | higher rest-of-day trend ratio |
| Price stuck inside the opening range means a range day | no break of the 09:30–10:00 range by 11:00, at 11:00 | lower rest-of-day trend ratio |
| VWAP one-sidedness means a trend day | ≥ 90% of 5-minute closes 09:30–11:00 on one side of VWAP, at 11:00 | higher rest-of-day trend ratio |
| Crabel: NR7 / NR4 / inside day leads to a bigger, one-way day | prior-session patterns, at 10:00 | higher day range and rest-of-day trend ratio |
| Gao, Han, Li & Zhou (2018) | prior close → 10:00 return predicts the 15:30–16:00 return | positive slope |
| Baltussen, Da, Lammers & Martens (2021) | prior close → 15:30 return predicts the 15:30–16:00 return | positive slope |

**Verdict rule for each claim.**
- "Holds" if the predicted sign shows on 2016–2025 with a 95% range excluding zero, and the same sign shows on
  2026.
- Each claim is also checked against the rest-of-day net move (size).

**X7: scheduled releases.** FRED release dates for CPI, jobs report, PCE, GDP, retail sales, JOLTS and PPI, plus
the exact FOMC list, 2016–2026 (excluding Oct–Nov 2026). For each event type vs days with no event:
- full-day range and rest-of-day net move from 10:00, in ATR;
- trend-day and chop-day shares.

This is descriptive: it shows which knowable days are bigger days.

**X8: end of day and next-day expiry** (`05_eod_next_day.py`). X3 spreads by entry hour:
- the same-day spread held to expiry: credit, $ per spread, return on risk, worst loss;
- the same spread on the next-day expiry, held to that expiry. This means holding overnight, priced at the
  next session's close.

It is compared hour by hour. The question: does next-day expiry beat late same-day spreads after 13:00, the SPY
day trader's existing cutoff?

## Round 2 results (run 2026-12-08 01:45–01:47 ET)

### X6: published and practitioner day-type claims. Verdict: none works for the rest of the day

"Rest-of-day trend ratio" is the shape target. 95% ranges are session-block bootstraps.

| Claim | 2016–2025 effect on rest-of-day trend ratio | 2026 | Verdict |
|---|---|---|---|
| Narrow initial balance → trend | rho +0.004 [−0.035, +0.044] | +0.013 | Doesn't work. Wrong sign for size: a narrow IB means a *smaller* rest move (rho +0.23 with IB width). |
| Open drive (first 30 min one-way) → trend | −0.001 [−0.035, +0.032] | +0.041 [−0.04, +0.12] | Doesn't work for the rest of the day. |
| Inside opening range until 11:00 → range day | −0.004 [−0.049, +0.041] | −0.029 | Doesn't work. |
| One side of VWAP 09:30–11:00 → trend | −0.003 [−0.028, +0.022] | −0.041 | Doesn't work. |
| Crabel NR7 / NR4 → bigger, one-way day | −0.008 / +0.002 | +0.024 / −0.001 | Doesn't work. NR7 predicts a *smaller* rest move (−0.079 ATR [−0.121, −0.037]). |
| Prior inside day → trend | −0.008 | +0.031 | Doesn't work. |

**Why practitioners see these patterns:**
- Open-drive days are trend days 51% of the time vs 37% otherwise (2026: 66% vs 30%). VWAP-one-sided days are
  54% vs 35%.
- But this is the *full-day* label: the morning move already counts toward it. From the moment the pattern is
  visible, the rest of the day is no more one-way than any other day.
- So "it was a trend day" is true after the fact, but the signal arrives too late to trade the remaining move.

**Intraday momentum (the last 30 minutes follow the morning).** Gao, Han, Li & Zhou (2018) and Baltussen et al.
(2021) find this.
- 2016–2020 reproduces it: slope +0.050 (t 3.8).
- 2021–2025 reverses it: slope −0.027 (t −2.5).
- 2026 is flat: slope +0.004 (t 0.2).
- The open → 15:30 version (Baltussen) is +0.031 (t 3.3) in 2016–2020 and zero since.

Verdict: doesn't work in the current market. It worked before 2021. A plausible cause, not tested: the 0DTE
volume boom and changed dealer hedging (Cboe and SpotGamma discuss this, see Sources).

### X7: scheduled releases. FOMC and PCE/GDP/jobs days are bigger days; CPI is not, once the open is past

2016–2026, excluding Oct–Nov 2026. The rest-of-day move runs from 10:00, in ATR20.

| Day type | Days | Full-day range | Rest-of-day move | Gap | Trend share | Chop share |
|---|---|---|---|---|---|---|
| FOMC | 84 | 1.19 | **0.59** | 0.26 | 36% | 30% |
| PCE | 126 | 0.98 | 0.50 | 0.36 | 41% | 24% |
| GDP | 125 | 0.99 | 0.48 | 0.34 | 42% | 27% |
| Jobs report | 125 | 1.01 | 0.46 | 0.42 | 38% | 29% |
| PPI | 133 | 0.94 | 0.46 | 0.33 | 44% | 22% |
| Retail sales | 134 | 0.86 | 0.41 | 0.34 | 47% | 29% |
| No listed event | 1,763 | 0.88 | 0.41 | 0.35 | 39% | 31% |
| CPI | 132 | 0.93 | 0.40 | 0.43 | 36% | 32% |
| JOLTS | 129 | 0.88 | 0.37 | 0.32 | 33% | 37% |

- **FOMC is the one big scheduled day:** the rest-of-day move is 45% above normal, and nearly all of it comes
  after 14:00 (round 1: 1.08 vs 0.45 ATR).
- The 08:30 releases (CPI, jobs report) mostly show up in the gap, not after 10:00.
- No event type shifts the trend/chop *shape* much. Days differ in size, not shape.

**Built from this:** `signals/market_regime/scheduled_events.py`.
- Read-only: every module can ask what scheduled events today holds and how many minutes until the next big one.
- Tiers: big = FOMC; elevated = PCE, GDP, jobs report, PPI; listed = everything else.
- The source is the TradingView calendar. A nightly refresh is now step 9b2 of `scripts/nightly_market_data.sh`.
- Not wired into any order policy yet.

### X8: late-day same-day spreads vs next-day expiry. Verdict: late same-day spreads stop paying after 14:00; next-day expiry can't tell yet

X3 spread entries (SPY, 61 sessions with ladders, 2026-06..12, excluding Oct–Nov). $ per 1-wide spread.

| Entry hour | Same-day: credit | $ / spread [95%] | Win | Next-day expiry held overnight: credit | $ / spread [95%] | Win |
|---|---|---|---|---|---|---|
| 10–11 | 0.33 | +13.2 [+3.6, +22.8] | 88% | 0.59 | +4.7 [−12.6, +22.1] | 72% |
| 11–12 | 0.24 | +7.7 [−9.4, +24.7] | 90% | 0.55 | +13.1 [−12.0, +38.3] | 80% |
| 12–13 | 0.22 | +14.7 [+7.0, +22.4] | 93% | 0.54 | −8.4 [−33.9, +17.1] | 67% |
| 13–14 | 0.18 | +7.7 [−8.3, +23.7] | 93% | 0.54 | −9.9 [−36.0, +16.3] | 61% |
| 14–15:30 | 0.18 | **−5.6** [−18.8, +7.6] | 84% | 0.56 | +17.3 [−5.5, +40.1] | 79% |

- **Same-day credit falls by half from 10:00 to 13:00, but the worst loss stays about −$185.** After 14:00 the
  average turns negative.
- Next-day expiry minus same-day, same entry:
  - 13:00 or later: **+$6.5** [−17.8, +30.9]. Can't tell yet: 116 entries so far. Telling a $6 difference apart
    needs about 14× more, ≈ 1,600 entries. The history purchase below would give roughly that many.
  - Before 13:00: −$7.4 [−22.9, +8.1].
- **The SPY day trader's 13:00 switch to next-day options points the right way**, but this sample doesn't prove
  it. Holding overnight adds gap risk that a single session of same-day spreads doesn't carry.
- Small sample: 61 sessions, all from one market period (2026 H2). See the data plan below.

### Data plan (costs from Databento's free `get_cost`, 2026-12-08; nothing bought)

- The ladder needs only 0–2 DTE expiries and ±40 strikes (≈ 486 SPY contracts per day). Requesting just those
  contracts by raw symbol costs **≈ $0.03 per day** for open interest plus definitions (quoted on 2023-06-15,
  2024-08-05 and 2025-03-12). The whole SPY chain costs $0.49–0.58.
- One-minute quotes (`cbbo-1m`) for the same contracts cost ≈ $0.03 per day. SPXW open interest for the same
  ladder costs ≈ $0.005 per day.
- OPRA statistics and quotes go back to 2013-04. Alpaca option bars (free, trade prints) cover 2024-02 onward.
- ES MBO costs $1.7–2.6 per session. It is not part of the plan: the wall layer added nothing for spreads.

| Step | What | Sessions | Cost |
|---|---|---|---|
| 1. Check the rebuild | Rebuild walls and magnets from Databento OI for 5 days that also have live Amethyst ladders (2026-06..09); compare | 5 | ≈ $0.30 |
| 2. History | Ladder OI + opening quotes (for implied vol), SPY, 2023-03..2026-05 | ≈ 790 | ≈ $28 |
| 3. Marks before Alpaca | Full-day quotes for 2023-03..2024-01 (Alpaca bars start 2024-02) | ≈ 210 | ≈ $6 |

The total is about $34 and leaves room in the $60 credit. This gives ~13× today's 61 ladder days. They span a
calm 2023, the Aug-2024 volatility spike, the Apr-2025 selloff, and 2026. Step 2 runs only if step 1 reproduces
the live walls.

### Round 2 sources

Papers:
- Gao, Han, Li & Zhou, *Market Intraday Momentum*, Journal of Financial Economics 129(2), 2018. Link:
  [WUSTL profile](https://profiles.wustl.edu/en/publications/market-intraday-momentum/). Volume/pages are from
  memory, not re-checked.
- Baltussen, Da, Lammers & Martens, *Hedging Demand and Market Intraday Momentum*, Journal of Financial Economics
  142(1), 2021. Link: [Erasmus University repository](https://pure.eur.nl/en/publications/hedging-demand-and-market-intraday-momentum/).
  Volume/issue are from memory, not re-checked.

Practitioner claims (definitions only, no evidence offered):
- NexusFi, [Market Profile day types](https://nexusfi.com/a/market-structure/market-profile-day-types).
- LuxAlgo, [Day-type taxonomy](https://www.luxalgo.com/library/concept/day-type-taxonomy/) and
  [NR4/NR7 narrow-range bars](https://www.luxalgo.com/library/concept/nr4-nr7-narrow-range-bars.md) (Crabel's
  patterns, secondary source; Crabel's 1990 book not consulted).
- mypivots forum, [Recognizing trend days](https://www.mypivots.com/Board/Topic/5756/1/recognizing-trend-days).

Gamma regime and 0DTE context (not tested here beyond the 61 ladder days):
- FlashAlpha, [0DTE gamma regime: positive vs negative](https://flashalpha.com/articles/0dte-gamma-regime-positive-vs-negative-today).
- SpotGamma, [0DTE](https://spotgamma.com/0dte).
- Cboe Insights, [Evaluating the market impact of SPX 0DTE options](https://www.cboe.com/insights/posts/volatility-insights-evaluating-the-market-impact-of-spx-0-dte-options)
  and [0DTEs decoded](https://www.cboe.com/insights/posts/0-dt-es-decoded-positioning-trends-and-market-impact).

Data/API:
- FRED API, [series/vintagedates](https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html). Release dates
  for CPI, PAYEMS, PCE, GDP, RSAFS, JTSJOL and PPI are cached in
  `Data/research/day_type/raw/fred_release_dates_20261208.parquet`.
- Exact FOMC dates from `signals.market_regime.intraday_state.fomc_statement_days`. TradingView economic calendar
  (`signals.news.main --stage economic-calendar`).
- Alpaca SIP SPY daily raw bars (cache `spy_daily_raw_sip_20260601_20261208.parquet`). Alpaca
  `/v1beta1/options/bars` for 0DTE/1DTE spread legs.
- Databento docs: [statistics schema](https://databento.com/docs/schemas-and-data-formats/statistics),
  [equity open interest example](https://databento.com/docs/examples/options/equity-open-interest),
  [OPRA.PILLAR dataset](https://databento.com/docs/datasets/opra-pillar),
  [usage pricing](https://databento.com/docs/faqs/usage-pricing-and-data-credits). Costs come from
  `metadata.get_cost`, which is free; no data was bought.
