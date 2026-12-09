# Equity order flow: access, why it was missing, and a first SPY feasibility check (2026-12-02)

**Status:** investigation + feasibility check. Nothing is wired live. Results are from 10
training-era 2025 SPY sessions (in-sample exploration, not validation or test).

## 1. Question

Can equity order flow (order book and signed trade flow) add information between our candle
features and the options-positioning (dealer) layer, especially for intraday modules? Where do we get it,
and why has the system never used it?

## 2. What data we can actually get (probed 2026-12-02, not assumed)

| Source | What it is | Live? | History? | Probe result |
|---|---|---|---|---|
| Schwab streamer `LEVELONE_EQUITIES` | NBBO bid/ask/sizes, last trade, total volume | real-time (`delayed=False`) | none | works on our account |
| Schwab streamer `NASDAQ_BOOK` / `NYSE_BOOK` | **Montage**, not full depth: ~4-5 price levels per side, each level lists per-venue lit quotes (NSDQ, ARCX, BATS/BATY, EDGX/EDGA, MEMX, CINN, MIAX, MWSE) | real-time | none | works on our account |
| Schwab streamer `LEVELONE_FUTURES` | `/ES`, `/NQ` best bid/ask/sizes, last | real-time | none | works on our account |
| Schwab trade tape (time & sales) | — | not offered (schwab-py 1.5.1 has no TIMESALE service) | — | — |
| Alpaca free plan, real-time | IEX only (~2.5% of volume) bars/quotes/trades | yes | — | current live feed |
| Alpaca free plan, historical SIP | **every consolidated trade (with sale conditions, incl. `F` intermarket sweep) and every NBBO quote**, 15-minute delay | no | yes (2016+) | works; SPY 2025-06-11 10:00-10:01 ET = 2,507 trades, 13,443 quotes |
| Alpaca Algo Trader Plus ($99/mo) | real-time SIP trades + NBBO quotes, real-time OPRA | yes | yes | not subscribed |
| Full-depth history (e.g. Databento Nasdaq ITCH / CME MBP-10) | market-by-order / 10-level depth | — | yes, paid | not probed |

Probe scripts: [`00_schwab_stream_probe.py`](./00_schwab_stream_probe.py) (Schwab 45-second after-hours subscription to the four services
for SPY/QQQ/NVDA/AAPL/IBM and `/ES`,`/NQ`; the Alpaca one-minute SIP trades/quotes pull was a one-off). The after-hours
probe showed roughly one conflated update per second per service; the in-session update rate is not
yet measured.

Limits that matter:

- **Half of volume is invisible to any book.** Off-exchange (TRF) trading was 50.6% of 2025
  consolidated volume ([Cboe, 2025 U.S. Equities Year in Review](https://www.cboe.com/insights/posts/2025-u-s-equities-year-in-review);
  [Rosenblatt, US securities volumes 2025](https://www.rblt.com/market-structure-reports/us-securities-volumes-2025-year-in-review)).
  Those trades appear on the SIP tape (exchange `D`), so signed trade flow sees them; a book never does.
- Schwab's book is lit-venue displayed quotes only: hidden/iceberg orders and cancellations between
  conflated snapshots are not observed.
- Live/research parity: history exists only for Level-1 (Alpaca SIP). The Schwab montage and Schwab
  futures quotes have no history, so they need a recorder before any model can use them.

## 3. Why the system never used it

From the record, not hindsight:

1. **Wrong access conclusion in June.** 2026-06-13 recorded that "Alpaca/Schwab provide Level 1
   quotes/trades/bars, not full equity order book in current setup". Schwab's book services were never
   subscribed; they work on our account.
2. **The live NBBO gate.** The year-two checklist 3.1 is blocked on "no live NBBO (SIP delayed 15
   minutes)". That is true for Alpaca's free plan, but Schwab `LEVELONE_EQUITIES` is a real-time NBBO
   we already have credentials for. Nobody checked it.
3. **Historical tick data was never used as order flow.** Alpaca's free plan serves historical SIP
   trades and NBBO quotes; we only ever pulled bars. So the cheap test (section 4) was possible all along.
4. **No recorder.** Depth-of-book history is not free; without a recorder running, every session
   that passed is depth data we do not have.
5. **Priorities.** June-November went to data-integrity and leakage fixes, the retracted options study,
   and retraining.

## 4. Feasibility check: SPY Level-1 flow vs forward returns

Script: [`01_l1_flow_feasibility.py`](./01_l1_flow_feasibility.py) (definitions in its docstring).
Outputs: [`outputs/`](./outputs/). SPY, 10 mid-month Wednesdays Jan-Oct 2025, regular session,
37.9M NBBO quotes and 6.9M trades, 4,623 API requests. **In-sample exploration, 10 sessions.**

Features per minute (each available at the minute's end): `ofi` (Cont-Kukanov-Stoikov order-flow
imbalance on NBBO updates), `sv` (Lee-Ready signed trade volume, a CVD increment), `iso_sv` (signed
intermarket-sweep volume), `qi` (top-of-book size imbalance). `_10` = trailing 10-minute sum. Targets
are forward mid-quote log returns. Statistic: Spearman correlation per session, averaged; t is across
the 10 sessions; MDE = 95% two-sided minimum detectable correlation.

Data checks: quotes are NBBO (bid and ask exchanges differ within a record). NBBO size is in round lots
at the single best-quoting venue, not aggregate depth at that price. Kept trades: 98.7% (allow-list of sale
conditions). Lee-Ready fell back to the tick rule for 16-22% of trades (prints at the midpoint).
Sweeps were 35-53% of volume. Median minute-end spread: 2-3¢ Jan-Apr, 1¢ May-Oct. No minute lacked a quote.

**(a) Validity: flow describes the current move.** One-minute OFI vs the same minute's return:
ρ = 0.68 (t = 18.7, 10/10 sessions). Signed volume: 0.34 (10/10). Sweep volume: 0.31 (10/10).
That matches the contemporaneous OFI relation in Cont et al., so the data and code measure flow correctly.

**(b) Forecast: it barely predicts the next move.**

| Feature (as of minute end) | fwd 1m | fwd 5m | fwd 10m | fwd 10m, 1-min delay | fwd 30m |
|---|---|---|---|---|---|
| `ofi_10` | +0.011 | +0.041 | **+0.051** (t 1.2, MDE 0.096) | +0.050 | +0.019 |
| `sv_10` (CVD, 10 min) | −0.045 (t −2.4) | −0.061 | −0.035 | −0.017 | +0.004 |
| `iso_sv_10` (sweeps) | −0.042 (t −2.7) | −0.057 (t −2.1) | −0.038 | −0.026 | −0.056 |
| `qi` | −0.010 | −0.014 | +0.001 | +0.005 | −0.021 |
| `ret_past_10` (candle baseline) | −0.008 | +0.001 | +0.019 | +0.028 | −0.005 |

Beyond the candle: `ofi_10` residualised on the past 10-minute return predicts `fwd_10` at
ρ = +0.056 (t 1.2, MDE 0.10).

Economic size: forward 10-minute return by decile of causally scaled `ofi_10` is non-monotone. Decile
0 is −0.2 bp, deciles 2-3 are about −2.5 bp, and deciles 8-9 are +1.0 to +1.5 bp. Each decile mean has a
standard error of about 1.4 bp (roughly 35 independent 10-minute windows), so the deciles cannot be
told apart. For scale, the median |10-minute move| is 6.1 bp and the median SPY half-spread is 0.085 bp.

**Reading.**

1. Order flow is real and correctly measured, but it is mostly a *description* of the move in progress
   (ρ 0.68), not a forecast of the next 10 minutes (|ρ| ≤ 0.06). This is what the literature predicts:
   forecasting gains sit at short horizons and decay quickly (Cont, Cucuringu & Zhang).
2. At our 10-minute decision horizon the result is **not measurable here**, not "no effect". The
   observed `ofi_10` ρ of +0.05 is half the MDE of 0.10. Power needs about 56 sessions for ρ = 0.05 and
   about 157 for ρ = 0.03 (per-session ρ sd 0.134).
3. Exploratory only (about 40 correlated tests on one sample): aggressive trade flow (CVD, sweeps)
   mildly *reverses* over 1-5 minutes (2-3 of 10 sessions positive), while quote-side OFI leans
   positive at 5-10 minutes. If that holds, chasing sweeps is wrong. That is an execution hypothesis,
   not a signal.
4. Pooled, overlapping and descriptive: `ofi_10`→`fwd_10` is 0.044 in 09:40-10:00 and 0.075 in
   10:00-15:30.

**Next testable variants** (in order):

1. Powered rerun: about 160 sessions spread over 2022-2026Q3 (the SPY kit span, outside sealed
   windows). Store per-minute features only. About 6 min/session at ≤100 req/min (about 16 h); pause
   while `pipeline_busy`.
2. Depth-normalised OFI (the impact slope is inversely proportional to depth) and multi-minute decay terms.
3. Event-conditional flow: at level tests (Intraday Structure decision-context records), VWAP touches,
   and dealer-wall proximity, against matched controls. This is where discretionary traders use the tape.
4. The real question is incremental value over the existing features. Run an order-flow block as an
   arm in the SPY retrain grid (`spy.py@3`) with the `__perm` null.
5. Execution: "do not chase a sweep, wait N minutes", measured on paper fills via `decision_orders`.

## 5. How it would plug into each module

**Live data path.**

- **Free, now: Schwab streamer.** Real-time NBBO, the multi-venue montage (aggregate lit depth at the
  top ~5 levels, which SIP NBBO does not carry), and `/ES` `/NQ` Level-1. It is conflated (about 1
  update/s per service after hours; the in-session rate is unmeasured) and has no trade tape, so live
  CVD would have to be approximated from `TOTAL_VOLUME`/`LAST_*` deltas. Research uses the full SIP tape,
  so this is a **parity risk**. It can be audited nightly: compare Schwab-derived features against
  SIP-derived features for the same minutes, which become available 15 minutes later.
- **Paid: Alpaca Algo Trader Plus ($99/mo).** Real-time SIP trades and NBBO. This is the *same feed*
  as the research history, so parity is exact. It also brings real-time OPRA, which unblocks the
  options-flow gate in checklist 3.1. The streamer already exists (`AlpacaQuoteTradeStatusStreamer`,
  SIP-gated readiness in `strategies/momentum_scalper/live/`). Not worth paying for until variant 1 or 4
  shows incremental value.
- **Record now regardless.** Depth (the montage) and ES flow have no free history. Only a recorder
  creates it, and every unrecorded session is lost.

| Module | Horizon | Order-flow use | Priority |
|---|---|---|---|
| SPY daytrader | 10-min grid, 1-min features | L1 flow block as a retrain arm (variant 4) | 1 |
| Intraday Structure | minutes, level tests | flow and depletion at the level touch vs matched controls (variant 3); montage depth at the level once recorded | 2 |
| Execution (all modules) | seconds-minutes | spread, top-of-book imbalance and sweep-aware entry timing (variant 5) | 3 |
| Dealer Ranker / Amethyst | session | show live book depth next to gamma walls; research wall × flow once recorded | later |
| 30m swing | 30 min-hours | 30-min aggregated flow, low prior | low |
| Momentum / HTF / Meta | days | out of scope: book signals decay in minutes | **Optional / Outside Roadmap** (daily trade-imbalance factor) |
| `/ES`, `/NQ` | live only | record Level-1 now; ES-SPY lead-lag is arbitraged at millisecond scale | low |

## 6. Mechanical test: QQQ level touches × order-flow rules (variant 3, September 2026)

Script: [`02_qqq_level_flow_rules.py`](./02_qqq_level_flow_rules.py). Rules, thresholds and the decision
rule were pre-registered in its docstring (about 22:25 ET) before any QQQ tick was fetched.

- **Window.** 2026-09-01..09-30, 21 sessions. The user asked for the past month, but November sits inside
  the sealed Oct-Nov test window (SPY/intraday units sealed from 2026-10-01). Since this is a
  selection decision, the most recent unsealed month is used.
- **Levels (ours, raw prices).**
  - Prior session high/low/close and 5-day high/low.
  - Premarket high/low and the 30-minute opening range (the Intraday Structure `LevelPolicy` default).
  - Dealer call wall, put wall and gamma flip from the last QQQ gamma-ladder snapshot before 10:00 ET.
    That snapshot exists on 12 of 21 sessions; on the other days the first one arrived after 10:00.
  - $5 round numbers.
  - Controls: arbitrary prices ±0.5 ATR from each level (as in E16).
- **Book.** Top of book only (NBBO sizes). No depth-of-book history exists anywhere in the project.
- **Event.** A fresh touch of a level (armed at ≥0.10 ATR away, touched within 0.02 ATR) between 10:00 and 15:29.
  - Outcome: a race from the touch-minute mid. RUN means 0.10 ATR through the level before 0.10 ATR back
    (HOLD), within 30 minutes.
  - Smoke test (bars only, no outcomes looked at): 203 true-level touches and 64 control touches.
- **Rules.** R1 OFI confirms, R2 CVD confirms, R3 absorption, R4 sweep exhaustion, R5 book pressure,
  R6 quiet approach, plus C1, a candle-only fast approach.

**Results** (outputs `outputs/QQQ_*`, 8,820 API requests, 203 true-level touches, of which 202 resolved and
1 was ambiguous). "Lift" = how much more often the rule's predicted side won the race than it did across
all touches. Bootstrap CIs resample whole sessions.

| Rule (true levels) | Predicts | Fired | Hit | Base | Lift (pts) | 95% CI | MDE | 1st / 2nd half | Net bp/trade |
|---|---|---|---|---|---|---|---|---|---|
| R1 OFI confirms | RUN | 96 | 45.8% | 42.1% | +3.8 | [−3.4, +10.2] | 9.8 | +1.2 / +5.8 | −0.3 |
| R2 CVD confirms | RUN | 74 | 41.9% | 42.1% | −0.2 | [−9.7, +7.9] | 12.6 | −9.7 / +7.7 | −0.3 |
| R3 absorption | HOLD | 22 | 40.9% | 40.6% | +0.3 | [−17.5, +19.6] | 26.5 | +6.2 / −4.0 | −1.1 |
| R4 sweep exhaustion | HOLD | 39 | 33.3% | 40.6% | −7.3 | [−19.2, +10.8] | 21.3 | −0.7 / −12.0 | −2.8 |
| R5 book pressure (top of book) | RUN | 71 | 42.3% | 42.1% | +0.2 | [−5.0, +6.0] | 7.7 | +1.7 / −0.8 | −1.2 |
| R6 quiet approach | HOLD | 15 | 40.0% | 40.6% | −0.6 | [−38.2, +18.0] | 36.0 | +1.8 / −2.5 | −1.9 |
| C1 fast approach (candle only) | RUN | 37 | 62.2% | 42.1% | +20.1 | [+0.3, +35.1] | 25.0 | +5.1 / +29.7 | +2.3 |

- **Pre-registered decision: the screen did not pass.** No flow rule reached +8 points with the same sign
  in both halves, and none survived BH. So no further data pull is triggered for level × flow rules.
- R1, R2 and R5 fired often enough to have MDEs of 8-13 points and sit near zero, so a large effect (≥ 10
  points) is unlikely. R5 (top-of-book pressure) is the tightest null, at +0.2 [−5.0, +6.0].
- R3, R4 and R6 fired 15-39 times: not measurable. R4 went the *opposite* way to its hypothesis (sweeps
  into a level ran more often), and its sign flips with a one-minute entry delay (+11.5). That is noise.
- **The candle beat the tape.** The candle-only C1 (price arriving fast, ≥ 0.15 ATR in 5 minutes)
  had the only CI above zero. It is exploratory (a comparator, not a decision rule, 37 events) and
  fragile: with a one-minute entry delay it falls to +2.4 [−13, +19], and at arbitrary-price controls
  it is −19. If real, it lives entirely in the first minute after the touch. Either way, at a touch
  the candle already carries what the top-of-book flow carries.
- **Base rates.** True-level touches split about evenly: 42% RUN, 41% HOLD, rest timeout. Always trading
  RUN loses about the 1 bp cost (−0.8 bp/trade). Control-level touches are too few (64) to compare
  with E16's "levels hold more than random prices".

**Minute-level replication (QQQ, 21 sessions, Sep 2026; an independent instrument and year from section 4's SPY 2025):**

| Pair | QQQ Sep 2026 | SPY 2025 (section 4) |
|---|---|---|
| `ofi_1` vs same-minute return (validity) | 0.49 (21/21) | 0.68 (10/10) |
| `ofi_10` → next 10 min | +0.049 (t 1.1, MDE 0.097) | +0.051 (t 1.2, MDE 0.096) |
| `sv_10` → next 1 min | −0.032 (t −4.0, 5/21 positive) | −0.045 (t −2.4) |
| `iso_sv_10` (sweeps) → next 5 min | −0.090 (t −3.8, 3/21 positive) | −0.057 (t −2.1) |

- The 10-minute OFI association has the same +0.05 estimate in both samples. Pooled by inverse variance
  it is about t 1.6: still not certified.
- The short-horizon *reversal of aggressive flow* replicated, and this pair was specified in the script
  before the QQQ data was fetched. But it is economically tiny. QQQ's extreme sell-sweep minutes
  (z ≤ −2) were followed by +1.1 bp over 5 minutes, and buy-sweep minutes (z ≥ 2) by −0.6 bp. The
  5-minute sd is 7.1 bp, and SPY 2025 is not monotone. That is below a 1 bp round trip as a standalone
  trade. At most it is an execution hint: do not chase a sweep.

**What this decides.**

1. Level × order-flow manual rules (top of book): stop at this scale. No pull. The hypothesis class is not
   exhausted. What traders read at a level is resting depth being absorbed or pulled, and SIP NBBO cannot see
   that: one venue's size at the best price only. That needs the Schwab montage recorder (about 200
   touches per recorded month).
2. Retraining matrix: **do not add an order-flow block now.** The pre-registered criterion (a BH-surviving
   rule, or `ofi_10` → `fwd_10` with a CI excluding 0) is not met. One decisive, cheap step remains:
   a features-only pull of about 160 SPY sessions (about 16 h overnight) settles whether the +0.05
   10-minute OFI association is real (MDE about 0.03). Only if it is does a full 2022-2026Q3 history pull
   for a retrain arm make sense. That pull would be about 100 h per symbol at the free-plan rate.
3. Execution: the sweep reversal is worth one paper test ("wait N minutes after an opposing sweep") through
   `decision_orders`. It is not a model feature.

## 7. Data collection started 2026-12-03 (user: "we need both ... and record going forward ... further out in the order book")

**A. Historical Level-1 ticks to test on (free).** `scripts/research_data/fetch_sip_ticks.py` is a resumable,
throttled fetcher. Raw SIP trades + NBBO quotes go to `Data/research/sip_ticks/{SYMBOL}/` (immutable; existing
sessions are never refetched) plus `manifest.jsonl`.

- The 160 SPY sessions pre-registered in [`03_spy_powered_ofi.py`](./03_spy_powered_ofi.py)
  (list: [`03_spy_sessions.txt`](./03_spy_sessions.txt)) started 01:17 ET.
- Pace: about 100 requests/min (~1M quotes/min). The fetcher drops to 10/min on weekday market hours and
  while a nightly job holds the data lock, so live modules keep their Alpaca headroom.
- That is about 17 h of off-hours time, so the run should finish around Friday 2026-12-04 08:00 ET.
- Then run `03_spy_powered_ofi.py` once. Its GO/NO-GO decision was fixed before the fetch.
- Log: `Data/research/sip_ticks/fetch_SPY_powered.log`.

**B. Depth going forward (free, recorded).** `scripts/stream_recorder/schwab_book_recorder.py` has run since
01:19 ET 2026-12-03 (PID file `/tmp/cynolycus_schwab_book_recorder.pid`, status
`Data/runtime/schwab_stream_recorder_status.json`). It writes to `Data/stream_recordings/schwab/{day}/`:

- `NASDAQ_BOOK` and `NYSE_BOOK`: every price level Schwab sends, with per-venue sizes.
- `LEVELONE_EQUITIES`: NBBO, last trade and volume.
- `LEVELONE_FUTURES`: `/ES /NQ /RTY /YM`.
- Symbols: SPY QQQ IWM DIA NVDA AAPL MSFT AMZN META GOOGL TSLA AVGO AMD GLD SLV TLT.

Operations:

- `scripts/run_live_server.sh` starts it if it is not running and deliberately leaves it running when the
  server stops. Opt out with `SCHWAB_BOOK_RECORDER=0`.
- The daily review checks its status file.
- `NYSE_BOOK` only answers for NYSE/Arca-listed symbols (SPY, IWM, DIA, GLD, SLV); `NASDAQ_BOOK` answers
  for all 16.

**Open question: how far out does Schwab's book reach?** The after-hours probe showed 4-5 levels per side.
Regular-session depth is unmeasured. After the first recorded session, run
[`04_book_depth_summary.py`](./04_book_depth_summary.py) `--day 2026-12-03`. It reports levels per side,
reach from the inside quote (cents and bp), venues per level, and updates per minute.

- If the reach is only cents on SPY, the montage shows the queue, not the dollar-away levels traders mean.
- Full depth would then need a paid feed (e.g. Nasdaq TotalView market-by-order history from a vendor such as
  Databento; not priced or probed).

### First recorded session, 2026-12-03 (measured)

- Recorder: 390/390 regular-session minutes on all services; about 1 update/s per symbol (conflated);
  p99 gap 2.9 s; one 22 s gap at 11:15:26 ET on every service checked; 0 reconnects, 0 subscription errors.
  Receive time reads about 0.12 s *before* Schwab's message time, so the local clock lags by at least that.
  About 2.3 GB/day raw JSONL (about 21x smaller gzipped, from a 20 MB sample).
- **The Schwab "book" is not depth of book.** Across all 45,858 regular-session sides checked for each of SPY, IWM
  (NYSE_BOOK) and QQQ, NVDA, AAPL (NASDAQ_BOOK), no venue ever appeared at two prices. It is each venue's best
  quote (about 15 venues a side), grouped by price. Resting size behind a venue's best, and so most "walls", is invisible.
- Median price levels within 5c / 25c / $1 of the inside: SPY 4 / 6 / 7, QQQ 4 / 6 / 7, NVDA 3 / 5 / 10.
  Far levels are other venues' stale or stub quotes.
- Use NYSE_BOOK for Arca-listed names (SPY IWM DIA GLD SLV). Their NASDAQ_BOOK is Nasdaq's best plus
  market-maker stub quotes dollars away (SPY: one level within $1).
- `LEVELONE_*` messages carry only changed fields; forward-fill within a symbol and connection when parsing.
- This corrects "every price level Schwab sends / levels further out" above and the ~5-level reading of section 2.

**Depth history (none free and consolidated).**

- IEX publishes its own depth-of-book feed (DEEP: aggregated displayed size per price level) as free
  T+1 pcap downloads ([IEX, "Introducing HIST, IEX Historical Data"](https://iextrading.com/trading/alerts/2017/014/);
  [IEX market data](https://iextrading.com/trading/market-data/)).
- It is one venue, about 2.5% of volume, and IEX's current access terms may require an agreement
  (sources conflict). It is not fetched; it is an option if single-venue depth history is worth a pcap parser.

## 8. Is IEX representative, where do big trades print, and who sells depth (2026-12-04)

Script [`05_venue_representativeness.py`](./05_venue_representativeness.py), 129 downloaded SPY sessions (descriptive; no forward returns).

- SPY share volume: off-exchange (D) 33.2%, Arca 18.4%, Nasdaq 16.1%, Cboe BZX 9.4%, EDGX 6.0%, **IEX 1.9%**.
- IEX vs all-market per minute (13 sessions): volume rank correlation 0.66; signed (Lee-Ready) flow 0.25 (1 min),
  0.28 (10 min); the 10-minute flow sign agrees 59% of the time. IEX flow is not a usable proxy. IEX *book*
  representativeness is not measured; this lowers the value of the IEX depth idea in section 7.
- Prints of $10M or more: 39 per session, 10.5% of dollars, 72% off-exchange; 77% carry the qualified contingent
  trade code (hedge legs of a package, not a standalone directional order). Without contingent, average-price,
  derivatively priced and auction codes, 13% remain (about 5 per session), 96% of them off-exchange.
- Off-exchange trades must be reported to a FINRA facility within 10 seconds
  ([FINRA Regulatory Notice 13-19](https://www.finra.org/rules-guidance/notices/13-19)), so the SIP history includes them.
  No book, at any depth, shows them before they execute.

Depth providers (from search results, not tested; verify prices before buying):

- Databento: direct-feed depth including Nasdaq TotalView and NYSE Arca; history billed by usage (about $0.40/GB per a
  [third-party guide](https://help.trandence.com/features/market-replay/getting-data-from-databento/), [equities page](https://databento.com/equities));
  the live US Equities plan is listed at $4,000/month ([pricing update](https://databento.com/blog/updates-to-subscription-pricing)).
- Interactive Brokers non-professional monthly: Nasdaq TotalView $15, ArcaBook $10, NYSE OpenBook $25
  ([market data pricing](https://investors.interactivebrokers.com/en/pricing/market-data-pricing.php?menu=B)); limited depth symbols; needs an IBKR integration.
- Unusual Whales advertises dark-pool data in its API ([public API](https://unusualwhales.com/public-api)); API price not confirmed.

## 9. ES/NQ full-depth history from Databento: cost check (2026-12-05)

Why futures: the user wants resting orders about ±$5 from SPY, next to options and TA levels. Neither current feed
shows that (section 7: Schwab sends each venue's best quote only; Schwab has no futures book; Alpaca has no depth).
ES trades on one exchange, so its full book is the whole lit market for the contract. ±$5 of SPY is about ±50 ES
points (200 ticks), which only market-by-order (MBO) data can rebuild. Databento's 10-level MBP-10 reaches about
2.5 ES points.

Fetcher: [`scripts/research_data/fetch_databento.py`](../../scripts/research_data/fetch_databento.py). The default
mode makes only free metadata calls. `--download` needs `--max-usd` and refuses before any billed call if the total
exceeds it. Raw DBN goes to `Data/research/databento/{dataset}/{schema}/{symbol}/{date}.dbn.zst`, is never
overwritten, and is logged in `manifest.jsonl`.

- Request: `GLBX.MDP3`, schema `mbo`, continuous `ES.v.0` (front contract by volume; each session's contract is
  resolved and recorded). Window per session: [00:00 UTC, 16:15 ET). 00:00 UTC is where Databento places the
  start-of-day book snapshot ([MBO snapshot convention](https://databento.com/docs/standards-and-conventions/mbo-snapshot)),
  so the overnight session is included and paid for.
- Dates: the 160 pre-registered SPY sessions ([`03_spy_sessions.txt`](./03_spy_sessions.txt), 2022-01-06 to
  2026-09-14), so ES lines up with the downloaded SIP history. None fall in the sealed Oct-Nov 2026 test window.
- Unit price from the API (`list_unit_prices`): MBO $1.80/GB historical (uncompressed binary size).
  New accounts get $125 in credit ([usage pricing FAQ](https://databento.com/docs/faqs/usage-pricing-and-data-credits)).

| Contract | Sessions | Billable size | Total | Median per session | Max | Sessions inside $125 (file order) |
|---|---|---|---|---|---|---|
| ES (`ES.v.0`) | 160 | 113.2 GB | **$189.81** | $1.07 | $3.07 (2025-04-04) | 110 |
| NQ (`NQ.v.0`) | 160 | 139.5 GB | $233.89 | $1.32 | $4.21 (2026-06-09) | 99 |

ES by year: 2022 $49.62 (37 sessions), 2023 $30.97 (31), 2024 $38.56 (38), 2025 $29.74 (24), 2026 $40.92 (30).
A 5-session pilot costs $5-7. Cost reports: `Data/research/databento/cost_reports/`. Nothing downloaded or billed.
Not yet verified (first checks on a pilot download): the 00:00 UTC snapshot is present (records flagged
F_SNAPSHOT); the rebuilt book matches ES best bid/ask; ES and SPY mids move together minute by minute; and the
book is populated out to ±50 points.

Continued in [ES order-book walls at options and TA levels](../es_book_levels_2026-12-06/README.md):
the pilot passed every check (2026-12-06), and the study uses the 62 sessions with live options levels instead of these 160.

## Sources

- Cont, Kukanov & Stoikov, "The Price Impact of Order Book Events," *Journal of Financial
  Econometrics* 12(1): 47-88 (listed as 2013/2014): [IDEAS record](https://ideas.repec.org/a/oup/jfinec/v12y2014i1p47-88..html),
  [arXiv 1011.6402](https://arxiv.org/abs/1011.6402). OFI definition used in section 4; finding: OFI
  explains same-interval price changes linearly, slope inversely proportional to depth.
- Cont, Cucuringu & Zhang, "Cross-impact of order flow imbalance in equity markets," *Quantitative
  Finance* 23(10): 1373-1393 (2023): [IDEAS record](https://ideas.repec.org/a/taf/quantf/v23y2023i10p1373-1393.html),
  [arXiv 2112.13213](https://arxiv.org/abs/2112.13213v4). Finding: lagged (cross-asset) OFI improves
  return forecasts only at short horizons and decays rapidly. Read from abstract/excerpts only.
- Gould & Bonart, "Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book"
  (2016): [arXiv 1512.03492](https://arxiv.org/abs/1512.03492). Journal venue not confirmed (flagged incomplete).
- Lee & Ready, "Inferring Trade Direction from Intraday Data," *Journal of Finance* 46(2): 733-746
  (1991), DOI [10.2307/2328845](https://doi.org/10.2307/2328845); [IDEAS record](https://ideas.repec.org/a/bla/jfinan/v46y1991i2p733-46.html).
  Trade-signing rule used in section 4 (abstract only).
- Cboe, [2025 U.S. Equities Year in Review](https://www.cboe.com/insights/posts/2025-u-s-equities-year-in-review);
  Rosenblatt Securities, [US Securities Volumes: 2025 Year in Review](https://www.rblt.com/market-structure-reports/us-securities-volumes-2025-year-in-review).
- Data/API: Alpaca, [About Market Data API](https://docs.alpaca.markets/docs/about-market-data-api)
  (Basic = real-time IEX + 15-min-delayed SIP; Algo Trader Plus = real-time SIP + OPRA) and
  [Market data plans](https://alpaca.markets/data); Alpaca historical stock trades/quotes endpoints,
  feed `sip`. Schwab Trader API streamer via [schwab-py streaming docs](https://schwab-py.readthedocs.io/en/latest/streaming.html)
  (installed 1.5.1); service availability confirmed by our own probe.
- Source conversation: user-pasted chat recommending Schwab L2 + Alpaca trade flow + ES flow
  (2026-12-02); its claims were checked in section 2 rather than relied on.
- Data/API (section 9): Databento, [MBO snapshot convention](https://databento.com/docs/standards-and-conventions/mbo-snapshot),
  [GLBX.MDP3 dataset](https://databento.com/docs/datasets/glbx-mdp3), [historical API](https://databento.com/docs/api-historical)
  and [usage pricing and data credits](https://databento.com/docs/faqs/usage-pricing-and-data-credits) (accessed 2026-12-05);
  unit prices and session costs from the API's own metadata calls (`list_unit_prices`, `get_cost`, `get_billable_size`).
