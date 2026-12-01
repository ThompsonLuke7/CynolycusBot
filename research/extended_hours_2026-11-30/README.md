# Extended hours: what data exists, what it adds, and how it changes the features (2026-11-30)

**Question (user, 2026-11-30):**
- Stocks trade before 09:30 and after 16:00, and 23/5 trading is coming.
- Should we collect pre-market and after-hours data?
- Will it help, and how does it change the features?

**Status:** research only. Nothing live changed.

## 1. What exists

- **Our caches hold no extended-hours data.**
  - `core/API/Alpaca_API/market_data/fetch_intraday.keep_regular_hours` drops 04:00-09:30 and 16:00-20:00.
  - It also drops the 09:00 hourly bucket, which is the 09:30-10:00 half hour. That is why the 1h/4h
    caches start at 10:00 ([[project-intraday-cache-missing-open]]).
  - The 1h cache keeps a 16:00 after-hours bucket on 5-13% of rows. This is the inconsistent
    after-hours bar behind [[project-4h-last-bar-afterhours-parity]].
- **Alpaca serves it** (checked 2026-11-30):

  | Feed | Pre-market 04:00-09:30 | After-hours 16:00-20:00 | Overnight 20:00-04:00 |
  |---|---|---|---|
  | SIP | yes, back to 2016 (63-66 five-minute bars a day for SPY) | yes, back to 2016 | no |
  | IEX | sparse | sparse | no |
  | BOATS (Blue Ocean ATS) | no | no | yes, from about 2025 only |

- **Trading** (sources at the end):
  - Nasdaq and NYSE Arca 23/5 trading is SEC-approved and targeted for **Sunday 2026-12-06, 21:00 ET**.
    It is conditional on SIP and DTCC readiness. The overnight session runs 21:00-04:00, with an
    20:00-21:00 pause.
  - Alpaca already routes overnight orders to Blue Ocean; from 12-06 every venue becomes eligible.
  - Every NMS stock is eligible; check `overnight_tradable` in the Assets API.
  - **Limit orders only** (DAY/GTC) outside regular hours. **Options are not tradable overnight**, and
    stock options trade only in regular hours.
  - Most modules route to options, so extended hours can feed their *features* but not their *option
    entries*. Equity routes could act on them with limit orders.

## 2. Does extended-hours data help? (`01_index_extended_hours_info.py`, pre-registered)

- **Data:** SPY and QQQ, 2016-2026, 2,720 full sessions.
- **Six features, all known by 09:30:**
  - pre-market gap, range/ATR, volume vs normal, drift since 08:00;
  - the previous evening's after-hours return and volume.
- **Method:** walk-forward 2018-2025, with 2026 as a holdout.

| Target | SPY | QQQ | Verdict |
|---|---|---|---|
| Rest-of-day range at 10:00, beyond the production intraday-state features (which already include the open gap) | **−2.9% MSE** [CI clear of 0]; 7 of 8 years better; 2026 same sign | **−3.8% MSE** [clear of 0]; 6 of 8 years; 2026 same sign | **helps** |
| Regular-session direction from the open, beyond the gap | −6.0 millinats [−11.0, −1.4] (worse) | −9.1 [−14.6, −3.9] (worse) | **does not help** (it fits noise) |
| First-hour direction | −5.1 [−8.9, −1.0] | −2.3 [−5.7, +1.5] | **does not help** |

- **Your hypothesis holds for *how much* the market will move, not for *which way*.**
  - Pre-market activity sharpens the volatility forecast by about 3-4%. That serves stop width, sizing
    and the intraday range state.
  - Direction from the open stays a coin flip: a gap-up day closes up 52.7% vs 55.6% after a gap-down.
- The after-hours return and the next pre-market gap correlate 0.40-0.43, so much of the after-hours
  information is already in the gap.
- **Limits:**
  - Two index ETFs. Single stocks, with earnings released after the close, are where after-hours data
    should matter most, and they are untested here (next variant, below).
  - The direction test is linear.

## 3. How extended-hours data changes the features

The danger is **mixing** extended-hours bars into the same series the regular-session indicators use.
Kept separate, they add information without breaking anything.

1. **Bars and buckets move.**
   - A 4H bar anchored on the full day is no longer the 10:00-14:00 / 14:00-close pair. The day becomes
     04:00-08:00, 08:00-12:00, 12:00-16:00 and 16:00-20:00.
   - With 23/5 trading it also gets a 21:00-04:00 overnight block.
   - Every "N-bar" feature (returns over 4 bars, RSI(14), ATR(14), rolling z-scores) then spans different
     clock time and mixes thin and liquid hours.
2. **Thin, stale prints.**
   - Pre-market bars for most names are a handful of trades, with wide spreads, gaps and stale last
     prices. The SPY volume share before 09:30 is a few percent; small caps often have no bars at all.
   - ATR, realised vol, highs and lows, candle patterns and VWAP get distorted by single prints. This is
     the trade-print-vs-mark trap in AGENTS.md.
3. **Liquidity becomes a hidden feature.**
   - Popular names have extended-hours data and others do not.
   - A model can learn "has pre-market data" as a liquidity or size proxy, and the distribution differs
     between names.
4. **Gaps move.**
   - With continuous pricing, the "gap at the open" shrinks: it is mostly priced in pre-market.
   - Gap, opening-range and "distance to prior close" features change meaning unless they are explicitly
     defined on regular-session prices.
5. **Volume features change scale.** rvol, dollar volume and the volume z-scores would add a regime of
   tiny volumes. Normalise per segment.
6. **Daily bars.** The official daily open and close are the regular-session auction prints; keep them.
   Extended hours belongs in separate daily features.
7. **Labels and execution.**
   - If a module *trades* extended hours, its labels and costs must use extended-hours fills: limit only,
     wider spreads, no options.
   - If it only *uses* extended-hours information, labels stay regular-session.
8. **Parity and feeds.**
   - Live must build the same features at the same time from the same feed (SIP vs IEX coverage differs
     a lot after hours).
   - The live 1m stream and caches would need extended hours too.

**Recommended design:**
- Keep the regular-session bar series and every indicator on it unchanged.
- Add a small, explicitly timed **extended-hours feature block** per name and day, all known at the
  decision time:
  - pre-market return, range/ATR, volume vs normal, drift;
  - previous after-hours return and volume;
  - later, overnight-session return once 23/5 data accumulates.
- Each carries an availability flag (no data ≠ zero), rather than filling a missing value.
- This is the same pattern as the daily blocks the 4H models already use.

## 4. Next testable variants

1. **Single stocks:** after-hours and pre-market features for the 4H universe (earnings react after the
   close), against each module's own label on validation.
   - Needs an extended-hours hourly pull for the PIT universe. About 4× the regular-hours hourly volume
     (pre and post add about 10 hourly buckets).
   - Start with the liquid top 500 by ADV, where extended trading exists.
2. **Wire the range result:** add the six features to the intraday market state (refit on 2016-2024,
   check 2025, same frozen-model protocol as E13).
3. **Start collecting overnight (BOATS / 23/5) bars now** for SPY, QQQ and the most liquid names.
   History begins in 2025, so every month collected is a month of future test data.

## 5. Built 2026-12-01 (user: overnight not needed; pre/post as a separate block; scalper needs it)

**Request cost.** Alpaca pages intraday bars by the underlying 1-minute bars, about 10,000 per request,
whatever bar size is asked for.
- A 30-minute request for SPY 2024 returned 403 bars per page; 1-minute returned 10,000 bars over the
  same span. Daily bars page at 10,000 bars.
- So 1-minute bars cost the same as 30-minute ones, and the cost is the number of traded minutes
  requested.
- Measured for the ~4,300-4,900 PIT stocks alive on a day:

  | Window | 1-minute bars a day | Requests |
  |---|---|---|
  | 04:00-10:00 | 81k (2019) - 158k (2025) | 9-19 |
  | after-hours | 12k - 50k | 5-7 |
  | 10:00-16:00 | 0.9-1.0M | 91-107 (already in the hourly cache) |

**Store.** `scripts/research_data/fetch_research_bars_1m_ext.py` → `Data/research/bars_1m_ext_sip_adj/`:
- 1-minute SIP bars for [04:00, 10:00) and [close, close + 4h), 2016+, every PIT stock alive that day
  plus ETFs;
- one file per session, newest first, about 55k requests in total;
- the throttle drops to 60 requests a minute during market hours and while a nightly/weekly job holds
  the data lock;
- plus `daily/` (official RTH OHLC; volume includes extended hours) and `daily_raw/`, each fetched in
  one snapshot.

Two gotchas, both caught by checks:
- Alpaca's `end` is inclusive.
- The newest 15 minutes of SIP are refused on this plan.

SIP history stays retrievable, so nothing is lost before a live collector exists, unlike overnight bars.

**Block.** `signals/extended_hours/features.py` (`extended-hours-block@1`), built by
`python -m signals.extended_hours.build`:
- one row per symbol and session;
- `available_at` = 09:30 + 16 min;
- no-data is not zero;
- after-hours of the evening goes to the next session's row;
- prior-session context is shifted.

It also writes `open30.parquet` (the 09:30-10:00 bar) for the session bars.

**Next variants** (section 4) are now runnable once the backfill completes:
1. Single stocks against each module's own label.
2. The range-forecast wiring for SPY/QQQ.
3. Arm E of the decision-clock pre-registration.

## Sources

- Nasdaq/NYSE Arca 23/5: [Sullivan & Cromwell](https://www.sullcrom.com/insights/memo/2026/November/Preparing-Issuers-23-5-Trading),
  [Simpson Thacher](https://www.stblaw.com/further-developments-in-extended-trading-23-5-trading-to-begin-in-december-2026/),
  [Skadden](https://www.skadden.com/insights/publications/2026/10/nyse-arca-and-nasdaq-to-launch-extended-trading)
- Alpaca: [24/5 trading docs](https://docs.alpaca.markets/docs/245-trading),
  [NMS exchanges 23/5 overnight (Dec 6, 2026)](https://docs.alpaca.markets/us/docs/nms-exchanges-235-overnight-dec-6-2026),
  [orders at Alpaca](https://docs.alpaca.markets/us/docs/orders-at-alpaca.md)
