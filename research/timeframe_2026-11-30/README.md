# Which bar size and decision clock for each module? (2026-11-30)

**Question (user, 2026-11-30):**
- Did we ever test the best timeframe per module (1m vs 10m vs 1h vs 4h)?
- Are 4H bars verified for the swing modules?
- Or should a module decide on 1H bars while trading the same horizon?

**Status:** research only.

## 1. What was already tested (inventory)

| Study | What it varied | Result |
|---|---|---|
| E5 (`regime_experiments_2026-11-24`) | Refresh clock of the intraday state: 10:00 once / 30 min / 5 min | 30 min gets 91-92% of the 5-min gain for range; direction unpredictable at any clock |
| `execution_quality/06_stage4_findings.md` B3 | Entry delay 0-240 min after availability, all 6 modules (live ledgers, about 2 months) | Clean null: the sign flips between explore and holdout halves. No evidence that waiting or acting faster helps entries |
| same, B2 | Early vs late entries | Late 62-90% of the time, but being early costs 7× more for Meta and HTF |
| `rl_reintroduction_2026-09-23/05` | Daily-granularity entry timing for 4H momentum (WAIT/ENTER/REJECT) | Null: enter immediately; an intraday-resolution test was never run |
| `execution_quality/09_label_horizon.md` and Stage 2 | *Label horizon* (10/20/40 sessions), not bar size | The signal strengthens with horizon; Stage 3 picked L2_20 |
| E13 / E16 | 30-min intraday state; 5-min level breaks | – |

**Never tested:**
- the **bar size of the features** for any model (1H vs 4H vs daily for momentum/HTF/Meta; 1m vs 10m for
  SPY; 30m for the swing model);
- the **decision clock** of the 4H modules at intraday resolution.

**4H bars were a design choice, not a verified optimum.** The 4H models already mix in daily features
(`daily_atr_pct`, `daily_dist_*`).

## 2. Decision clock for momentum (`01_momentum_signal_decay.py`, pre-registered)

- **Data:** Stage 3 validation top-10 vs all scored names, measured from the 4H decision price with
  point-in-time hourly SIP bars.
- **Size:** 3,542 bars, 2019-03..2026-04, 6,582 tickers (145 without hourly files).

| After the signal | Excess (top-10 − all, gross) | 95% CI |
|---|---|---|
| 1 hour | +0.025% | [−0.012, +0.064] |
| 2 hours | +0.033% | [−0.014, +0.083] |
| 4 hours (one 4H bar) | +0.063% | [−0.017, +0.150] |
| 1 session (6 hourly bars) | +0.055% | [−0.037, +0.148] |
| 5 sessions | +0.213% | [−0.198, +0.668] |
| 10 sessions | +0.334% | [−0.388, +1.066] |
| 20 sessions | +0.511% | [−0.557, +1.666] |

- **Not significant at any horizon.** This is the same weak edge as Stage 3 (IC about 0.01).
- What edge exists builds over **days to weeks**. The first 4 hours hold about 6 bp: 12% of the
  20-session total, with a CI of −93% to +118%, so uninformative.
- An hourly clock decides about 2 hours earlier on average, so it could recover at most a few bp per
  entry, below costs.
- **For momentum, the 4H decision clock is not the constraint.** A 1H decision engine is not worth
  building for alpha.
- *Execution* timing inside a 4H window (when to fire the order) is a separate, still-open question.
  Stage 4 found no delay effect on about 2 months of ledgers.
- A run-time defect was fixed: tz-aware timestamps compared as Python objects made the first run hang
  for 14 h. It now compares int64 nanoseconds and finishes in about 2 minutes.

## 3. Where bar size *could* matter, and the test for each

| Module | Why bar size might matter | Test (pre-register before running) |
|---|---|---|
| **HTF swing** | Its pivots are defined on 4H bars with `pivot_right_bars=3`, so a swing is confirmed **12 trading hours** after it happens. On 1H bars it would confirm in about 3 hours, entering earlier in the same multi-day swing. This is the "decide on 1H, trade the 4H horizon" idea, and the most promising of the three. | Same all-rows pivot label, swings detected on 1H vs 4H bars. Measure entry latency and the module's own pivot-trade return on validation, with permuted controls. Needs the Stage 2 matrix rebuilt with 1H features (Colab). |
| Momentum / Meta | Features on 1H bars, or multi-scale 1H+4H+daily, might rank better | Stage 2-style arms with the same label L2_20 and 4H clock, feature sets 4H / 1H+4H / daily-only. MDE about 0.02 IC against a real IC of about 0.01, so likely underpowered: run only if the HTF test shows a bar-size effect. |
| SPY day trader | Decides on 10m bars; 1m confirmation is live but never replayed | After its retrain: a replay on 1m vs 10m triggers with the same label. 1m SPY history: `Data/raw/spy/spy_intraday_1min*.parquet` |
| 30m swing | 30m bars | After its leak-free retrain |

## 4. Interaction with extended hours

See `research/extended_hours_2026-11-30/README.md`.

- Extended-hours data helped SPY/QQQ **range** forecasts (about 3-4%) and not direction.
- Any bar-size rebuild should also fix how the day is cut into bars:
  - the 09:30-10:00 open bar (missing today);
  - the after-hours bucket, which today is inconsistent between research and live.
- Extended hours belong in a separate, explicitly timed feature block, never mixed into the
  regular-session bars.

## Reproduce

```
PYTHONPATH=. .venv/bin/python -W ignore research/timeframe_2026-11-30/01_momentum_signal_decay.py   # ~2 min
```
