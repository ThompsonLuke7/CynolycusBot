# Catching a V-reversal earlier: intraday bounce rules tested (2026-12-19)

**Out-of-sample test (2023-01-03 .. 2026-09-15), pre-registered. Research only; nothing was wired into the page or any trading module.**

## The question

On 2026-11-25 MU fell 13% to 548.13 at 11:53 ET and then rebounded into a multi-day run. The Swing Watchlist's pivot rule
(`swing-watch@1`) first fired at 13:20, 6.4% off the low ([case study](../mu_v_case_2026-11-25/README.md)). The user asked
three things:

* Could falling selling pressure have been seen earlier?
* Could a rule have bought before +6.4%?
* Would peers or the indices recovering at the same time help?

## Answer in plain words

**Doesn't work, for every version.** Each rule was measured against stocks of the same volatility bought at the same
minute. Against that, none of these rules picks bounces that outperform, at any horizon from the same-day close to 10
sessions:

* buying earlier;
* waiting for peers and QQQ to recover too;
* waiting for minute-bar selling to fade.

The test is large enough to rule out an edge bigger than about **+0.4% per trade over 5 sessions** (and about +0.1% by
the same day's close).

* **Earlier entry buys cheaper, but catches more failures.** On the same stock-day, the early rule (E1) bought a median
  25 minutes earlier and 0.48% cheaper than the current rule. It also bought 7,113 bounces the current rule never confirmed;
  those averaged zero, which cancels the cheaper fills. Net: +0.09% at 5 sessions (t 0.7).
* **Peers and the market recovering don't add anything.** When both fire, the confirmation arrives at the same 5-minute
  check as the current rule (median 0 minutes earlier). After it, similar stocks drift *down* 0.1-0.2% into the close.
* **Timing the market doesn't help either.** Same-volatility stocks bought at the signal minute made +0.44 to +0.54% over
  5 sessions. That equals buying the pool at any close (+0.54%).
* **MU on 11-25 shows why "earlier" is a trap.** The early rules would have bought MU's *first* bounce, at about 580-582 at
  10:00-10:05. That was before the real low: MU then fell another 5.8% to 548 before the V. The current rule bought 583 at
  13:30: the same price, without the drawdown. In real time, nothing in minute bars, peers or indices told the noon V apart
  from the 10:00 bounce that failed.

## Rules tested (frozen before any outcome; [PREREGISTRATION.md](PREREGISTRATION.md))

All rules need the page's **selloff context** on the running intraday low:

* at least 4 ATR below the prior 60-session high;
* at least 1.5 ATR below the prior EMA20;
* a new 10-session low (0.25 ATR band).

ATR is the prior session's daily ATR. Checks run every 5 minutes, 10:00-15:30 ET. Entry is the next minute's open + 5 bp;
exit is the official close − 5 bp. Each rule enters a stock at most once per day.

| Rule | Adds | Meaning |
|---|---|---|
| **B0** | close in the top 40% of the day's range, ≥0.5 ATR off the low, paced volume ≥1.2× | the page's current pivot rule, run intraday |
| **E1** | no new low for 15 min, ≥0.25 ATR off the low | earlier, price only |
| **E2** | E1 + ≥60% of same-industry peers in the top half of their range + QQQ in the top half of its range | earlier, confirmed by peers and the market |
| **E3** | no new low for 10 min, ≥0.15 ATR off the low, minute-bar selling fading, peers + QQQ as E2 | earliest: selling fades |
| B1 | B0 + peers + QQQ | current rule plus confirmation |
| C0 | no new low for 15 min | reference: buy any deep selloff that stops making lows |

**"Selling fading"** uses minute bars:

* A bar's volume counts as selling when its close is below the previous bar's close.
* The rule needs selling volume per minute since the low to be at most half the rate of the 20 minutes into the low.
* Buying volume since the low must also exceed selling volume.

True trade-by-trade signed flow, the evidence in the MU case, needs tick data. That costs about 30 minutes of fetching per
stock-day and could not be run on 15,000 stock-days.

## Data

* **Pool:** per session, the 100 most traded stocks by prior-20-session dollar volume. This uses the point-in-time official
  daily store (SIP, adjustment "all", delisted names included). Funds, SPY/QQQ/IWM and two exchange test tickers (ZVZZT,
  ZAZZT) are left out. A stock needs a price ≥ $5 and 220 prior sessions. 355 names appear over 2021-07 .. 2026-09.
* **Minute bars:** fetched for this study with `fetch_data.py`, 1,329 sessions (2021-06-01 .. 2026-09-15):
  * regular-hours 1-minute SIP bars;
  * about 135 symbols a session: the pool, names joining it in the next 20 sessions (for the volume baseline only), and 16
    index/sector ETFs;
  * daily bars from the same adjustment snapshot.
* **Peers:** the same point-in-time SEC-SIC identity industry inside that session's pool, with the sector as fallback
  ([identity sectors](../sector_identity_2026-12-15/README.md)). 94% of pool rows had ≥3 peers.
* **Control:** the other pool stocks in the same prior-ATR% decile that session, bought at the same minute and sold at the
  same close. "Excess" = trade return minus control mean.
* **Statistics:**
  * average within each session first;
  * Newey-West standard errors across sessions, with lags equal to the horizon;
  * MDE = 2.8 × SE (80% power, two-sided 5%);
  * Holm adjustment across B0/E1/E2/E3.
* **Data checks:**
  * test: 92,000 pool rows, 1 without minute bars, 0 adjustment mismatches (daily open vs first minute open within 2%);
  * 26 of 38,001 five-session returns dropped (outside −95% .. +200%, or delisted);
  * 8 half-days skipped;
  * one trade (SHOP 2021-12-06) reproduced by hand from raw bars: range position, lift, entry and 5-session return all
    match.

## Results: test, 2023-01-03 .. 2026-09-15 (920 sessions, run once)

Excess return vs same-volatility stocks at the same minute, % per trade (95% CI):

| Rule | trades | sessions | same day | next day | **5 sessions (primary)** | 10 sessions | MDE (5s) |
|---|---|---|---|---|---|---|---|
| B0 | 2,776 | 672 | +0.05 (−0.03 to +0.13) | +0.13 (−0.05 to +0.30) | **−0.00 (−0.36 to +0.36)** | +0.18 (−0.39 to +0.74) | 0.51 |
| E1 | 9,883 | 883 | +0.02 (−0.04 to +0.08) | +0.03 (−0.09 to +0.15) | **+0.09 (−0.19 to +0.37)** | −0.14 (−0.62 to +0.35) | 0.40 |
| E2 | 6,482 | 766 | +0.02 (−0.04 to +0.07) | +0.06 (−0.06 to +0.19) | **+0.04 (−0.29 to +0.36)** | −0.29 (−0.81 to +0.22) | 0.46 |
| E3 | 5,494 | 756 | −0.01 (−0.07 to +0.05) | +0.00 (−0.13 to +0.14) | **+0.04 (−0.31 to +0.39)** | −0.26 (−0.82 to +0.30) | 0.50 |
| B1 | 2,065 | 519 | +0.04 (−0.06 to +0.13) | +0.11 (−0.11 to +0.33) | −0.11 (−0.53 to +0.30) | −0.09 (−0.76 to +0.57) | 0.60 |
| C0 | 11,275 | 898 | +0.01 (−0.04 to +0.06) | +0.01 (−0.10 to +0.12) | +0.02 (−0.27 to +0.32) | −0.24 (−0.77 to +0.28) | 0.43 |

**Verdicts (pre-registered rule): B0, E1, E2 and E3 Doesn't work.** Every 5-session 95% CI tops out below +0.5%, and the
Holm-adjusted p is 1.0 for all four. By year, 5-session excess:

* B0: 2023 +0.03%, 2024 −0.51%, 2025 +0.25%, 2026 +0.33%
* E1: +0.16, +0.08, +0.19, −0.15
* E2: +0.33, −0.01, −0.10, −0.12
* E3: +0.23, +0.08, −0.10, −0.09

Hit rate vs control is 0.50-0.51 for every rule.

**Earlier vs the current rule** (difference of session series; a day without a trade counts as zero):

| vs B0 | same day | next day | 5 sessions | 10 sessions | same stock-days | earlier (median) | cheaper (median) | extra trades B0 never confirmed (mean 5s excess) |
|---|---|---|---|---|---|---|---|---|
| E1 | −0.02 | −0.07 | +0.09 (t 0.7) | −0.27 (t −1.3) | 2,777 | 25 min | 0.48% | 7,113 (−0.01%) |
| E2 | −0.03 | −0.05 | +0.04 (t 0.3) | −0.41 (t −2.0) | 2,253 | 0 min | 0.18% | 4,233 (+0.04%) |
| E3 | −0.05 | −0.10 | +0.04 (t 0.3) | −0.38 (t −1.8) | 1,911 | 0 min | 0.16% | 3,588 (+0.03%) |

On stock-days where both fired, E1's trades earned +0.44% excess at 5 sessions and B0's +0.02%. That gap is the cheaper
fill. But you only know a day belongs in that set after B0 confirms it, and the unconfirmed bounces average zero.

**Timing.** Medians of entry time, minutes after the low, and how far off the low the entry was:

* B0: 10:40, 44 minutes, +2.2% (0.62 ATR)
* E1: 10:25, 27 minutes, +1.1% (0.32 ATR)
* E2: 10:40, 37 minutes, +1.4%
* E3: 10:35, 30 minutes, +1.4%

The median event is a stock about 2-3% down at its low: a routine new low in a downtrend, not a 13% flush. The exploratory
cuts below cover the flushes.

### Exploratory cuts (test data, after the verdict; not evidence, no verdicts)

5-session excess, % (t):

| Rule | stock flush ≥1 ATR | flush ≥1.5 ATR | QQQ flush ≥1 ATR (market-wide) | stock and QQQ ≥1 ATR | low set after 11:00 | low after 11:00 and flush ≥1 ATR |
|---|---|---|---|---|---|---|
| B0 | −0.31 (−1.4) | −0.52 (−1.8) | +0.01 (0.0), 77 sessions | −0.31 (−0.6) | +0.13 (0.4) | −0.72 (−1.9) |
| E1 | −0.00 (0.0) | +0.04 (0.2) | +0.07 (0.3), 117 sessions | +0.13 (0.4) | +0.00 (0.0) | +0.07 (0.3) |
| E2 | −0.26 (−1.2) | −0.11 (−0.5) | +0.23 (0.8), 65 sessions | +0.39 (1.0), 57 sessions | +0.02 (0.1) | −0.08 (−0.3) |

None stands out. MU-like days (a big flush on a market-wide flush day, with confirmation) are rare: 57 sessions in 3.7
years. E2's +0.39% there is far from separable from zero.

Market timing, per-session means:

* Same-volatility stocks bought at the signal minute made +0.50% (B0), +0.54% (E1) and +0.44% (E2) over 5 sessions.
* Buying the pool at any session close and holding 5 sessions made +0.54%.
* After B0 and E2 signals, similar stocks lost 0.11% and 0.18% by that day's close (t ≈ −2.8 and −4.5).

### Dev, 2021-07-01 .. 2022-12-30 (377 sessions, code checks and first look)

| Rule | trades | sessions | same day | next day | 5 sessions | 10 sessions | MDE (5s) |
|---|---|---|---|---|---|---|---|
| B0 | 1,640 | 262 | −0.11 | −0.34 | −0.35 (−1.10 to +0.39) | −0.21 | 1.06 |
| E1 | 5,925 | 350 | −0.07 | −0.16 | −0.24 (−0.62 to +0.14) | +0.08 | 0.55 |
| E2 | 3,917 | 287 | −0.02 | −0.06 | −0.15 (−0.56 to +0.27) | +0.20 | 0.59 |
| E3 | 3,198 | 279 | +0.02 | −0.11 | −0.28 (−0.84 to +0.28) | −0.05 | 0.80 |

Two amendments were logged before the dev summary:

* Peers come from the session's own pool. The fetch set includes names that join the pool later, which would have been a
  look-ahead.
* Half-days are skipped.

In dev, bigger flushes did no better (≥1 ATR: −0.23% B0, 0.00% E1 at 5 sessions), so no arm was changed before the test.

## MU on 2026-11-25 (sealed window, descriptive only)

[`mu_case.py`](mu_case.py) runs the frozen rules on the case-study minute bars. Peers are AMD, ARM, AVGO, INTC, MRVL, NVDA
and TSM; the volume baseline uses daily volume. Output: [`mu_case_2026-11-25.csv`](mu_case_2026-11-25.csv).

| Rule | first fires | entry | low so far | off that low | vs prior close |
|---|---|---|---|---|---|
| E3 | 10:00 | 580.52 | 557.33 (09:45) | +4.2% | −7.8% |
| E1, E2 | 10:05 | 582.07 | 557.33 | +4.4% | −7.6% |
| B0, B1 | 13:30 | 583.14 | 548.13 (11:53) | +6.4% | −7.4% |

MU closed at 601.25. Every early rule fired on the opening bounce, with peers 7/7 and QQQ in the top of its range. Both
were also true at 10:00, before the second leg down to 548. Across the AI group, E1/E2/E3 fired at 10:00-10:10 for most
names. For AMAT, ANET, LRCX and TSM, E1/E2 waited for the midday low (12:10-12:20 ET); E3 still fired at 10:00-10:05.

## What this means for the page

* No rule change. swing-watch@1 and watch-move@1 stay as they are: attention aids, not edges.
* The peers/market line already on the page (dossier and moving alerts) is context, not a signal. This test found it adds
  nothing to the bounce's odds.

## What did not get tested, and the next variant

* **This class is exhausted at minute-bar resolution.** That covers bounce entries after an intraday new low in the 100
  most-traded stocks, timed by price, minute-bar volume, peers or indices, held 1-10 sessions. Four pre-registered forms
  and six exploratory cuts all came out flat, with a 5-session MDE of 0.40-0.51%.
* **Next testable variant: real signed order flow at the low.** The MU case's evidence of seller exhaustion came from
  trade-by-trade SIP data, and the minute-bar proxy (E3) is crude.
  * Sample: the test's E1 entries with a ≥1 ATR flush (2,837 entries, 659 sessions).
  * Fetch: trades only, signed by the tick rule. About 15-60 s per stock-day, so one or two nights as a single worker.
  * Pre-register: does a falling sell-flow share after the low beat the rest by ≥0.5% at 5 sessions?
  * Holdout: 2016 .. 2021-06 is untouched minute data for confirming any finding.
* **Forward only:** order-book depth (the Schwab book recorder, since 2026-12-03) is months away from a testable sample.

## Files

* `PREREGISTRATION.md`: rules, control, decision rule, and two amendments logged before the dev summary.
* `fetch_data.py`: pools, daily bars, minute bars. Writes `Data/research/intraday_reversal/` (pools, daily, `minute/`,
  `_days.jsonl`).
* `evaluate.py`: rules, control and statistics. Writes `results_dev.json`, `results_test.json` and
  `Data/research/intraday_reversal/trades_{dev,test}.parquet`. Exploratory cut inputs are in
  `trades_test_exploratory_cuts.parquet`.
* `mu_case.py`, `mu_case_2026-11-25.csv`: the descriptive MU replay.
* `logs/`: fetch and test logs.

## Sources

* Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars) (undated documentation, accessed
  2026-12-19). 1-minute and daily SIP bars, adjustment "all", pulled 2026-12-19 by `fetch_data.py`. The pool used the
  local official daily store `Data/research/bars_1m_ext_sip_adj/daily` (same API, fetched 2026-12-01).
* C. M. C. Lee & M. J. Ready, "Inferring Trade Direction from Intraday Data," *Journal of Finance* 46(2): 733-746
  (1991), DOI [10.2307/2328845](https://doi.org/10.2307/2328845). Trade signing in the MU case and the proposed next
  variant; the minute-bar proxy here is a bar-level tick rule, not Lee-Ready.
* W. K. Newey & K. D. West, "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent
  Covariance Matrix," *Econometrica* 55(3): 703-708 (1987), DOI [10.2307/1913610](https://doi.org/10.2307/1913610).
* S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics* 6(2): 65-70
  (1979), [JSTOR 4615733](https://www.jstor.org/stable/4615733).
* J. W. Wilder Jr., *New Concepts in Technical Trading Systems* (Trend Research, 1978). The ATR definition used by
  `core/swing_watchlist/setups.py`. Book, no DOI or link (flagged incomplete).
* Local: point-in-time identity sectors `Data/research/sector_identity/sector_identity_pit.parquet` (SEC SIC; see the
  [identity-sector writeup](../sector_identity_2026-12-15/README.md)); PIT symbol table
  `Data/research/pit_universe/securities.parquet` and `symbols.parquet`; MU case-study minute bars
  `Data/research/case_studies/mu_20261125/bars_1m.parquet`.
