# Intraday V-reversal alert rules: pre-registration (2026-12-19, written before any outcome was computed)

## Question

On 2026-11-25 MU fell 13% to 548.13 at 11:53 ET and then rebounded all afternoon. The Swing Watchlist's
pivot rule (`swing-watch@1`, evaluated on the forming daily bar) first fired at 13:20, 6.4% off the low.
The user asked whether better rules could have caught it earlier: by seeing selling pressure fade, by
entering before +6.4%, or by seeing peers and the market recover at the same time.

MU 11-25 sits in the sealed Oct-Nov 2026 test window, and one day cannot show anything, so the rules
below are tested on other days. The thresholds were chosen after seeing the MU case (README of
`research/mu_v_case_2026-11-25/`). They are fixed now, before any test outcome exists, and MU is not in
the test data.

## Data

* **Pool:** for each session, the 100 most traded stocks by prior-20-session mean dollar volume
  (close x volume from `Data/research/bars_1m_ext_sip_adj/daily`, SIP, adjustment "all", point in time
  and including delisted names). Funds/ETFs (`scan.fund_symbols`) and SPY/QQQ/IWM are left out. The
  name also needs a prior close of at least $5 and 220 prior sessions. This is the page's pool rule.
* **Minute bars:** fetched for this study: 1-minute SIP bars, adjustment "all", regular hours only.
  Each session covers the union of the pools over that session and the next 20, so every pool name
  has 20 prior sessions of regular-hours volume. Index and sector ETFs are added: SPY QQQ IWM DIA SMH
  XLK XLC XLY XLP XLE XLF XLV XLI XLB XLRE XLU. Daily bars for the same symbols are fetched in the same
  run, so minute and daily prices share one adjustment snapshot.
* **Peers:** the other names in that session's fetch set with the same PIT identity industry
  (`Data/research/sector_identity`, `modern_industry` at the session's month). If fewer than 3 share
  the industry, the same `modern_sector` is used instead. Fewer than 3 peers after that means the peer
  rule cannot pass.

## Periods

* **Dev:** events 2021-07-01 .. 2022-12-30. Used for code checks and the first look. Any change made
  after looking at dev is logged here as an amendment, before test.
* **Test:** events 2023-01-03 .. 2026-09-15, run once. 10-session outcomes end by 2026-09-29. Nothing
  from Oct-Nov 2026 (sealed) is fetched for minutes or used for outcomes.

## Clock and fills

Decisions are made every 5 minutes, from 10:00 ET to 30 minutes before the close (12:30 on 13:00 early
closes). A decision at time m uses only 1-minute bars that started before m. Entry is the open of the
bar starting at m (or the first bar within the next 5 minutes; otherwise no entry), plus 5 bp of
slippage. Exits use the official daily close, minus 5 bp. Each arm enters a given name at most once per
session, at the first decision time its rule holds.

## Inputs at decision time m (name on session d)

From daily bars through d-1: `atr` is the prior-session ATR (14-period Wilder, as in `setups.py`),
plus EMA20, the prior 60-session high, and the prior 10-session low.

From the session's minute bars before m:

* low L, high H, last close C, cumulative volume V
* `clv` = (C - L) / (H - L)
* `lift` = (C - L) / atr
* `low_age` = minutes since the latest bar whose low was within 0.02 atr of L (a retest resets it)

Paced relative volume = V / (mean regular-hours volume of the prior 20 sessions x pace). `pace` is the
median share of a full session's volume traded by m, taken over the pool's prior 20 sessions.

**Selloff context** (the page's pivot context and new-low conditions, on the running low):

* (high60 - L) >= 4.0 atr
* (EMA20 - L) >= 1.5 atr
* L <= low10 + 0.25 atr

**Peers / index:** a peer or index is "recovering" when its own `clv` is at least 0.5 at m.

* `peers_ok` = at least 3 peers, and at least 60% of them recovering
* `index_ok` = QQQ recovering

**Down-volume proxy (selling pressure from minute bars):** each bar's volume counts as down-volume if
its close is below the prior bar's close and as up-volume if above. An unchanged close splits it half
and half.

* `sell_fading` = down-volume per minute after the low bar is at most 0.5 x the down-volume per minute
  over the 20 bars ending with the low bar, and up-volume after the low exceeds down-volume after it.

True trade-signed flow (Lee-Ready on SIP ticks, as in the MU case) costs ~30 minutes of fetching per
name-day and cannot be run on a panel. The bar proxy is what can be tested here.

## Arms

| Arm | Rule (all need the selloff context at m) | Role |
|---|---|---|
| **B0** | clv >= 0.6, lift >= 0.5, paced rvol >= 1.2 (pace >= 0.08) | the page's current pivot rule, intraday |
| **E1** | low_age >= 15, lift >= 0.25 | earlier entry, price only |
| **E2** | E1 + peers_ok + index_ok | earlier entry, confirmed by peers and the market |
| **E3** | low_age >= 10, lift >= 0.15, sell_fading, peers_ok, index_ok | earliest: selling fades, confirmed |
| **B1** | B0 + peers_ok + index_ok | current rule plus confirmation |
| C0 | low_age >= 15 (no bounce needed) | reference only: "buy any deep selloff that stops making lows" |

## Outcomes and control

* **Returns** from entry to the official close of d (same day), d+1, d+5 and d+10, net of costs.
  **Primary: d+5.** Returns above +200% or below -95% are dropped and counted.
* **Control:** at the same minute m, enter every other pool name in the same prior-ATR%-decile of that
  session's pool and exit at the same close. Excess = trade return - control mean. This removes the
  market's move after m and the volatility tilt.
* **Inference:** first average the excess within each session; Newey-West SE across sessions, with lags
  equal to the horizon (minimum 1). MDE (80% power, two-sided 5%) = 2.8 x SE. Arm vs B0: difference of
  the session-mean series on sessions where either fired (a missing arm counts as no trade), with the
  same SE.

## Decision rule (test period, primary d+5 excess)

* **Works:** mean > 0, Holm-adjusted p < 0.05 across the four tested arms (B0, E1, E2, E3), positive in
  at least 3 of the 4 test years (2023, 2024, 2025, 2026 to Sep), and still positive after dropping the
  5 best sessions.
* **Doesn't work:** the 95% CI upper bound is below +0.5% (a realistic swing edge), or the mean is <= 0
  with MDE <= 1%.
* **Can't tell yet:** anything else, with "needs about N more sessions with trades" from the observed SE.
* **Earlier is better** (the user's question): an E arm beats B0 if its d+5 excess minus B0's is > 0
  with t >= 2. The same-day and d+1 comparisons are reported as secondary.
* **Only an arm that Works gets wired** into the page, as a new alert version. If none works, the report
  says so and names the next testable variant.

## Descriptive only (not evidence)

MU 2026-11-25 from the case-study minute bars: when each arm would have fired, at what price, and how
far off the low.

## Amendments (logged before the dev run)

1. **Peers come from the session's own pool**, not from the whole fetch set. The fetch set includes names
   that join the pool over the next 20 sessions, and that is future information. Logged 2026-12-19
   02:50 ET, after a 50-session code smoke test (July-Sept 2021, dev) and before any dev summary.
2. **Early-close (13:00) sessions are left out** as event days (about 3 a year). They are still counted
   in the volume baseline.
