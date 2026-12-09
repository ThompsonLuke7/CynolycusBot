# ES order-book walls at options and TA levels (started 2026-12-06)

## 1. Question

When price reaches a level, does a large resting order in the ES book at that price change what happens next?
The user wants three layers combined (user, 2026-12-04/06): TA levels, options (dealer) levels, and order-book
levels, with price matched to levels by tolerance bands rather than exact equality, and a check of whether
level reliability depends on the day's context (other equities, VIX, regime, trend versus chop).

Why ES: SPY's book is split across ~16 exchanges with a third of volume off-exchange, and our feeds show only each
venue's best quote ([order flow README, sections 7-9](../order_flow_2026-12-02/README.md)). ES trades on one exchange
(CME), so its full book is the whole lit market for the contract. ±$5 of SPY ≈ ±50 ES points.

Sessions: the 62 unsealed full sessions with live Amethyst SPY options-level snapshots
([`level_days.txt`](./level_days.txt): 2026-06-12..2026-09-30 and 2026-12-01..04; median 362 snapshots a session).
The sealed window 2026-10-01..2026-11-30 and early closes are excluded. The 160 random SPY sessions of the order
flow study were not used for this test because only 8 of them have live options levels.

## 2. Pilot: is the data fit for the question? (2026-12-06, data checks only, no outcomes)

Five sessions, one a month ([`pilot_days.txt`](./pilot_days.txt)), Databento `GLBX.MDP3` MBO for the front contract
(`ES.v.0`), window [00:00 UTC, 16:15 ET). Billed $6.72 for the five sessions plus $0.08 for the reference slices,
all from the $125 signup credit. Scripts: [`01_pilot_checks.py`](./01_pilot_checks.py) and
[`02_reference_check.py`](./02_reference_check.py) and [`02b_schwab_alignment.py`](./02b_schwab_alignment.py). Outputs are in `outputs/`.

| Check | 06-17 | 07-23 | 08-19 | 09-14 | 12-03 |
|---|---|---|---|---|---|
| Contract | ESU6 | ESU6 | ESU6 | ESU6 | ESZ6 |
| MBO records | 17.2M | 15.9M | 11.7M | 9.3M | 17.4M |
| Opens with Clear + snapshot Adds at 00:00 UTC | yes | yes | yes | yes | yes |
| Cancels/modifies of unknown orders, over-cancels, bad prices | 0 | 0 | 0 | 0 | 0 |
| Crossed or locked book at the 391 minute marks | 0 | 0 | 0 | 0 | 0 |
| Regular-session trades with no resting size at the price hit | 0% of 533k | 0% of 421k | 0% of 321k | 0% of 168k | 0% of 369k |
| Correlation of ES and SPY 1-minute returns | 0.999 | 0.999 | 0.997 | 0.996 | 0.985 (Schwab SPY) |
| ES/SPY ratio, mean (within-day sd) | 10.109 (0.001) | 10.082 (0.0007) | 10.051 (0.0003) | 10.021 (0.0004) | 10.033 (0.0005) |
| Minute marks with resting orders past ±50 points | 100% | 100% | 100% | 100% | 100% |
| Price levels with orders within 50 points, per side (median) | 200 | 200 | 200 | 200 | 200 |
| Largest level within 50 points (median contracts; × median level) | 150 (7×) | 882 (34×) | 163 (5×) | 169 (8×) | 149 (6×) |

Exact reference check against Databento's own derived schemas from the same CME feed (2026-09-14):

- `bbo-1s` (best bid/ask each second, full regular session): prices 100%, prices and sizes 99.998% of 46,774 slots.
- `mbp-10` (10 levels per side at every book event, 11:00-11:10 ET): 99.99% of 5.4M price/size slots at
  complete-event records (`F_LAST`). Including mid-event records it is 99.3%; that gap is mid-update states, not rebuild errors.
- Schwab-recorded `/ES` (12-03, independent feed): best bid/ask exact 56%, mid within one tick 90% at the same second.
  Shifting Schwab's clock by +0.5 s gives 66% and 95%. The gaps over 4 ticks cluster in the first minutes after the
  open. This fits Schwab's delay and roughly one conflated update a second; it is not a rebuild error.

Read-out:

- **The data is fit for the question.** The book rebuilds exactly. Orders rest at every tick out to and past ±50
  points (±$5 of SPY), and the largest level within that range is typically 5-8× the median level (34× on 07-23).
- **Convert levels with the measured ratio, never a constant 10.** ES/SPY moved from 10.109 in June to 10.021 in
  September as the futures premium decayed toward expiry. Within a day it is stable (sd ≤ 0.001, about 0.07 ES
  points per SPY dollar at most).
- Snapshot timing: the book is read where the previous record ended an exchange event (`F_LAST`); p99 delay from
  the minute mark to that read is under 0.1 s.
- Saved for the study: every price level within ±60 points at each regular-session minute
  (`outputs/book_minutes/{day}.parquet`).

## 3. Test design: frozen in [`03_preregistration.md`](./03_preregistration.md)

Status: **frozen 2026-12-06** (SHA-256 `bf44e8c5…`). Two amendments followed, both before any outcome was computed
(final SHA-256 `7855090679a5967e60f4bed5471c7c05a8453c2dc893d64e321f5d0ce08a3c50`). The draft below is the original summary; see section 4 for what changed.

**Tolerance everywhere (user rule, 2026-12-06).** No check uses exact price equality. Every comparison is a band
scaled to volatility, plus a graded membership:

- ATR = SPY 14-session average true range from prior sessions only, converted to ES points with the ES/SPY ratio
  at the decision time.
- **Touch:** price comes within the band of a level. Primary band = 0.10 × ATR (about $0.7-1.0 of SPY, 7-10 ES
  points at recent volatility). Sensitivity bands are 0.05 and 0.20 × ATR. All three are reported, and the primary
  band decides. The example "a level at 10.50, price reaches 10.45" counts as a touch whenever 0.05 is inside the band.
- **Membership (fuzzy logic):** μ = max(0, 1 − distance / band). It is 1 at the level and falls linearly to 0 at the
  band edge, so a wall 0.25 points from a gamma level counts as almost the same zone.
- **Anchored, not chained:** each level keeps its own band. Levels are never merged transitively. Chain-linking
  produced a 2.3-ATR blob in the intraday structure module.
- **Outcome with wick tolerance:** from the touch, race over the next 30 minutes. HOLD = a 1-minute close 0.15 ×
  ATR back on the approach side. BREAK = a 1-minute close 0.15 × ATR through the level. A poke through that stays
  inside the band and comes back is not a break. Bars that reach neither side are TIMEOUT.
- **Re-arm:** a level can be touched again only after price has been at least 2.5 bands away. At most 3 touches per
  level per session. Decisions run 10:00-15:30 ET.

**Layers at decision time t** (SPY levels converted to ES at the ratio at t):

- Options: the latest Amethyst SPY ladder snapshot at or before t: call wall, put wall, flip, and the top
  strength-ranked magnets.
- TA: prior-day high, low and close, the ES overnight high and low (18:00-09:30 ET), the 09:30-10:00 range high
  and low (armed from 10:00), and round $5 SPY multiples.
- Book wall: a price level within the band whose resting size is ≥ 5× the median level size within ±50 points
  at t, and that has stayed ≥ 3× the median for the previous 5 minutes, so a quote that flashes in does not count.
- Confluence score at a touch = sum over the three layers of the highest membership of any level of that layer.

**Hypotheses** (unit of inference: session; CIs from a session-clustered bootstrap; MDE reported with every result):

- H1 walls: touches with a book wall in the band hold more often than touches of the same level types without one.
- H2 wall state: walls still at least 50% of their 5-minute-prior size when price enters the band ("held") hold more
  often than walls that shrank ("pulled"). Only state at t is used; changes after t are outcome, not input.
- H3 absorption: traded volume at the level during the touch minute is at least the wall's displayed size while the
  wall is still at least half its size at t (refilled). Absorbed touches hold more often than other wall touches.
- H4 confluence: the hold rate rises with the confluence score (trend test across score tertiles), and all three
  layers together beat each single layer.
- H5 day context (user hypothesis): level reliability depends on the day. All inputs are measured at t from data up to t:
  - VIX: previous close percentile, and VIXY change since the open.
  - Cross-market agreement: the share of QQQ, IWM, DIA and sector ETFs moving the same way as SPY since the open.
  - Trend versus chop so far: SPY efficiency ratio since the open (|net move| / sum of 1-minute moves), and range
    so far against the frozen expected range of `signals/market_regime/intraday_state.py`.
  - Regime: as of the prior close.
  - Prediction: levels hold more in chop states and break more in trend states.
  - Cut points are calibrated on the 160 random SPY sessions of the order flow study, which have no ES or level
    outcomes and only 6 overlapping days, so they are not fit on the test days.
  - **Leak guard:** a day is never classified by how it ended. The retracted Meta breadth gate used a forward
    trend label.

**Controls:**

- Placebo prices drawn at the same distance distribution from the session open, with and without walls. This shows
  whether walls matter anywhere or only at levels.
- A shuffled-wall null that moves walls to other sessions' positions.

**Power (rough; exact MDE comes with the result):**

- 62 sessions with an estimated 8-15 touches each give an MDE of roughly 10-15 percentage points on hold rates.
  H1-H3 use subsets and H5 halves the sample, so smaller effects there are "not measurable here", not "absent".
- More sessions cost about $1.15 each. Every new trading day adds live options levels.
- Two further sources need decisions: the 88 random sessions with only reconstructed end-of-day options levels,
  and unsealing Oct-Nov 2026, which is the user's call.

## 4. Freeze, amendments and build status (2026-12-06)

**Amendments (each a dated section of the pre-registration, made before any outcome).** Decision-time diagnostics on
the 7 sessions downloaded so far (event counts and book measures only) found two design faults:

1. **WALL measured band width.** The original rule (largest level in the band ≥ 5× the median level) flagged 53% of
   touches, because the largest of ~37 levels is ~5× the median by construction.
   - Amendment 1 compared the zone with same-width zones up to 50 points away. It still flagged 40% (median
     percentile 1.00), because resting size per level falls with distance from the inside quote, and touched levels
     always sit near the inside.
   - **Amendment 2 (deciding):** compare the zone with the same distance from the best quote at every earlier minute
     of the same session. WALL needs the top 10% at the touch and the top 25% for the 5 minutes before.
   - On the 7 sessions this flags 5.7% of real touches (k = 0.10). Zones at real levels rank at the 68th percentile
     of their own session history (median), against the 25th for placebo zones. That is decision-time data, not an
     outcome, and rests on 11 placebo events.
   - The registered and Amendment 1 rules are still reported, without a decision.
2. **The placebo control barely touched.** Random prices fixed at 10:00 produced 6 events against 70 real ones. It
   is replaced by the QQQ test's E16 design: each real level shifted ±0.5 ATR, kept only if at least 0.10 ATR from
   every real level.
   - It still yields few events (11 against 70), because real levels are dense: about 20 within ±2 ATR, roughly one
     every $2 of SPY. Few prices are more than a band from some level.

**Implementation details the pre-registration left open:**
- Strike-based options levels are tracked by strike.
- The gamma flip is one track that moves with each snapshot, so a touch can occur when the flip moves into price.
  One such event appears on 2026-06-17.
- SPY-denominated levels are re-converted at every bar with that bar's ratio.

**Checks before any outcome:**
- All 81 events on the 7 sessions meet the touch rule against raw bars. The one exception is the moving-flip case above.
- Decision times run 10:01-15:03.
- `07_tests.py --self-test` recovers a planted +25 pp wall effect (+19.5 pp, CI [+8, +30]) and a planted null.
- The real run refuses to start until all 62 sessions have ES data, and refuses if the pre-registration hash changes.

**Projected power (from the 7-session event rates, before any outcome):**
- About 10 events a session gives ~620 real events at k = 0.10.
- **H1 (walls):** about 35 wall events, MDE80 ≈ 25-30 pp. Only a very large wall effect is measurable on 62 sessions.
  (Outcome: walls were 14% of real touches, not 6%, so the realised H1 MDE80 was 10.8 pp.)
- **H2/H3:** PRE-WALL subsets of ~160 events.
- **H4/H5:** use all events, MDE ≈ 10 pp.
- More H1 power needs more sessions: forward days (about $1.15 each, about 10 events), or the sealed Oct-Nov window
  (the user's call).

**Build status:**
- ES MBO: all 62 sessions. The first attempt stopped at 7 with Databento `402` (account spending limit). The user
  raised it, and the remaining 55 downloaded on 2026-12-06 ($72.74 in total for the 62).
- Alpaca minute bars (SPY, VIXY, 15 ETFs; 216 sessions) and SPY daily bars: complete. Every session has 390 SPY bars.
- SPY SIP trades and quotes: complete for all 62 sessions (56 fetched 2026-12-06, finished 12:20 ET).
- `05_session_artifacts.py`, `06_events.py` and `07_tests.py` ran on all 62 sessions; results are in section 5.


## 5. Results (run once 2026-12-06 on all 62 sessions; prereg SHA-256 7855090679a5…)

Label: in-sample research on unsealed data (2026-06-12..09-30 and 12-01..04). Not a trading rule; no costs. No session
excluded. Data cost $72.74 of ES MBO plus $0.08 of reference slices, all from the $125 signup credit. Outputs:
`outputs/results.json`; events with outcomes in `Data/research/es_book_levels/events_outcomes_k*.parquet`.

At k = 0.10 there are 495 real events (HOLD 324, BREAK 50, TIMEOUT 121) and 61 placebo events (37 / 8 / 16).
Hold rate = HOLD / (HOLD + BREAK).

**Pre-registered tests** (session bootstrap; percentage points):

| Test | Groups (hold rate, n) | Difference [95% CI] | MDE80 | Result |
|---|---|---|---|---|
| H1 wall vs no wall (primary) | 92.3% (52) vs 85.7% (322) | +6.6 [−1.6, +13.2] | 10.8 | not measurable here (shuffle p 0.14) |
| H1 at placebo prices | 100% (4) vs 80.5% (41) | +19.5 [+5.8, +30.0] | 17.7 | 4 wall events; uninformative |
| H1 real − placebo | | −12.9 [−24.9, +1.0] | | — |
| H1 as registered (5× median) / Amendment 1 rule | | +1.7 [−6.7, +9.7] / +8.2 [−0.5, +15.0] | ~11-12 | reported only |
| H1 at k = 0.05 / k = 0.20 | | −3.6 [−18.0, +8.1] / +7.7 [+0.0, +15.6] | 18.8 / 11.5 | sign not stable across bands |
| H2 held vs pulled (PRE-WALL) | 94.4% (90) vs 100% (2) | — | — | untestable: only 2 of 92 pre-existing walls were pulled |
| H3 absorbed vs other (PRE-WALL) | 94.7% (57) vs 94.3% (35) | +0.5 [−9.5, +10.3] | 14.0 | no difference |
| H4a slope of hold on confluence score S | per unit of S | +4.2 [−5.7, +12.1] | 12.6 | not supported |
| H4b 3 layers vs 1 layer | 97.1% (34) vs 82.2% (101) | +14.9 [+3.5, +22.7] | 13.9 | positive; not in the Holm decision set |
| H5 chop vs trend (user hypothesis) | 87.3% (237) vs 85.4% (137) | +1.9 [−6.5, +9.9] | 11.4 | not supported |
| H5 secondary: ETF agreement / VIX / VIXY | | −1.2 / −3.4 / +5.1 (all CIs span 0) | 11-18 | no effect measurable |
| H5 secondary: regime vote ≥ 4 vs 0-3 | 100% (17) vs 86.0% (357) | +14.0 [+8.5, +19.3] | — | 17 events on a few sessions; not interpretable |

Holm over H2, H3, H4a and H5: none supported. Descriptive, not pre-registered: real levels against placebo prices
hold 86.6% vs 82.2%, +4.4 [−6.6, +13.9].

**Exploratory, not pre-registered: most of the hold rate is the start position**
([`08_mechanical_baseline.py`](./08_mechanical_baseline.py), `outputs/mechanical_baseline.json`).

- The race starts at the touch bar's close, which usually sits on the approach side, so the HOLD line is nearer
  than the BREAK line.
- A driftless random walk would hold 83.5% of real events and 81.7% of placebo events by position alone. Actual:
  86.6% and 82.2%.
- Excess hold (actual minus random walk) is +3.1 pp at real levels and +0.5 pp at placebo prices. Real against
  placebo: +2.6 [−4.9, +8.9].
- **Walls:** +5.0 [−1.7, +11.4], the same conclusion as H1.
- **Day context:** chop against trend is +1.8 [−6.1, +9.2].
- **All three layers against one layer:** +13.1 [+3.9, +20.4], which survives the correction.

Excess hold by the layers present (exploratory; random-walk expectation in brackets):

| Layers at the touch | Events (sessions) | Hold | Excess hold |
|---|---|---|---|
| TA only | 78 (30) | 80.8% [81.3%] | −0.5 |
| OPT only | 23 (12) | 87.0% [87.6%] | −0.6 |
| TA + wall | 12 (8) | 83.3% [86.9%] | −3.6 |
| OPT + wall | 6 (5) | 83.3% [83.4%] | −0.1 |
| TA + OPT | 221 (53) | 87.3% [83.6%] | +3.8 |
| **TA + OPT + wall** | **34 (23; every month)** | **97.1% [84.5%]** | **+12.5** |

Read-out:

- **Single levels.** On their own, TA levels, options levels and book walls do not hold price measurably better
  than a random walk or a random price at this resolution (MDE about 11 pp).
- **The one lead is stacked confluence.** Where a TA level, an options level and a persistent ES wall coincide
  within the tolerance band, 33 of 34 touches held, +12.5 pp above the random-walk expectation.
  - It matches the user's three-layer thesis.
  - It is a secondary comparison, found partly through a breakdown done after seeing results, on 34 events. It is
    a lead to confirm, not a finding.
- **Day context.** Trend versus chop, VIX, cross-market agreement and regime show no measurable effect on level
  reliability, except a 17-event regime cell too small to read.
- **Walls before arrival.** Pre-existing walls are almost never pulled as price arrives: 2 of 92 fell below half
  their size.

## 6. Next steps

1. **Confirm the confluence lead on data it has not seen.** One pre-registered test: TA + OPT + wall touches have
   positive excess hold over the random-walk baseline and beat TA + OPT without a wall.
   - The outcome is excess hold, not the raw hold rate.
   - Candidate data: forward sessions from 2026-12-07 (about 0.55 such events per session, so roughly 60 sessions
     for a similar count; about $1.15 a session), or the sealed Oct-Nov 2026 window (about 42 sessions; the user's
     call).
   - Size check (2026-12-07; one-sided exact binomial, alpha 0.05, random-walk hold 84.5%, 0.55 events a session):
     42 sealed sessions alone (~23 events) need 23/23 held and have 50% power even if the true hold is the 97% seen
     here, 19% at 93%. 90 sessions (~49 events, ~$103): 94% / 55%. 120 sessions (~66 events, ~$138): 99% / 68%.
     No older sessions qualify (options-level snapshots start 2026-06-12), so the pool is the sealed window plus
     forward sessions, which can be bought from Databento after each day; no live depth feed or recording is needed.
2. **H1 next variants (fixed in the pre-registration):** wall as a share of facing depth within ±10 points;
   1-second decision resolution. The outcome measure should change to excess hold in any rerun.
3. SPY SIP trades and quotes now exist for all 62 sessions (fetch finished 2026-12-06). They are not needed for these results; they
   are for SPY-side follow-ups.

## 7. Replay page for human review (added 2026-12-06 evening)

`UI/level_replay_dashboard.py` (Level Replay, port 8780, Research & data menu; standalone:
`PYTHONPATH=. .venv/bin/python -m UI.level_replay_dashboard`) streams any of the 62 sessions bar by bar. It shows:

- the study's levels (from this folder's `levels_at`), with their bands and arming state;
- the ES resting-order book as a heatmap, plus the depth at the play head;
- market context (ER vs the calibration cut, ETF agreement, VIXY, VIX percentile, regime votes);
- every counted touch, with its measures, wall history and outcome race;
- every reach of a band that was not counted, with the reason (gap-through, touch cap, before 10:01, not armed).

Parity: the page re-runs the touch loop with tracing and re-races outcomes. It reproduces the frozen output on all
62 sessions at k = 0.05, 0.10 and 0.20:

| Band | Counted touches (real) | Placebo touches |
|---|---|---|
| k = 0.05 | 932 | 42 |
| k = 0.10 | 495 | 61 |
| k = 0.20 | 191 | 92 |

All 1,813 outcomes match. There were 0 mismatches.

Reviewer flags (missed or extra touches, missing or misplaced levels, agree or disagree) are appended to
`Data/research/es_book_levels/review_flags.jsonl`. Any rule change drawn from those flags is EXPLORATORY on these
sessions, because their outcomes are known. It needs unseen sessions to confirm.

Two things the page makes visible that the tables did not:

- **Some confluence holds are certain from the start.** Example: 2026-07-13 10:16, a TA + options + wall touch. The
  touch bar had already closed past the hold line, so the random-walk hold is 100% and the excess is 0.
- **TA and options scores count levels that had no armed touch of their own.** μ_TA and μ_OPT score every real level
  inside the band. Example: 2026-06-23 12:09 is a 3-layer event with no members. The detail panel lists those levels.

## Sources

- Databento documentation (accessed 2026-12-05/06): [limit order book example](https://databento.com/docs/examples/order-book/limit-order-book)
  (rebuild rules), [MBO schema](https://databento.com/docs/schemas-and-data-formats/mbo) (side, flags, price
  encoding), [GLBX.MDP3 dataset notes](https://databento.com/docs/datasets/glbx-mdp3) (F_LAST, trades and fills,
  00:00 UTC snapshot), [MBO snapshot convention](https://databento.com/docs/standards-and-conventions/mbo-snapshot),
  [usage pricing and data credits](https://databento.com/docs/faqs/usage-pricing-and-data-credits).
- Data/API: Databento `GLBX.MDP3` historical `mbo`, `bbo-1s` and `mbp-10` via `databento` 0.92.0; Alpaca SIP trades
  and NBBO quotes; Schwab streamer recordings (`LEVELONE_FUTURES`, `LEVELONE_EQUITIES`) from
  `scripts/stream_recorder/schwab_book_recorder.py`; internal Amethyst SPY gamma-ladder snapshots
  (`Data/dealer_positioning/SPY/snapshots`).
- No papers or articles were used.
