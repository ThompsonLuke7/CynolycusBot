# Group state: does a deteriorating group keep underperforming? Pre-registration

Fixed 2026-11-30 01:20 ET, **before any group-state value was computed**. The state rule in
`signals/group_state/state.py` (`STATE_RULE_VERSION = "group-state@1"`) was written to this document
before either the shadow log or any reconstruction ran.

The one sealed-window episode we looked at (Oct–Nov 2026,
`research/ai_correction_groups_2026-11-27/`) motivated the idea. Its thresholds are round numbers
chosen without fitting.

## Question

The user's goal (2026-11-29) is to cut long exposure in a group, or add short positioning, once the
group's conditions keep getting worse and money is moving elsewhere. The AI trade in Oct–Nov 2026
is the motivating case.

A rule like that only helps if a deteriorating group keeps underperforming *after* the state is
known. Group-level continuation is not market timing. The 40-year regime work (E1/E7) found that
shorting the whole market on a bearish regime loses, and that de-risking momentum by market regime
is backwards. This tests the cross-sectional version.

## Hypotheses

- **H1, continuation.** Groups in `BREAKDOWN` underperform SPY over the next 10 and 20 sessions,
  measured from an executable entry.
- **H2, beyond momentum.** The state's flag count predicts forward group-relative return after
  controlling for the group's own trailing 20- and 60-session relative return. That is, it is more
  than plain group momentum.
- **H3, module policy.** This is interpreted only if H1 passes.
  - **H3a:** removing momentum candidates whose group is in `BREAKDOWN` improves net expectancy more
    than removing the same number of random candidates.
  - **H3b:** a sleeve that shorts `BREAKDOWN` groups earns a positive net Sharpe.

## Data (research only)

| Item | Rule |
|---|---|
| Bars | `Data/research/bars_1d_sip_adj_pit/` (adjustment=all, includes delisted names), 2016-01..2026-09-24 |
| Universe per month | `Data/research/pit_universe/securities.parquet` stocks. At each month start: lagged close ≥ $5, and top 1,500 by the median dollar volume of the prior 60 sessions. |
| Corporate actions | `core.corporate_actions.suspect_sessions` non-organic gaps → that day's return is NaN. Levels are rebuilt from guarded returns. |
| **Validation** | Decision dates 2017-01-01 .. 2026-05-14, minus h sessions at the end (embargo = horizon) |
| Sealed window 2026-05-15+ | **Not used.** It is contaminated for this hypothesis: the Oct–Nov episode was examined. Confirmation comes from forward data (below). |

## Groups: mechanical, so no outcome knowledge enters membership

Membership is fixed at each month start m from data before m, and held for the month.

- **Family B (primary): residual PCA baskets.** These are trades the market itself is making.
  - Take daily returns of the month's universe over the prior 120 sessions. Keep names with at
    least 100 observations.
  - Residualise each name on SPY by OLS over the same window, then standardise.
  - Run PCA (SVD) on the names × days matrix. For each of the top 8 components, the 30 names with
    the largest positive loadings form basket `k+` and the 30 most negative form `k−`. That gives
    16 baskets a month; the sign is arbitrary, so both are kept.
  - A basket needs at least 20 members with bars on the decision date.
- **Family A (secondary): correlation sectors.**
  - Source: `Data/research/sector_history_pit/sector_assignments_pit.parquet`.
  - Only confident rows count: correlation − runner-up ≥ 0.05.
  - A group needs at least 20 such members.

**Not used historically:**
- v4 or dynamic themes (curated June 2026; not point-in-time before 2026-11-18);
- news (2026-only, no availability stamps before 2026);
- social data (none exists).

## State: `group-state@1`, identical code to the live shadow (`signals/group_state/state.py`)

**Inputs.** For a group with members M (fixed for the month), on session t, using bars up to t only:
- G = equal-weight mean of the members' guarded daily returns (members with a return that day);
- B = benchmark, **SPY** for the pre-registered label. The live shadow also logs a QQQ version as
  description only;
- `rel` = cumprod(1+G) / cumprod(1+B).

**Components:**

| Component | Definition |
|---|---|
| `rel_vs_sma50` | rel / SMA50(rel) − 1 |
| `rel_slope20` | rel_t / rel_{t−20} − 1 |
| `breadth20` | share of members whose guarded level is above their own 20-session SMA |
| `capture_asym20` | down-capture − up-capture of G vs B over 20 sessions; capture = mean(G on B's up days) / mean(B on its up days), and likewise for down days |
| `lower_high_share` | share of members whose max guarded high over sessions t−19..t is below their max over t−59..t−20 |
| `dd63` | G index / its 63-session max − 1 (reported; not a flag) |

**Flags and label:**

| Flag | Condition |
|---|---|
| F_trend | `rel_vs_sma50 < 0` **and** `rel_slope20 < 0` |
| F_breadth | `breadth20 < 0.35` |
| F_capture | `capture_asym20 > 0.25` |
| F_lowerhigh | `lower_high_share > 0.60` |

- `n_flags` = number of true flags, 0–4.
- `BREAKDOWN` if n_flags ≥ 3.
- `WEAKENING` if n_flags = 2.
- `STRONG` if n_flags = 0 and `rel_vs_sma50 > 0`, `rel_slope20 > 0` and `breadth20 > 0.65`.
- `NORMAL` otherwise.
- If any component is NaN, the state is `UNKNOWN`.

## Outcomes

- **Entry and exit:** enter at the open of t+1 and exit at the close of t+h, for h ∈ {10, 20}.
- **Group return:** the equal-weight return of the members fixed at t. A delisted member exits at its
  last close.
- **Outcome measured:** that return minus SPY's over the same window.
- **Costs** (H3 only): the round-trip price bands of `run_subset_eval.COST_BANDS`; shorts add a
  3%/yr borrow cost.

## Statistics

- **Units:** (group, decision date). Overlapping windows are handled with a week-block bootstrap:
  blocks are ceil(h/5) weeks, all groups on a date share a block, and there are 1,000 draws.
- **H1:**
  - The main statistic is the mean forward relative return in `BREAKDOWN`, and that mean minus the
    mean in `NORMAL`.
  - **Placebo:** each group's state series is shifted in time by a random offset of at least 63
    sessions, wrapping within the validation window. This keeps each state's frequency and
    persistence. Report the percentile of the real statistic among 1,000 draws.
- **H2:** Fama–MacBeth, cross-sectional per date within a family:
  `fwd_rel_h ~ n_flags + rel_ret_20 + rel_ret_60`. Report the mean `n_flags` coefficient with a
  week-block bootstrap CI.
- **H3a:** take the Stage 3 validation OOF books (`L2_20__pit`, raw, inverse-vol, top 20%), plus
  the L0 top-3 book. Drop a candidate whose Family B group or Family A sector was in `BREAKDOWN` at
  the prior session's close. Compare against 1,000 random drops of the same count per bar, net of
  costs.
- **H3b:** each session, open a 20-session short tranche, equal-weight, in every Family B
  `BREAKDOWN` basket's members. Mark daily, run all phase offsets, and include costs and borrow.
  Report CAGR, Sharpe and the daily-marked MDD. Compare against the shifted-state placebo.
- **Breakdowns:**
  - by evaluator block (`pre_2022`, `2022_bear`, `2023_recovery`, `2024_trend`, `2025_chop`,
    `2026_rotation`);
  - by the 7-vote market regime.
- **MDE:** report the MDE for every primary statistic. A null whose MDE exceeds about 1% per 20
  sessions is "not measurable here".

## Pass rules (Family B primary; Family A by the same rule, reported as secondary)

| Test | Passes when |
|---|---|
| H1 | h=20 `BREAKDOWN` mean relative return < 0 with the 95% CI upper bound < 0, **and** it beats ≥ 95% of placebo draws, **and** it is negative in ≥ 4 of 6 blocks |
| H2 | the h=20 `n_flags` coefficient is < 0 with a 95% CI excluding 0 |
| H3a | the filtered book's net mean beats ≥ 95% of random-drop draws **and** is ≥ the unfiltered book's net mean |
| H3b | the net Sharpe 95% CI lower bound is > 0 **and** it beats ≥ 95% of placebo draws |

h=10 is reported, not ruled on.

**If H1 fails:** state the MDE.
- If it is underpowered, the next variant is weekly decisions with a 40-session horizon.
- If it is a measured null, the next variant is a state with only F_trend and F_breadth (fewer,
  sturdier flags).
- If both of those fail, the class "price-only group state predicts continuation" is exhausted for
  the 1–4 week horizon.

## Forward evaluation: what the historical test cannot cover

The shadow log (`signals/group_state/shadow_log.py`, nightly post-stamp, from 2026-11-30) records:
- the AI-trade narrative basket `ai_trade_v1` (v4 themes dated 2026-06-03, mechanical rule in
  `signals/group_state/baskets.py`) and its subgroups;
- an exposure-weighted version;
- the news, regime, credit and rotation context.

Rules for the forward read:
- **No trading.**
- **First read 2027-05-31:** label vs the realised next-20-session relative return, per group.
- With one narrative group, this is monitoring (sign flips, bugs, the news components'
  behaviour), not confirmation. Confirmation of H1 comes only from the historical test plus a later
  forward extension of the PIT data.

## Implementation notes (fixed in code before the first run, 2026-11-30 01:20 ET)

- **Membership over the lookback.** A session in month m uses month m's frozen members, applied
  over the whole rolling lookback: a basket index rebuilt from its current constituents. That uses
  past prices only.
- **Corporate actions.** On top of the shared 4× gap guard, an opening gap within 3% of a common
  split ratio (2, 3, 4, 5, 10, 1.5, 20, or their inverses) sets that day's return to NaN. The live
  shared cache is mostly unadjusted, and the PIT research bars are adjusted, so the guard is
  harmless there.
- **Lower highs and breadth are absolute**, not benchmark-relative. In a falling market, a group
  that is only *relatively* strong can still show lower highs (found by a unit test). This is the
  pre-registered definition and is not changed.
- **Shadow-only parameters** (the narrative basket is not part of the historical test):
  - minimum members present = max(5, min(20, ceil(0.7·n))) for the small narrative subgroups;
  - exposure members = liquid stocks (PIT `stock` or shared-universe `stock`, never funds) with an
    AI-residual loading ≥ 0.5 and t ≥ 3, over the 120 sessions before the month;
  - news window = the 5 sessions ending at the decision session; available by the next open, or by
    the run time if that is earlier.

## Extension, registered 2026-11-30 16:45 ET (before ANY historical-test code ran)

**Motivation, from the user:** the reconstruction's `hyperscalers` BREAKDOWN on 10-16 was not true
of AMZN, which fell 3.7% from 10-06 to 11-20 and was BREAKDOWN on its own on only 4 of 38 sessions.
MSFT never flagged. NVDA, AVGO and ORCL drove the group (`02_hyperscalers_by_stock.py`). A group
label can hide members that are holding up. The user also asked whether a lower timeframe would flag
earlier.

**H4, stock level ("both agree").**
- Stock state = `group-state@1` applied to the single stock, with min_members = 1, so breadth and
  lower-high become 0/1 for the stock itself. Vectorised as `state.stock_components`; a test checks
  it equals `group_components` on one-member groups.
- Each stock's group = its Family A sector that month (confident rows only).
- Unit: (stock, date) over the month's liquid universe.
- Outcome: the stock's open(t+1) → close(t+h), minus SPY.
- **H4a:** among stocks whose sector is `BREAKDOWN`, the mean h=20 outcome of stocks whose own state
  is `BREAKDOWN`, minus that of stocks whose own state is `NORMAL`/`STRONG`.
  **Passes** when it is < 0 with the 95% week-block CI upper bound < 0, **and** it beats ≥ 95% of
  200 placebo draws, **and** it is negative in ≥ 4 of 6 blocks. Placebo: each stock's own state
  series is shifted in time by at least 63 sessions.
- **H4b** (reported, not ruled on): the outcome of stock `BREAKDOWN` when its sector is
  `NORMAL`/`STRONG` (idiosyncratic breakdowns).

**H5, lower timeframe (4H clock).**
- Bars: `Data/research/bars_1h_sip_adj/`, resampled to 4H with the momentum module's resampler.
  There are two bars a session. The first bar starts at 10:00 ET (09:30–10:00 is missing, a known
  gap). The afternoon bar can carry an after-hours print.
- The same `group-state@1` code runs on 4H bars with the same bar counts, so every window covers
  about half the calendar time. This is the "faster" arm.
- Decisions are made at each 4H close. The outcome runs from the next 4H open to the close of
  session t+h.
- **Groups:** Family A sectors (the 4H panel for the PCA baskets is out of scope this round).
- **Metrics vs the daily clock on the same groups:**
  - the H1 statistic;
  - **lead time** = for each daily `BREAKDOWN` onset (the first day after ≥ 5 non-`BREAKDOWN` days),
    sessions from the 4H clock's first `BREAKDOWN` within the prior 20 sessions to that onset;
  - **false-alarm rate** = the share of onsets (per clock) after which the group *beat* SPY over the
    next 20 sessions.
- **The faster clock is preferred only if** its own H1 passes, the median lead is ≥ 1 session, and
  its false-alarm rate is ≤ the daily rate + 10 pp. Otherwise the daily clock stays.

**Run order:** H1, H2 and H4 now (daily); H5 next. H3 only if H1 passes (unchanged).

## Deviation log

(Changes after the first run go here, dated, and make the results they touch exploratory.)

- **2026-11-30 16:50 ET: test code, before any result.** The first draft of
  `03_historical_test.forward_returns` derived corporate-action flags from the reindexed price grid.
  Every missing day (delisted, halted, not yet listed) would then have voided its window, instead of
  exiting at the last close as specified: survivorship. It is now fixed to use each ticker's own
  bars. The run was stopped before producing output. No rule changed.
- **2026-11-30 16:55 ET: shadow log, not the test.** The server's startup catch-up (10:50 ET) logged
  session 11-30 from a partial intraday daily bar, because the logger did not stop at the last
  completed session.
  - Fixed: it now logs only sessions up to the last completed one, with a test.
  - The 10 group, 1 context and 64 rotation rows were moved to `quarantine_*.parquet` (kept, with the
    reason) so tonight's nightly logs 11-30 cleanly.
  - The 11-25 and 11-27 rows are valid: each uses data only up to its own session.
- **2026-11-30 16:55 ET: shadow additions, description only.** The shadow log now records sector
  groups (`sector:<ETF>`, the same confident-correlation rule as Family A, written monthly to
  `membership_sectors/`) and every liquid stock's own state (`stock_state_log.parquet`).
  - Scales: market = regime vote, sector, AI group, stock.
  - Motivated by the AMZN observation. No historical rule changed.

- **2026-11-30 17:01 ET: results** (README "Historical test results" and "H5").
  - H1 fails on both families as a measured null (MDE 0.6–0.8%).
  - H2 fails.
  - The pre-registered 2-flag variant fails (MDE 0.7–1.0%).
  - H4a fails with the opposite sign: stock-level reversal, robust but exploratory.
  - H5: the 4H clock fails H1, and the daily clock stays.
  - H3 is not run, per the rule.
  - **The class "price-only group state predicts continuation over 1–4 weeks" is exhausted.**
  - The shadow log keeps running for forward monitoring and the news component only.
- **2026-12-01 00:28 ET: two data-handling bugs, found while building `context-block@1`.**
  - `stock_components` (the stock scale) counted sessions before a listing, or without a bar, as flat
    zero-return history. A stock listed the day before had a 50-session trend, and capture ratios reached
    −195.
    - Fixed: window components are NaN unless the name has returns on ≥ 90% of the window's sessions and,
      for slopes, a bar at the window's start. Tested.
    - Group components and every threshold are unchanged.
  - The shadow log's `liquid_stocks` took each name's last 60 bars without checking they were recent. EA
    (last bar 08-04) and PSTG (last bar 04-16) stayed "liquid" and were logged with fake components.
    - Their state was UNKNOWN, so no label was wrong.
    - Fixed: the last bar must be within 10 days of the month start. Tested.
  - **H4 rerun** (`06_h4_coverage_fix.py`): identical rows and the same +0.58% difference. The CI is
    [+0.08, +1.04] (bootstrap draws differ from 03 only through the RNG order), and the placebo is still
    0%. Short-history names were already UNKNOWN through breadth and lower highs, so the bug never reached
    H4.
  - `stock_state_log` rows for 11-30 used the old function. They stay, because the log is append-only.
    Read their components with care for the 26 names with short or gappy history. Rows from 12-01 on use
    the fixed code.
