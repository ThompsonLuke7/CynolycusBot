# Pre-registration: ES order-book walls at options and TA levels

**FROZEN 2026-12-06, before any touch outcome was computed.** Its SHA-256 is printed by `07_tests.py` and recorded in
the README and LIVING_SUMMARY. A later change is a new, dated section below, never an edit of this one. Bug fixes that
do not change a definition are logged in the README.

Code: `05_session_artifacts.py` (ES rebuild products), `06_events.py` (levels, touches, book and context measures;
no outcomes), `07_tests.py` (outcomes and every hypothesis, run once on all sessions).

## Sessions
The 62 sessions in `level_days.txt`. A session is excluded, and listed, if its ES rebuild shows any cancel of an
unknown order or any crossed or locked minute mark, or if SPY has fewer than 380 one-minute bars. Labels: in-sample
research on unsealed data (June-September and December 2026). This is not a trading rule; no costs are applied.

## Inputs (all known at the decision time t, the end of a one-minute bar)
- **ES** (`ES.v.0` MBO, rebuild as in `01_pilot_checks.py`):
  - 1-minute bars 09:30-16:00 ET from trades (close = last trade in the minute; a minute with no trade carries the
    previous close).
  - Aggressor volume by price per minute.
  - Book at every minute mark (all levels within ±60 points).
  - Overnight high/low from trades in [00:00 UTC, 09:30 ET).
- **SPY**:
  - Alpaca SIP raw 1-minute bars.
  - SIP raw daily bars, giving ATR14 (mean true range of the 14 prior sessions) and the prior session's high, low
    and close.
- **ES/SPY ratio** at t: the median over minute marks 09:31..t of ES mid / SPY close of the bar ending at that
  mark. SPY prices convert to ES as price × ratio_t, and ATR_es = ATR14 × ratio_t.
- **Options**:
  - The latest Amethyst SPY ladder snapshot with timestamp ≤ t. A snapshot older than 15 minutes means no options
    levels at t.
  - Levels from `strategies.dealer_positioning.levels._core_levels_from_ladder(ladder, spot, 0.9)`: call_wall,
    put_wall, gamma_flip, nearest_magnet, next_magnet_above, next_magnet_below (duplicates collapsed).
- **Context**:
  - Alpaca SIP raw 1-minute bars for VIXY and QQQ IWM DIA XLK XLF XLE XLV XLI XLY XLP XLU XLB XLC XLRE SMH.
  - Yahoo ^VIX daily closes (`Data/research/regime_40y/raw/20261204T2253/yahoo_vix.parquet`).
  - The daily regime vote (`Data/shared/market_regime/daily_regime.parquet` via `regime_vote.classify_frame`),
    using the prior session's row.

## Levels
- **TA:** PDH, PDL, PDC (SPY); ONH, ONL (ES); ORH, ORL (ES 09:30-10:00 high and low, usable from 10:00); RND
  (SPY multiples of $5 within ±2 ATR of the SPY 09:30 open).
- **OPT:** CW, PW, FLIP, MAG (the magnets above).
- **Anchors** = TA ∪ OPT.
- **PLACEBO anchors** (control), per session:
  - δ = (level − ES 09:30 open) / ATR_es for every anchor known at 10:00 (TA plus the 10:00 options levels).
  - Draw as many δ as the session has such anchors from the pool of all *other* sessions (seed 20261206).
  - Reject a draw within 0.10 ATR of any real level of the session (TA or any options level that day).
  - Placebo price = ES 09:30 open + δ × ATR_es(10:00), fixed for the day.

## Tolerance (no exact price equality anywhere)
- Band b = k × ATR_es. Primary k = 0.10; sensitivity k = 0.05 and 0.20 (H1 only, reported, not deciding).
- Outcome distance D = max(0.15, 1.5k) × ATR_es.
- Arm distance A = 2.5b.
- Membership of price x to level L: μ = max(0, 1 − |x − L| / b), equal to 1 if x crossed L.
- Each level keeps its own band. Levels are never merged transitively.

## Touches (decision bars ending 10:01..15:30 ET)
- **Arming:** a level is armed when a bar closes at least A from it. Approach side: s = +1 if that close is below
  the level, −1 if above.
- **Touch** on bar e if armed and the bar reaches the band:
  - s=+1: high ≥ L − b; s=−1: low ≤ L + b.
  - The close must not be past the band on the far side (s=+1: close ≤ L + b; s=−1: close ≥ L − b). A bar that
    closes past the band is counted as a gap-through, not an event.
- **After a touch:** the level disarms and re-arms only after another close at least A away. At most 3 touches per
  level per session.
- **Events:** touches on the same bar and side are grouped around an anchor without chaining:
  - The anchor is the touched level closest to the bar's extreme (high for s=+1, low for s=−1). Ties go OPT before
    TA, then by level order.
  - Other touched levels within b of the anchor join that event. The rest form further events by the same rule.
- Real and placebo anchors are processed separately.

## Book measures at event bar e (marks e−5..e)
- **Facing side:** asks for s=+1, bids for s=−1.
- med_m = median facing-side level size within 50 points of mid at mark m.
- Z_m = largest facing-side level size within b of L at mark m.
- **WALL:** Z_e ≥ 5·med_e, and Z_m ≥ 3·med_m at each of the marks e−5..e−1.
- μ_BOOK = membership of the largest qualifying level's price to L (0 without a WALL).
- **PRE-WALL:** Z_m ≥ 3·med_m at each of e−5..e−1.
  - HELD: Z_e ≥ 0.5·Z_{e−5}. PULLED otherwise.
- **ABSORBED:** a PRE-WALL event where aggressor volume toward the level in bar e at prices within b of L
  (buyer-initiated for s=+1, seller-initiated for s=−1) is at least Z_{e−1}, and Z_e ≥ 0.5·Z_{e−1}.

## Confluence
μ_TA and μ_OPT are the highest membership to the anchor L of any TA or OPT level present at t (1 for the anchor's
own layer). Score S = μ_TA + μ_OPT + μ_BOOK, from 0 to 3. Layers present = the number of the three above 0.

## Day context at t
- **Primary.** ER_t = |SPY close_t − SPY 09:30 open| / sum of |1-minute close changes| since 09:30.
  - cut(t) = the median ER at the same bar end across the 160 calibration sessions (`03_spy_sessions.txt`), which
    have no ES or outcomes.
  - CHOP if ER_t < cut(t), TREND otherwise.
- **Secondary:**
  - AGREE_t: share of the 15 ETFs whose return since 09:30 has SPY's sign. Split at the calibration median for
    the same bar end.
  - VIX: prior close percentile over the prior 252 closes. Split at 0.5.
  - VIXY: return since 09:30. Split at 0.
  - REGIME: prior session vote count 0-3 against ≥ 4.

## Outcome (computed only in `07_tests.py`)
- Race over bars e+1..min(e+30, the bar ending 16:00), first to occur:
  - HOLD: a close ≥ D back on the approach side (s=+1: close ≤ L − D).
  - BREAK: a close ≥ D through (s=+1: close ≥ L + D).
  - TIMEOUT: neither.
- Hold rate = HOLD / (HOLD + BREAK). The TIMEOUT share is reported.

## Hypotheses, statistics and decision rules
- **Unit of inference: session.** 2,000 session bootstrap resamples (seed 20261206) of pooled hold-rate
  differences.
  - 95% percentile CI. One-sided p = share of resampled differences ≤ 0. MDE80 = 2.80 × bootstrap SE.
  - Resamples with an empty group are dropped and counted.
- **H1 (primary):** real anchors, hold(WALL) − hold(no WALL) > 0.
  - SUPPORTED if the CI lower bound is > 0 and the estimate is ≥ +5 pp at k = 0.10.
  - Reported alongside: the same difference at placebo anchors; the difference of differences (real − placebo)
    with CI; k = 0.05 and 0.20; and a shuffled-WALL null (labels permuted across events of different sessions,
    2,000 times).
  - If not supported: "not measurable here" when MDE80 > 10 pp, otherwise "no effect at this resolution".
- **H2:** within PRE-WALL, hold(HELD) − hold(PULLED) > 0.
- **H3:** within PRE-WALL, hold(ABSORBED) − hold(other) > 0.
- **H4:**
  - (a) Linear-probability slope of HOLD on S > 0, with session-bootstrap CI.
  - (b) hold(3 layers present) − hold(1 layer present) > 0.
- **H5 (user hypothesis):** hold(CHOP) − hold(TREND) > 0. Secondary splits are reported without a decision.
- **Multiplicity:** H2, H3, H4a and H5 are secondary. A Holm adjustment over their one-sided p-values sets the
  SUPPORTED label (α = 0.05). A supported secondary needs forward confirmation on new sessions before any use.
- **Next variants fixed now, if H1 is not supported:**
  1. Wall as a share of total facing depth within ±10 points instead of a multiple of the median.
  2. Decisions at 1-second resolution.
  3. More sessions forward. Each new session has live options levels.

## Amendment 1 (2026-12-06, before any touch outcome was computed)
Original freeze SHA-256: `bf44e8c5c228796776c7fb892b414a21ea469b394df76f1a89e4a4044bd76d99`.

Reason: decision-time diagnostics of `06_events.py` on the 7 sessions downloaded so far looked only at event counts and
book measures, not outcomes. They showed two design faults:
1. **WALL measured band width, not unusual orders.** At k = 0.10 the band spans about 37 ticks. The largest of 37 levels
   is typically about 5× the median level (median Z/med = 5.3), so 53% of events counted as walls and 79% as PRE-WALL.
2. **The placebo set barely touched.** δ draws fixed at 10:00 produced 6 placebo events against 70 real ones (0 in 5 of
   7 sessions), too few to serve as a control.

Changes, with everything else unchanged:
- **WALL is now band-width invariant.**
  - At mark m on the facing side, compute the same-width zone maximum Zc(m) (largest level within b of c) for every
    tick c between mid and mid ± 50 points on that side.
  - pct_m = share of those zones with Zc(m) ≤ Z_m.
  - WALL: pct_e ≥ 0.90, and pct_m ≥ 0.75 at each of e−5..e−1.
  - PRE-WALL: pct_m ≥ 0.75 at each of e−5..e−1.
  - HELD, PULLED and ABSORBED keep their size rules within the new PRE-WALL set. μ_BOOK keeps its definition with the
    new WALL.
  - The registered multiple-of-median WALL is still computed and reported as "as registered", without a decision.
- **PLACEBO follows the QQQ test (E16) design.**
  - At every bar, each real anchor is shifted by +0.5 and −0.5 ATR_es.
  - A shifted level is kept only if it is at least 0.10 ATR_es from every real level at that bar.
  - Each is tracked as its own level (real level identity plus shift sign). The δ-draw placebo is dropped.

## Amendment 2 (2026-12-06, before any touch outcome was computed)
Reason: the same diagnostics, re-run under Amendment 1, still looked only at book measures. Real touches had a median
pct_e of 1.00 and 40% counted as walls. Resting size per level falls with distance from the inside quote: in the pilot
depth profile, about 40 contracts per level within 5 points against about 20 at 25-50 points. A touched level always
sits near the inside, so comparing it with zones up to 50 points away ranks it high by position alone.

Change (WALL and PRE-WALL only; thresholds unchanged):
- **Same distance, earlier minutes.** pct_m compares Z_m with the same-width zone maximum at the same distance from the
  facing side's best quote (best ask for asks, best bid for bids, in ticks) at every earlier minute mark of the same
  session, from 09:30 up to m−1.
  - pct_m = share of those earlier marks whose zone maximum ≤ Z_m.
- WALL: pct_e ≥ 0.90 and pct_m ≥ 0.75 at e−5..e−1.
- PRE-WALL: pct_m ≥ 0.75 at e−5..e−1.
- Zones more than 60 points from the best quote have no pct and are not walls.
- The registered rule and Amendment 1's rule are still computed and reported, without a decision.
