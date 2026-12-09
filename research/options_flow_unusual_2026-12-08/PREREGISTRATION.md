# Pre-registration: option flow as a directional signal (tests from the 2026-12-08 session)

**FROZEN 2026-12-08, before any outcome in this file was computed.** Its SHA-256 is recorded in LIVING_SUMMARY.
A later change is a new, dated section at the bottom, never an edit of this one. Bug fixes that do not change a
definition are logged in the README.

Context and definitions: [README.md](./README.md). Earlier draft swing design:
[options_flow_literature_2026-12-05](../options_flow_literature_2026-12-05/README.md).

## Rules for every test

- **Data window.**
  - Nightly tests use flow dates on or after **2026-12-08** only.
  - Live tests use sessions recorded after the recorder restart that carries this pass's fixes (hysteresis, and the
    reader without the silence rule).
  - **Oct–Nov 2026 is sealed** and is never read for outcomes.
  - A1's development read may use dealer snapshots before 2026-10-01 if they exist; its confirming read is forward
    only.
- **Timing.**
  - Opened positions on day t are in the capture of day t+1 (evening, `opening_available_at`). Entry is the first
    regular-session open after that time.
  - Live windows enter at the first SIP 1-minute bar open after the window ends.
  - No feature may use a timestamp after entry.
- **Returns.**
  - Underlying return, raw split-adjusted SIP bars.
  - "Residual" means return minus β × QQQ return over the same span. β is the 60-session daily OLS ending the day
    before the event.
  - Signed by the flow direction:
    - calls bought, puts sold, or net call delta: +1;
    - puts bought, calls sold, or net put delta: −1.
- **Inference.** Standard errors are clustered by date (by session for live tests). Two-sided α = 0.05. Holm
  correction across the four primary tests (U1, U3, L1, A1). All other tests are secondary.
- **Controls.** Every primary test reports three numbers:
  1. the effect;
  2. a matched control (defined per test);
  3. a **direction-permuted control**: direction labels shuffled within each date, 200 draws, seed 20261208. It
     measures the volatility/beta tilt that a fake signal shows (see memory "top-k needs a noise-trained control").

  "Works" requires beating both controls.
- **Verdicts, in plain words.**
  - **Works:** the effect is in the predicted direction, significant after Holm, beats both controls, and is at least
    the minimum effect of interest (MEI).
  - **Doesn't work:** the planned sample is reached and the 95% CI upper bound is below the MEI. If the effect has
    the wrong sign, report that.
  - **Can't tell yet:** anything else, stated with "needs about N more events". N comes from the observed variance.
  - A size check runs after the first 20 nights (or 10 sessions for live tests) and only re-estimates N. It does
    not look at the effect.
- **Costs.** These are signal tests, not trading rules. No costs are applied. A "Works" result must be followed by
  a separate cost-inclusive design before any module uses it.

## Data-quality checks (run first; no outcomes)

**D1. Full-session capture after the restart**
- On the first full session after the recorder restart, run `check_option_stream.py` (trade-time matching) for
  QQQ, NVDA, MU, AMD.
- **Pass:**
  - top-1% prints caught at ≥ 90% for each name;
  - median contracts swapped per refresh in 09:30–10:30 is ≤ 100 (was 218–368);
  - the reader logs no anomalies beyond session-start volume resets.
- **Fail:** fix the capture before any live test (L1, B1) starts counting sessions.

**D2. Morning open interest**
- Capture chains for 50 of the streamed names at 07:30 ET on 3 sessions.
- **Pass:** among contracts that traded the prior day, ≥ 95% have 07:30 OI equal to the OI in that evening's
  nightly capture, and different from the prior evening's.
- **If pass:** build a 07:30 capture. "Opened" then becomes known before the open.
- **If fail:** report the share that matched and drop the idea.

**C1. LEAPS share**
- For the 81 streamed names, on 5 consecutive nights, pull expirations 121–1,000 days out, in addition to the
  nightly ≤ 120-day capture.
- Report the share of OI-confirmed opened premium beyond 120 days.
- **Decision:** if it is ≥ 10% of all opened premium, add a nightly far-dated pass written to a separate file (the
  IV-surface features keep their definition). Otherwise, document the gap and stop.

## Primary tests

### U1. Opened, directional-quality unusual contracts → 5-session residual return

**Event**
- A contract from the nightly unusual table that is:
  - OPENED (`confirmed`);
  - 0.25 ≤ |Δ| < 0.90;
  - not LOTTERY;
  - not DIV PLAY;
  - DTE 2–120;
  - premium ≥ $250k.
- Aggregate to one event per (name, night, direction). Direction = sign of net delta dollars over that name's
  qualifying contracts that night.

**Outcome:** signed 5-session residual return from entry. Secondary: 10 sessions.

**Matched control:** same night, same name set; unusual contracts tagged NOT OPENED, aggregated the same way.

**MEI:** +0.5% over 5 sessions.

**Planned sample:** about 1,600 events. This assumes a 5% per-event residual SD and a design effect of 2.

### U3. Pre-earnings opened delta → post-report return

**Event:** every Yahoo-calendar report R for a name in the nightly archive with ≥ 2,000 contracts of average
volume.

**Signal:** net opened delta dollars on days R−7..R−3 (known by the R−2 evening capture), divided by the name's
60-night median |daily net opened delta dollars|.

**Outcome:** residual return from the close before the first reaction session through the close of reaction
session +4.
- Before-open reports: from the R−1 close.
- After-close reports: from the R close.

**Test:** signed return of the top signal tercile minus the bottom tercile, both signed by their own signal.

**Matched control:** the same tercile split on R−27..R−23 (a window with no report).

**MEI:** 2% tercile spread.

**Planned sample:** one full earnings season (Jan–Feb 2027), expected ~600 events.

**Variant U3b (secondary):** the 81 streamed names, with the live ask/bid share over R−5..R−1 sessions as the
signal.

### L1. Live lean → next 30 minutes

**Event:** per name and per 30-minute window from 10:00 to 15:30 ET, with sided premium ≥ $50k.
- Lean = (ask premium − bid premium) / (ask + bid premium), as on the page.
- Index ETFs are reported separately.

**Outcome:** signed residual return over the next 30 minutes (SIP 1-minute bars). Secondary: 60 minutes.

**Matched control:** the same name's lean from the window one day earlier, at the same clock time (a stale-signal
control).

**MEI:** 3 bp per 30 minutes. This is below any options round-trip cost, so a pass means "information", not
"tradable".

**Planned sample:** about 15,000 windows, roughly 20 sessions.

### A1. Becoming one of the 65 most active → 20-session residual return

**Event:** a name ranks in the top 65 by `rank_option_names` (median near-week option volume of the last 5 nightly
dealer snapshots, fixed 16 excluded) after being outside it on each of the prior 10 nights.

**Outcome:** signed (−1: the predicted direction is underperformance) 20-session residual return.

**Matched control:** same night, the non-entrant with the closest 60-session volatility and price level.

**MEI:** −2% over 20 sessions. Prediction: entrants underperform (Johnson & So 2012).

**Development read:** pre-2026-10-01 snapshots if available. **Confirming read:** forward from 2026-12-08, about
200 events.

## Secondary tests

**U2. Stock replacement**
- **Event:** OPENED calls with Δ ≥ 0.90, not DIV PLAY, premium ≥ $250k.
- **Outcome:** U1's outcome.
- **Negative control:** DIV PLAY contracts, expected to show no effect.
- **Prediction:** a positive effect, smaller than U1's.

**F1. Far-dated vs near-dated opened flow**
- **Signal:** per name-night, signed opened delta dollars in 31–120 DTE versus 1–30 DTE.
- **Outcome:** 20-session residual return.
- **Test:** the difference in mean cross-sectional rank IC (far − near), with nights subsampled every 20 sessions to
  avoid overlap.
- **Prediction:** far > near.
- **MEI:** 0.01 IC. This likely needs more than a year of nights. It is reported as "Can't tell yet" until then.

**X1. Exclusion ablation**
- Rerun U1 three ways, each reported next to U1:
  - (a) without the DIV PLAY exclusion;
  - (b) without the lottery exclusion;
  - (c) including |Δ| ≥ 0.90.
- Prediction: each relaxation weakens U1. Read only if U1 works.

**B1. Big print at a level vs matched touches**
- **Events:** live top-1% prints (per name-day by premium, sided ask or bid) within band b = 0.10 × ATR14 of a
  level, at a touch.
  - Levels: dealer levels from the Amethyst ladder, plus PDH, PDL and ORH/ORL.
  - Names: SPY, QQQ, and the fixed names that have ladders.
- **Outcome:** HOLD/BREAK over the next 30 minutes, with the definitions of
  `research/es_book_levels_2026-12-06/03_preregistration.md`. Use that file's own tolerance bands, never exact
  equality.
- **Test:** BREAK rate in the print's aggressor direction (ask-side call or bid-side put means "through
  resistance", and so on), compared with touches of the same level types with no top-1% print in the prior 5 minutes.
- **MEI:** 10 percentage points.
- **Planned sample:** ≥ 300 print-touches (months).

## Sources

See [README.md](./README.md) § Sources. No additional sources.
