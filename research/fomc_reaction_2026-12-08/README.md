# FOMC days: can we position right after the statement? (2026-12-08)

**Question (user, 2026-12-08).** Study FOMC price action against:
- the macro regime,
- the decision (hike / cut / hold),
- the Fed's tone in its guidance and reasoning.

The aim: as soon as the result is out, the system positions accordingly.

**Known before this study** (from [`../day_type_2026-12-08`](../day_type_2026-12-08/README.md)):
- FOMC days are the biggest scheduled days. The rest-of-day move from 10:00 is 0.59 vs 0.41 ATR, almost all after
  14:00.
- In the X3 spread test, the two FOMC days lost $888.
- That says the *size* is known. This study asks about *direction* after the release.

## Plan (fixed 2026-12-08 ~12:28 ET, before any reaction number below was computed)

**Sample.**
- Scheduled FOMC statements, 2016-01-27..2026-09-16: 85 meetings ([`01_events.py`](./01_events.py), from
  federalreserve.gov meeting panels; matches the project list exactly).
- Excluded: the sealed 2026-10-28 meeting and unscheduled meetings (2020-03-03, 2020-03-15).
- 2010–2015 is out: the minute data for it is Databento-only, and the account's monthly spending cap stopped
  purchases on 2026-12-08 (correction 15:25 ET: it was the user's cap, not an empty credit; ~$45 of free credit remains).

**Price data.**
- SPY SIP 1-minute bars (`Data/research/minute_bars_sip_split/SPY`).
- SHY (1–3-year Treasuries, the 2-year proxy) and IEF (7–10-year) SIP 1-minute bars on event days (Alpaca, free).
- Clock (ET, bar-start labels): the statement is out at 14:00 for every meeting in the sample.
  - P0 = 13:59 close;
  - P5 = 14:04 close;
  - P30 = 14:29 close (press conference at 14:30);
  - Pc = 15:59 close;
  - next = next session's 15:59 close.

**Knowable at 14:00, or seconds after:**
- Decision: the change in the fed funds upper target (FRED `DFEDTARU`) on the event date: hike / cut / hold.
- Statement tone:
  - Every sentence of the policy paragraphs is classified hawkish / dovish / neutral by FOMC-RoBERTa (Shah, Paturi &
    Chava 2023), a public model trained on FOMC text. Not tuned here.
  - Tone = (hawkish − dovish) ÷ sentences.
  - Tone change = tone − previous statement's tone.
- Dots (SEP meetings): the change in the median fed funds projection for next year vs the previous SEP (FRED
  `FEDTARMD` vintages).
- First reaction: r_react = P5/P0 − 1 (SPY). Rates reaction = −(SHY P5/P0 − 1); positive = yields down = dovish.

**Regime, known the day before:**
- VIX prior close above/below its sample median;
- SPX prior close above/below its 200-day average;
- Fed cycle: any hike in the prior 180 days = hiking; any cut = cutting; else on hold;
- CPI year-on-year two months back above/below 3%.

**Targets:**
- r_rest = Pc/P5 − 1 (enter 14:05, exit at the close);
- r_after_pc = Pc/P30 − 1;
- r_next = next/Pc − 1.

**Primary tests (Holm over P1–P4).**
- Statistic for each: the mean SPY return of the stated rule per meeting, with a meeting-level bootstrap 95% range
  (10,000 resamples, seed 7).
- Costs: SPY round trip ≈ 1 bp, reported but not subtracted.

| Test | Rule (position at 14:05 unless stated) | Return |
|---|---|---|
| P1 Follow the first move | sign(r_react) | r_rest |
| P2 Fade into the press conference | −sign(P30/P0 − 1), entered at 14:30, meetings with a press conference | r_after_pc |
| P3 Follow the bond market | sign(rates reaction) | r_rest |
| P4 Trade the tone | −sign(tone change) | r_rest |

**Verdict.**
- "Works": Holm-adjusted p < 0.05 on 2016–2026 AND the same sign in 2016–2020 and in 2021–2026.
- "Doesn't work": the 95% range excludes any edge worth trading (> 10 bp per meeting).
- Otherwise "Can't tell yet", with the number of meetings needed.

**Checks, not tests:**
- corr(tone change, r_react) should be negative if the tone reading means anything. The same goes for dots change.
- Timing: the largest 1-minute SPY move of the afternoon should sit at 14:00–14:02.

**Descriptive (exploratory, no verdicts):**
- P1–P4 split by each regime;
- decision type × r_react / r_rest / r_next;
- pre-FOMC drift (prior close → 13:59);
- 14:00–16:00 range by regime (size for options).

**Power (rough).** 85 meetings. If the afternoon move has an SD of about 0.6%, the SE of a rule's mean is about 7 bp
and the MDE80 is about 20 bp per meeting. Only a large directional edge is measurable. Regime cells (20–40 meetings)
can only show very large effects.

**Amendment (12:42 ET, after the first run, before any interpretation).**
- The plan wrote the rates reaction as "−(SHY P5/P0 − 1); positive = yields down = dovish". SHY's price *rises* when
  yields fall, so the minus sign contradicted the stated meaning.
- The pre-registered check (rates vs SPY first move, expected positive) came out −0.65 and exposed the error.
- Fixed to the stated meaning: positive = bond rally = dovish. P3 is therefore "go long when bonds rally".
- The fix changed P3 from −0.5 to +0.5 bp. The verdict is unchanged.

## Results (run 2026-12-08 12:41–12:44 ET)

Scripts: [`03_build.py`](./03_build.py) (table), [`04_tests.py`](./04_tests.py) (primary tests),
[`05_exploratory.py`](./05_exploratory.py) (follow-ups). Outputs are in `outputs/` (`stdout_04.txt`, `stdout_05.txt`,
`tests.json`, `meetings_scored.parquet`). The sample is 85 meetings: 20 hikes, 9 cuts, 56 holds.

### Checks: the inputs mean what they should

| Check | Result |
|---|---|
| Biggest 1-minute move lands at 14:00–14:02 | 46% of meetings; the rest peak later, mostly in the press conference |
| Bonds vs SPY in the first 5 minutes (bond rally ↔ stocks up) | rho +0.65 (IEF +0.60) |
| Dots change vs SPY first move (higher dots ↔ stocks down) | rho −0.61, n 40. Higher dots: −25 bp; lower: +16 bp |
| Statement tone change vs SPY first move | rho −0.19 (p 0.08): right sign, weak |
| Tone by decision | hike statements +0.29, holds −0.02, cuts −0.05 |

The market reacts to the news inside the first minutes in the expected direction: hawkish dots or a bond selloff
means stocks fall. The question is whether anything is left after 14:05.

### Primary tests: SPY bp per meeting, 2016-01..2026-09 (before ~1 bp cost)

| Rule | Mean [95%] | Hit | 2016–20 | 2021–26 | MDE80 | Verdict |
|---|---|---|---|---|---|---|
| P1 Follow the first move (14:05 → close) | −2.7 [−20.9, +15.9] | 46% | −6.8 | +0.8 | 27 | Can't tell yet |
| P2 Fade into the press conference (14:30 → close) | +3.5 [−17.8, +25.2] | 49% | +1.5 | +4.7 | 31 | Can't tell yet |
| P3 Follow the bonds (14:05 → close) | +0.5 [−18.1, +19.1] | 47% | −0.3 | +1.3 | 26 | Can't tell yet |
| P4 Trade the statement tone (14:05 → close) | +11.6 [−4.6, +29.0] | 45% | −3.8 | +24.6 | 24 | Can't tell yet |

- **None works across all regimes.** The first 5 minutes continue into the close only 46% of the time: a coin flip.
- The move after 14:05 is bigger than the first one (median 42 bp vs 16 bp), but its direction is not set by the
  first move, by bonds, or by fading into the press conference.
- Each MDE is 24–31 bp per meeting. An edge smaller than that can't be seen in 85 meetings. Doubling the sample
  needs ~10 more years of meetings, or 2010–2015 data (about $1.60 from Databento).

### Exploratory (not pre-registered; found by splitting after the primary run)

These come from about 45 regime × rule cells, so a few will look significant by chance alone.

1. **Statement tone in the 2022–2023 hiking regime.** The tone rule pays only when the Fed was hiking AND CPI was
   above 3%:
   - those meetings (14, all in 2022–2023): +79.8 bp [+21, +140], hit 64%;
   - all other meetings: −1.9 bp [−15.9, +12.8].
   - By year: 2022 +77, 2023 +69; every other year is within ±42 with mixed signs.
   - Story: when inflation is the market's main worry, a more hawkish statement keeps pushing stocks down all
     afternoon (and a softer one up).
   - Caveat: this is two years of one regime, found after splitting. It is a lead, not a finding.
2. **Pre-FOMC drift (Lucca & Moench 2015) still shows up.**
   - SPY prior close → 13:59 is +18.3 bp on FOMC days vs +4.8 bp on the other 2,615 sessions.
   - Excess +13.5 bp [+0.4, +27.4]. Positive in both halves (+16.4, +11.0), though neither half is significant alone.
   - Hit rate is only 52% above baseline: a few big days carry the mean.
3. **Hike meetings:**
   - pre-drift +39 bp [+16, +64];
   - day after −55 bp [−119, +5], can't tell (n 20).
4. **Dots rule (SEP meetings, −sign(dots change), 14:05 → close):** +9.4 bp [−15.6, +36.1], n 40, can't tell. The dots
   move the first minute strongly; what follows is a coin flip.
5. **Size.**
   - |move| 14:00 → 16:00 is 84 bp when VIX is above its median (16.4) vs 47 bp below.
   - The 14:00–16:00 range is ~1.1 ATR in every regime.

### What this means for 2026-12-09 (an SEP meeting, with dots)

Inputs known today:
- Fed: hiked 2026-09-16, so the cycle is **hiking**.
- CPI y/y (October): 3.9%.
- VIX: 23.3 (high).
- SPX: 7,223, below its 200-day average (7,373).
- Previous statement (2026-10-28): 5 hawkish, 2 dovish, 4 neutral sentences.

This is the hiking + CPI > 3% regime of lead 1. It is untested out of sample. The live rule (shadow only, no
orders) would be:
1. At 14:00, score the new statement against 10-28.
2. More hawkish → short SPY from 14:05 to the close. More dovish → long.
3. Log it as an out-of-sample observation.

Without positioning, the size forecast is about an 85 bp afternoon move and a ~1.1 ATR range. Don't hold same-day
short premium through 14:00.

**Next testable variants:**
- (a) Log the tone-rule call at every meeting from 2026-12-09 on. That is the confirmation sample for lead 1, at 8
  meetings a year.
- (b) Add 2010–2015 (Databento ES/ZN/ZT/ZQ 1-minute). **Bought 2026-12-08 evening: 131 meetings 2010-06..2026-09,
  $1.91** (`Data/research/databento/GLBX.MDP3/ohlcv-1m/FOMC/`); analysis not run yet. That gives 46 more meetings, including the
  2010–2014 low-inflation regime for the lead-1 contrast and a fed-funds-futures decision surprise.
- (c) Press-conference tone needs timestamped transcripts. Not done.

### Follow-up (15:25 ET): could we just buy SPY in the morning, or buy volatility?

User question after the results above. Script [`06_morning_entry.py`](./06_morning_entry.py), output
`outputs/stdout_06.txt`. Exploratory: the windows were chosen after the drift result was seen. Every meeting day
here is a Wednesday, so each window is also compared with the other 472 Wednesdays.

| SPY window | FOMC mean | Excess vs all days [95%] | Excess vs Wednesdays | FOMC hit vs others |
|---|---|---|---|---|
| Prior close → 13:59 | +18.3 bp | +13.5 [+0.4, +27.4] | +7.1 [−6.0, +21.0] | 55% vs 55% |
| **Prior close → open** | +16.9 bp | **+14.0 [+5.0, +23.7]** | **+12.5 [+3.4, +22.2]** | 68% vs 56% |
| Open → 13:59 | +1.3 bp | −0.6 [−7.2, +6.5] | −5.4 [−12.0, +1.7] | 42% vs 54% |
| 09:45 → 13:59 | +3.8 bp | +2.0 [−3.7, +8.2] | −0.1 | 45% vs 54% |
| 10:00 → 13:59 | −0.5 bp | −1.5 [−6.4, +4.0] | −5.3 | 40% vs 54% |
| 12:00 → 13:59 | +0.2 bp | +0.0 [−3.6, +3.8] | −2.2 | 45% vs 55% |

- **Buying in the morning: doesn't work here.** The whole drift happens overnight, before the open. From the open to
  13:59 a meeting day is no better than any other day (MDE ~10 bp).
- **The overnight piece is the lead.** Prior close → open: +14 bp excess, still +12.5 against Wednesdays only, and
  positive in both halves (2016–21H1 +11.1, 2021H2–26 +16.9). Kurov, Wolfe & Gilbert (2021) report that the
  close-to-14:00 drift largely disappeared after 2015. Our close-to-13:59 version is also weak against
  Wednesdays (+7.1), so the two agree; the overnight part is what remains. Small: ~14 bp × 8 meetings a year, with
  overnight gap risk. Shadow-log it from 2026-12-08 close → 12-09 open; no orders.
- **Volatility.** The morning is quiet (|open → 13:59| median 16 bp vs 32 bp on other days) and the afternoon is
  2.5× normal (|13:59 → 15:59| median 42 vs 17 bp). Whether a straddle pays depends on what the options already
  charge for the 14:00 event. We have no intraday option prices for meeting days (Alpaca's free option bars start
  2024-02 and the local cache is daily), so this is can't tell yet. Practitioner evidence on 1-day Nasdaq-100
  straddles around FOMC is mixed and small-sample (Rhoads, Nasdaq.com), and implied volatility tends to fall once
  the statement is out (arXiv 2608.10693). Next variant: Databento OPRA `cbbo-1m` for the SPY 0–2 DTE ladder on
  the 85 meeting days (about $2.50 at the $0.03/day ladder rate; quote exactly before buying), then a straddle
  bought 13:55 and sold 14:30 / 15:00 / 15:55, against the same clock on other Wednesdays.

### Straddle test plan (fixed 2026-12-08 18:14 ET, before any option price was read)

Question: does buying volatility into the 14:00 statement pay? Script [`07_straddle.py`](./07_straddle.py).
- Data: Databento OPRA `cbbo-1m`, SPY ±10 strikes, the next 5 weekday expiries, the 85 meeting days 2016-01..2026-09
  ($0.82). Control: ordinary Wednesdays 2023-03..2026-05 from the bought history ladder (0–2 DTE, ±45 strikes).
- Data check first: the ATM call's 13:55→14:30 mid return must track SPY's return (corr > +0.8), and the straddle's
  must track |SPY return|. If not, stop.
- Contract: the nearest listed expiry on or after the meeting day; the strike nearest SPY at 13:55 with two-sided
  quotes on both the call and the put.
- Trade: buy the call + put at the 13:55 ask; sell at the bid at 14:30, 15:00 and 15:55. A missing bid counts as 0.
- Primary: mean P&L in % of the premium paid, exit 15:55, meeting-level bootstrap (seed 7). Works if the 95%
  interval is above 0.
- Also reported: mid-to-mid P&L; the other exits; the 2023+ meetings vs ordinary Wednesdays on the same clock;
  the realized move |SPY 15:55 − 13:55| over the 13:55 straddle mid. All secondary.

### Straddle test results (run 2026-12-08 22:10 ET; [`outputs/stdout_07_partial_control.txt`](./outputs/stdout_07_partial_control.txt))

- Data check passed: ATM call vs SPY 13:55→14:30 corr +0.81 (threshold 0.8); straddle vs |SPY| +0.47.
- All 85 meetings had a straddle: 78 same-day expiries, 2 next-day, 5 two days out.

| Buy ATM straddle at 13:55 ask, sell at bid | Mean P&L [95%] | Hit | Verdict |
|---|---|---|---|
| **Exit 15:55 (primary)** | −7.7% [−21.4, +9.4] | 35% | Can't tell yet; leans negative |
| Exit 14:30 | −8.9% [−12.8, −4.3] | 18% | Loses (secondary) |
| Exit 15:00 | −9.3% [−17.1, −0.1] | 25% | Loses (secondary) |

- Median mid-to-mid at 15:55: −16.9%. A few big days carry the mean; most meetings lose.
- **The meeting is priced.** The 13:55 straddle costs 0.65% of SPY on meeting days vs 0.28% on ordinary Wednesdays
  (2.3×). The realized |13:55 → 15:55| move is 0.67× the straddle price on meeting days and 0.65× on ordinary
  Wednesdays (medians). The bigger afternoon move is already in the option price, so buying volatility into the
  statement doesn't pay.
- Exploratory splits (15:55): high VIX −14.3% [−27.0, −1.3]; low VIX −1.3%; hiking + CPI > 3% +5.4% [−22, +33]
  (n 14).
- Control Wednesdays: only 36 of 142 were downloaded at this run (the history pull was interrupted and restarted).
  The comparison is rerun when it finishes.
- Selling the straddle is not shown to work either: the mean favours sellers, but the interval spans zero and the
  losses on big days are large. The size guidance stands: expect ~85 bp, don't hold same-day short premium through
  14:00 without a plan for the tail.

### Data-check amendment (2026-12-10 00:43 ET, written before the new check was computed)

- **Full-control rerun failed the check as written.** Pooling 85 meetings with 140 control Wednesdays
  ([`outputs/stdout_07.txt`](./outputs/stdout_07.txt)) gave corr(ATM call % change, SPY % change, 13:55→14:30)
  +0.74, below 0.8. The partial run had passed at +0.81.
- **Why the check is being replaced, not the threshold lowered.** The check exists to catch stale prices (the
  2026-07 retraction). These are cbbo-1m bid/ask marks, not trade prints. A pooled Pearson on *percent* changes
  of same-day ATM calls mixes very different scales: the premium ranges from about 0.1% to 0.7% of SPY, so the same
  SPY move is +20% on one day and +150% on another, and quiet Wednesdays add many such days.
- **Replacement gate (fixed now):** the check passes only if all three hold, on meetings and controls *separately*:
  - corr(dollar change of the call mid, dollar change of SPY) ≥ 0.8;
  - Spearman rank corr of the percent changes ≥ 0.8;
  - the call mid is identical at 13:55 and 14:30 on fewer than 5% of days.
- **If it fails,** the straddle results are withdrawn, not re-checked another way.

### Straddle results with the full control (run 2026-12-10 01:42 ET; [`outputs/stdout_07.txt`](./outputs/stdout_07.txt))

- **Data check passed.**
  - Meetings: dollar-change corr +0.94, Spearman +0.94, 0% identical mids.
  - Control Wednesdays: dollar-change corr +0.95, Spearman +0.96, 0% identical mids.
  - The old pooled percent check reads +0.74, as noted above.
- **Coverage:** 140 of 142 ordinary Wednesdays, 2023-03..2026-05. The FOMC numbers (85 meetings) and the
  exploratory splits are unchanged from the partial run.

| Same window, 2023-03..2026-05, exit 15:55 (13:55 ask → bid) | Mean | Hit | Straddle cost | Realized / cost (median, mean) |
|---|---|---|---|---|
| FOMC meetings (n 26) | −2.2% [−34.9, +46.4] | 35% | 0.65% of SPY | 0.67, 0.84 |
| Ordinary Wednesdays (n 140) | −4.1% [−15.0, +8.3] | 35% | 0.26% of SPY | 0.62, 0.84 |

- **The meeting is priced, and exactly in proportion.** The 13:55 straddle costs 2.5× more on meeting days. The
  realized afternoon move as a share of that price is the same on meeting days and ordinary Wednesdays: mean 0.84
  in both, median 0.67 vs 0.62.
- **Buying the 13:55 straddle loses on ordinary Wednesdays too** (−4.1%, median mid-to-mid −19%). Meeting days are
  no better or worse once the price is accounted for.
- **Verdict: doesn't work.** Buying volatility into the statement has no edge over buying it on any Wednesday
  afternoon, and both lose about the round-trip spread. This closes the "long vol into FOMC" variant.
- **Next testable variant:** the pre-FOMC overnight drift (close → open, +12.5 bp vs ordinary Wednesdays) is the
  one surviving FOMC lead. Its forward shadow log is the next step. No option form of it is planned, because a
  +12.5 bp move does not clear option costs.

## Sources

- Shah, Paturi & Chava, *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis*, ACL 2023,
  [arXiv 2305.07972](https://arxiv.org/abs/2305.07972). The FOMC-RoBERTa hawkish/dovish classifier.
  - The original `gtfintechlab/FOMC-RoBERTa` is gated, so the run used the public copy
    [`tim9510019/FOMC-RoBERTa`](https://huggingface.co/tim9510019/FOMC-RoBERTa).
  - That copy's identity to the original is not verified. Its labels were checked on hand-written sentences.
- Lucca & Moench, *The Pre-FOMC Announcement Drift*, Journal of Finance 70(1), 2015,
  [DOI 10.1111/jofi.12196](https://doi.org/10.1111/jofi.12196). DOI from memory, not re-checked.
- Kurov, Wolfe & Gilbert, *The Disappearing Pre-FOMC Announcement Drift*, Finance Research Letters 40, 2021,
  [IDEAS/RePEc record](https://ideas.repec.org/a/eee/finlet/v40y2021ics1544612320315956.html) (working draft at
  [Skidmore](https://www.skidmore.edu/economics/documents/KurovWolfeGilbert-TheDisappearingPre-FOMC-Announce-Drift-200914.pdf)).
  Read from search-result summaries, not the full text.
- Rhoads (Nasdaq.com), [FOMC volatility premium: evidence from 1-day Nasdaq-100 straddles](https://www.nasdaq.com/articles/fomc-volatility-premium-evidence-1-day-nasdaq-100-straddles).
  Practitioner article; date and exact title not verified.
- *When the Fed Speaks: Dynamics and Forecasts of the Volatility Surface*, [arXiv 2608.10693](https://arxiv.org/pdf/2608.10693).
  Authors and date not verified; read from a search summary.
- Data/API:
  - Federal Reserve meeting calendars and FOMC statements
    ([fomccalendars](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm),
    `fomchistorical{YEAR}.htm`, `/newsevents/press*/monetary{date}a.htm`), cached in
    `Data/research/fomc/raw/fed_html/`.
  - FRED API `DFEDTARU`, `DFEDTARL`, `DGS2`, `CPIAUCNS`, `UNRATE`, and `FEDTARMD` vintages
    (`Data/research/fomc/raw/fred/`).
  - Alpaca SIP 1-minute bars: SPY (minute store) and SHY/IEF (event days).
  - Schwab daily `$SPX`/`$VIX`.
  - Databento `metadata.get_cost` quotes for GLBX ohlcv-1m. Nothing was fetched.
