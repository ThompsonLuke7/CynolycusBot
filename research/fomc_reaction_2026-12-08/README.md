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
