# Do the scanner's mid-session "speeding up" triggers pick stocks that beat the rest? (2025, pre-registered)

**Status:** single pre-registered run, 2026-12-11 01:25 ET. Data: 2025, before the sealed test window (from 2026-05-15).
Exploratory follow-ups below are labelled as such.

## Answer

| Test | Verdict | Per trade, after 0.10% cost, vs the same-moment universe |
|---|---|---|
| P1 speeding-up longs (`rth_acceleration_leader`), 09:45-15:00 | **Doesn't work** | −0.12% (t −1.6; best case +0.004%), positive in 1 of 4 quarters |
| P2 flush-then-reclaim longs (`flush_reclaim`), 09:45-15:00 | **Can't tell yet** | +0.07% (t 0.7; best case +0.23%), positive in 3 of 4 quarters |
| P3 news in the hour before the trigger | **Not run on 2025** | No 2025 source has intraday news times (deviation D1). Forward test from 2026-12-10 |

- **P1:** the spring 2026 lead (+0.50%, t 2.1, 245 trades) did not hold up on 840 trades in 227 sessions of 2025.
  - Before costs it is +0.05% per trade.
  - The pre-set bar is a best case (one-sided 95% upper bound) below +0.10%. P1's best case is +0.004%, so it is a clear fail, not an underpowered one.
- **P2:** the result is too small to judge.
  - The pre-set bar for a definite fail is a best case below +0.10%. P2's best case is +0.23%, so the data cannot rule out a small edge.
  - Even the observed +0.07% is below the slippage these names carry.
  - Settling it at the observed size would take about 2,055 more sessions (~6,500 trades, about eight years of data), so treat it as not worth pursuing in this form.
- Holm-adjusted p: P1 0.94, P2 0.46.

## What this means for the live scanner

The scanner is a list of where to look, not a reason to buy.
- Being flagged as speeding up, or as reclaiming a flush, does not make a stock outrun the rest of the universe from the next minute to the close.
- The descriptive rows show the same for the trigger that fills most slots. Gap leaders lose against the universe on both sides after costs:
  - longs −0.21%, t −4.1, 9,823 trades;
  - shorts −0.13%, t −2.5.
- Acceleration shorts lose −0.26% (t −3.1).
- Any edge in trading these names has to come from the intraday-structure engine's own entries and exits. It does not come from the flag.

Nothing in the live config changes because of this test. The 2026-12-10 fixes (correct volume units, slots until 15:00) only make the scanner see what it was designed to see.

## Next testable variants

1. **P3 forward (news), running.** Rules are in PREREGISTRATION.md D1. The verdict needs ≥100 trades with news and ≥100 without.
   - On 12-10 live the scanner emitted 10 acceleration triggers and 0 reclaims, so expect several months.
   - P1's 2025 fail does not decide P3: news could split good triggers from bad ones even if the average trigger is flat.
2. **Engine selection value.** Does the intraday-structure engine do better on scanner names than on its regular candidates, using the same setups and exits?
   - This is the question that matters for live money. The decision archive already records both groups.
3. **Exit shape (exploratory).** The median trade goes +1.01% in its favour and −0.94% against before the close.
   - A fixed-time or level-based exit is a different hypothesis. It must be pre-registered on 2024 (fresh, pre-seal), not tuned on 2025.

## Descriptive (no verdicts)

- **Time of day, net per trade.** Acceleration longs: 09:45-11:00 −0.20% (316 trades), 11:00-13:00 −0.00% (246), 13:00-15:00 +0.09% (278).
  - Reclaims: −0.06% (53), −0.13% (178), −0.02% (401).
  - The late-day acceleration figure is one cut of many. It is not a lead without a fresh test.
- **Tariff crash/rebound 2025-04-02..04-30:** 152 P1+P2 trades, +0.03%.
- **Volume:** 88 emissions per session (median, all triggers); 23 name-sessions dropped for an unadjusted split (>40% prior close→open jump).
- **Slot use:** the 30 opening slots fill; the 6-per-window slots average 6.0 at 09:45 and 3.5 by 14:45.

## Method

- Frozen inputs, trade, control and verdict rules: [PREREGISTRATION.md](./PREREGISTRATION.md), unchanged above "Deviations".
  - The trade enters at the next minute's open and exits at the session's last close.
  - The control is the equal-weight mean of every other universe name over the same minutes.
  - Cost is 10 bp round trip.
- Hashes (sha256):
  - PREREGISTRATION.md as frozen before data: `dcf71084a6da5b87df0223ecd1cdca64c88a4211bf2e319d8c087a4df00d18dc`.
  - As of now, with D1 appended: `b3a80f9d695d79529127905f65a6e4b99ca01e75d66f931649a531ae4428ad04`.
  - Frozen code prefixes match the pre-registration: `candidate_sources.py` `38abb9bf89e5cd3d`, `intraday_structure_v1.json` `58d914d985f333cd`, `ticker_relevance.py` `6e1cef11aee5bd3b`.
  - Outputs: `emissions_2025.csv` `62c79eac5d480160…`, `results.txt` `58e7aa3cf715bde1…`.
- Run:
  ```
  .venv/bin/python research/in_play_prereg_2026-12-10/01_fetch.py all            # universe, SIP daily + 1-minute bars (~1 h)
  .venv/bin/python research/in_play_prereg_2026-12-10/02_replay.py --workers 4    # outputs/emissions_2025.csv, sessions_2025.csv
  .venv/bin/python research/in_play_prereg_2026-12-10/03_analyze.py              # outputs/results.txt
  ```
- **Checks before the analysis:**
  - 21,280 emissions over 250 sessions.
  - Every trade has a control; median 740 names had a prior close and average volume to compare against.
  - Short returns are sign-flipped. The extreme rows are real moves (BMNR 2025-07-09, SMMT 2025-04-25).

## Limits

- **Universe:** today's top-750 names applied to 2025 (survivor-shaped). The control shares the universe, which nets out part of the tilt.
- **Volume:** no pre-market bars, so volume pace omits pre-market volume. Live, the scanner sees IEX, not SIP.
- **Fills:** no intrabar fills, halts or borrow. The cost is a stock round trip; options are not modelled.
- **Overlap:** the spring 2026 exploratory window (2026-04-01..05-14) is not reused here.

## Sources

- No external papers or articles.
- Data/API: Alpaca Market Data API v2 via `alpaca-py`.
  - SIP 1-minute and daily bars, raw: https://docs.alpaca.markets/docs/historical-stock-data-1, https://docs.alpaca.markets/us/reference/stockbars.
  - Alpaca News API (`NewsClient`), probed for coverage. The documentation link was not checked; coverage was measured directly.
- The project's `news_records.parquet` was checked for 2025 intraday timestamps.
- Session calendar: `core.calendar`.
- Listed in [research_sources.md](../research_sources.md) under 2026-12-10.
