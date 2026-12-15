# Opening-discovery replay and base rate (exploratory, 2026-12-09)

Why this exists: on 12-08, APP, AVAV and IBM ran while the indexes were mixed, and the user asked whether
any part of the system caught them. Intraday structure's opening-mover scanner is the piece built for
same-day movers, and it has registered no new names since 11-25. The cause is that it divides IEX-stream
session volume by a SIP 20-day average volume. These scripts replay the live scanner code unchanged,
with SIP volume on both sides of that ratio, to show what it would have flagged and what those names did next.

The findings, written up in plain words, are in [the 12-07/08 live review](../daily_live_reports/2026-12-07_to_2026-12-08.md),
section "How often does a flagged mover keep running?". Sources are listed in `research/research_sources.md`
under 2026-12-09.

| Step | Command |
|---|---|
| Daily bars (prior close, 20-day ADV) | `.venv/bin/python research/in_play_scanner_2026-12-08/01_fetch_bars.py daily` |
| Minute bars, one worker (the live server shares the Alpaca rate limit) | `.venv/bin/python research/in_play_scanner_2026-12-08/01_fetch_bars.py days 2026-04-01 …` |
| Replay through `OpeningMomentumCandidateFeed.observe()` | `.venv/bin/python research/in_play_scanner_2026-12-08/02_replay_discovery.py` |
| Summary, clustered by day, with the smallest detectable effect | `.venv/bin/python research/in_play_scanner_2026-12-08/03_summarize.py` → `outputs/summary.txt` |

**Assumptions and limits:**

- **Universe:** the live top-750 list as of 2026-12-08, applied to past dates, so it is survivor-shaped.
- **Window:** 2026-04-01 to 05-14 (31 sessions, before the sealed test start of 2026-05-15). 12-08 is replayed for description only.
- **Scan:** 09:30–11:00 regular session only; live also scans 04:00–09:30.
- **Trades:** entry at the next minute's open, exit at the close. Gross; 5 bp shown as a sensitivity. Option spreads not measured.
- **Control:** the equal-weight mean of all other universe names over the same window and side.
- **Cache:** `cache/` (parquet, gitignored) is rebuilt by step 1.
