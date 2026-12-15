# Pre-registration: do mid-session "speeding up" triggers, with or without news, beat the same-moment universe? (2025)

Written 2026-12-10, 01:02 ET, before any 2025 minute bar or news item for this test was fetched.
Its SHA-256 is recorded in `README.md` and `LIVING_SUMMARY.md`. Any change after the data is
fetched must be listed under "Deviations" at the end, with the reason. Nothing above that heading is edited.

## Why

On 2026-12-08, APP, AVAV and IBM ran on news while the indexes were mixed. The opening scanner was
blind (mixed-feed volume units), and its 60-name cap was full by ~09:33. Both are fixed in code as of
2026-12-10. The scanner now scans until 15:00 under per-window budgets and has a flush-then-reclaim
trigger. Whether those mid-session triggers pick names worth trading is untested. The only evidence
so far is exploratory: 31 sessions (2026-04-01..05-14), where the acceleration trigger's longs beat
a same-moment control by +0.50% to the close (t 2.1, n=245). That is a lead, not a result. 2025 is
fresh data for this question and lies before the sealed test window, which starts 2026-05-15.

## Frozen inputs

| Item | Value |
|---|---|
| Trigger code | `strategies/intraday_structure/candidate_sources.py`, `OpeningMomentumCandidateFeed.observe()`, sha256 prefix `38abb9bf89e5cd3d` |
| Policy | `strategies/intraday_structure/config/intraday_structure_v1.json` `opening_discovery` (sha256 prefix `58d914d985f333cd`), with `stream_feed="sip"` because the replay feeds SIP bars |
| News relevance | `signals/news/ticker_relevance.py`, sha256 prefix `6e1cef11aee5bd3b`, rule E (`require_company_name=True`), company names as on disk 2026-12-10 |
| Universe | live opening-discovery top-750 + SPY/QQQ as of 2026-12-08, the same list as the spring replay. Survivor-shaped: today's liquid names applied to 2025 |
| Sessions | every NYSE session 2025-01-02 .. 2025-12-31 (`core.calendar`) |
| Minute bars | Alpaca SIP 1-minute, 09:30-16:00 ET, raw (unadjusted). No pre-market, as in the spring replay, so volume pace omits pre-market volume |
| Daily bars | Alpaca SIP daily, raw. Prior close and 20-session ADV come strictly from sessions before the replayed one |
| News | Alpaca news API, all items, `created_at` timestamp, tagged symbols; kept only if they pass rule E |

## Replay

Each session's minute bars, sorted by time then symbol, pass through `observe()` with a fresh feed
whose baselines are that session's prior close and ADV. A trigger is observed at its bar's close.

## Trade and control

- **Entry:** the open of the first minute bar after the trigger bar. **Exit:** the close of the
  session's last regular-session minute bar. Long only for the primary tests.
- **Cost:** 10 bp round trip, subtracted from every trade (net). Gross is also reported.
- **Control:** the equal-weight mean, over every other universe name with a bar at the entry minute,
  of the same entry-to-close return. This removes the market's and the universe's drift at that moment.
- **Excess** = trade return − control return.

## Primary tests (one-sided, Holm-corrected across the three at family α = 0.05)

| # | Trades | Statistic |
|---|---|---|
| P1 | `rth_acceleration_leader` longs emitted 09:45 ≤ t < 15:00 | mean net excess > 0; per-session means, t-test across sessions |
| P2 | `flush_reclaim` longs emitted 09:45 ≤ t < 15:00 | as P1 |
| P3 | P1 ∪ P2 trades | net excess with a rule-E Alpaca news item on the ticker in the 60 minutes up to the trigger bar's close, minus net excess without one; OLS of excess on the news flag, standard errors clustered by session |

## Verdicts (plain words, decided in advance)

- **Works:** Holm-adjusted p < 0.05, AND mean net excess (P3: the difference) is positive in at least
  3 of the 4 calendar quarters of 2025.
- **Doesn't work:** the one-sided 95% upper bound of mean net excess (P3: the difference) is below
  +0.10% per trade. Anything smaller does not pay for the slippage these names carry.
- **Can't tell yet:** anything else. The report then gives the number of sessions needed for 80% power
  at the observed effect.
- A test with fewer than 100 trades is "can't tell yet (too few trades)" whatever its p-value.

## Size check (before running)

The spring replay gives a per-trade SD of about 3.7% (+0.50% at t 2.1 on 245 trades). Window budgets
allow 6 promotions per 30-minute window across all triggers, so P1 should get roughly 3-6 trades a
session: about 750-1,500 over 250 sessions. Assuming an intra-session correlation of 0.1, the standard
error is about 0.13%. The smallest effect detectable at 80% power is then about **0.3% per trade**
(P1). P2's trade count is unknown; if it is below 100, P2 cannot be judged. P3 is weaker: if 10-20%
of trades carry news, the smallest detectable difference is about **0.8%**. A real but smaller news
effect would come out "can't tell yet", not "doesn't work".

## Secondary (descriptive only, no verdicts)

The gap trigger (`gap_volume_leader`), `pop_failure` and acceleration shorts. Results by quarter, by
entry-time bucket (09:45-11:00, 11:00-13:00, 13:00-15:00), and over 2025-04-02..04-30 (the tariff
crash and rebound). MFE/MAE to the close. Trades per session and budget-window fill.

## Known limits

- Survivor-shaped universe (today's top-750). The control shares it, which nets out part of the tilt.
- Bars are unadjusted. A split on the session date is caught by a prior-close jump; sessions with a
  >40% prior-close→open jump on a name are dropped for that name and the count is reported.
- Alpaca's 2025 news may come from a different vendor than in 2026 (fiscal.ai in 2026). Coverage
  is reported as items per session.
- No intrabar fills, halts or borrow. The 10 bp cost is a stock round trip. Options are not modelled.

## Deviations

**D1 (2026-12-10 01:06 ET, before any replay was run or any result seen): P3 cannot be run on 2025.**
The fetch returned zero Alpaca news items for every 2025 session. Direct probes then gave 0 items for
2024-06-10, 2025-06-10, 2025-12-15, 2026-01-12 and 2026-03-10, but 678-1,166 fiscal.ai items a day
from 2026-05-12 on. Alpaca's archive starts in spring 2026, so its 2025 history does not exist. The
project's own archive (`news_records.parquet`) has only 137 universe items in 2025 between 08:45 and
15:00 ET, and only 6% of its 2025 timestamps carry a time of day. No source we hold can mark "news in
the 60 minutes before a trigger" for 2025. This should have been probed before P3 was written. Changes:

1. The 2025 run tests P1 and P2 only. Holm runs over those two (family α = 0.05). Verdict rules unchanged.
2. P3 becomes a **forward test**, same definitions. A trade is a live `rth_acceleration_leader` or
   `flush_reclaim` long emitted 09:45-15:00 from 2026-12-10 on, found in `decision_events.jsonl` by
   `discovery_trigger` and a `prior_close_date` equal to the previous session. Its news flag is set by
   any `alpaca_news` record in `live_catalyst_records.parquet` for the ticker with timestamp in the 60
   minutes up to the trigger bar's close (rule E was applied at ingestion). Returns come from Alpaca SIP
   minute bars fetched after the session. P3's own one-sided α is 0.05, and the 100-trade minimum and
   the quarter rule are replaced by: at least 100 trades with news and 100 without.
3. The 244 empty `cache/news_2025-*.parquet` files were deleted. `02_replay.py` still sets `news60`
   (always False for 2025) so its output format does not change.
