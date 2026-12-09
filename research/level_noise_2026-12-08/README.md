# Level touches: which noise filter separates real SPY levels from fake ones? (2026-12-08, exploratory)

**Question (user, 2026-12-08).** Wicks cross levels constantly. Would 2–3-minute candles, or another way of
filtering noise, show level behaviour more cleanly? The user also circled today's touches on the Amethyst chart
(bounces and consolidations near levels) as evidence that price respects the levels.

**Label: exploratory, in-sample.** The 62 sessions are the ES-study days, whose outcomes have been looked at before.
This ranks filters for a fixed test on the bought 2023–2026 history; it proves nothing by itself.

## Design ([`02_noise_filters.py`](./02_noise_filters.py))

- Sessions: the 62 ES-study level days (live Amethyst ladders: 2026-06-12..09-30 and 12-01..04; sealed Oct–Nov out).
- Levels, each known at the bar end where it is used:
  - TA: prior high/low/close, premarket high/low (04:00–09:29 SIP), opening-range high/low (usable from 10:00).
  - OPT: strikes holding a call-wall / put-wall / magnet role in the latest live ladder snapshot (≤ 15 min old), from
    the live code (`_core_levels_from_ladder`, magnet quantile 0.90). A strike counts only while it holds a role.
  - VOL: the 3 strikes with the most option volume so far today (the page's Volume #1–3). Built from today's own
    trading, so kept separate.
- Fake levels: the whole day's level set shifted by one offset ±U(0.15, 0.50) × ATR14, 3 shifted copies per day.
  Spacing and active minutes are kept; only the alignment with price is broken. (A first version shifted levels one
  at a time and kept them away from every real level; it pushed fakes away from where price trades, with about 20×
  fewer touches, and was replaced before any hold rate was read.)
- Event rules, each at 1-, 2-, 3- and 5-minute bars (coarse bars at every start offset):
  - **wick**: bar high/low within the band; re-armed after a close more than one band away;
  - **wick_H**: re-armed only after a close a full outcome barrier away;
  - **close**: the bar *close* within the band;
  - **visit**: one event per visit. It starts at the first close inside the band and ends only when a close reaches
    a barrier on either side. Nothing inside a visit counts again.
- Band 0.05 × ATR14 (`atr`), or an intraday-volatility band (`ivol`, 1.55 × the mean 1-minute range of the prior
  30 bars, scaled to the same median).
- Outcome, identical for every rule: from the event bar's close, the first 1-minute close 0.10 × ATR14 beyond the
  level on the approach side (held) or through it (broke). Events start 10:00–15:30; 4% still open at the close were
  dropped.
- Score: excess hold = real hold rate − fake hold rate, with a 95% interval from resampling days.
- Dwell: share of 10:00–15:59 closes within the band of levels fixed at 10:00, vs each level mirrored around the
  10:00 price (same distance from the start).

## Results (run 2026-12-08 17:49 ET; [`outputs/stdout_02.txt`](./outputs/stdout_02.txt))

TA + OPT levels together:

| Bars | Band | Rule | Events/day | Hold real | Hold fake | Excess [95%] | Start-offset range |
|---|---|---|---|---|---|---|---|
| 1m | atr | wick | 94 | 71.3% | 72.3% | −1.0 [−3.3, +1.4] | |
| 1m | atr | close | 62 | 64.0% | 65.2% | −1.2 [−4.0, +1.4] | |
| 1m | atr | wick_H | 34 | 70.3% | 69.7% | +0.6 [−2.3, +3.4] | |
| 1m | atr | visit | 27 | 63.5% | 63.3% | +0.2 [−3.2, +3.5] | |
| 1m | ivol | visit | 36 | 71.4% | 72.4% | −1.0 [−4.4, +2.2] | |
| 2m | atr | visit | 23 | 61.7% | 61.1% | +0.6 [−2.8, +4.0] | +0.3..+0.8 |
| 3m | atr | visit | 20 | 60.5% | 60.3% | +0.3 [−3.5, +3.9] | −0.8..+1.4 |
| 5m | atr | visit | 16 | 58.0% | 58.6% | −0.6 [−4.7, +3.6] | −1.3..+0.2 |
| 3m | atr | wick | 55 | 71.0% | 71.8% | −0.8 [−3.1, +1.6] | −1.0..−0.7 |
| 5m | atr | wick | 43 | 70.4% | 71.1% | −0.6 [−3.2, +1.7] | −1.0..−0.1 |

All 20 combinations are in [`outputs/filters_summary.csv`](./outputs/filters_summary.csv).

- **Filters cut the noise but don't reveal a level effect.** Every filter removes most of the repeat touches (94 → 27
  events a day for visits). But in every version, real levels hold about as often as the same levels shifted
  0.15–0.5 ATR away: excess between −2 and +1 point, intervals about ±3 points.
- **Coarser candles: doesn't work here.** 2-, 3- and 5-minute bars give the same answer as 1-minute, at every start
  offset.
- The hold rate itself (~60–70%) is mostly mechanical: fake levels get it too. This matches the ES study's
  random-walk finding.
- By layer (1-minute, visit rule): TA +1.2 [−3.0, +4.9], OPT −0.7 [−5.3, +3.6], VOL +3.5 [−1.1, +8.0]. OPT on
  the wick rule was +3.5 [+0.1, +7.1], one of 12 layer cells, so treat it as chance until it repeats.
- **Dwell (consolidation):**
  - Options levels fixed at 10:00: price sat near them 5.4% of the time vs 2.9% at the mirror level.
    Day-level difference +2.0 points [−2.0, +6.8], from only 36 levels. Can't tell yet.
  - TA levels: 2.3% vs 4.7% (price spends more time inside the opening range than at its edges).
- Size check: with this sample, an excess of about 4 points would show up (MDE80 ≈ 2.8 × SE). So "doesn't work" here
  means "no effect of 4+ points"; smaller effects need the 815-day history (MDE about 1–1.5 points).

## Today's chart (2026-12-08; [`03_today.py`](./03_today.py), [`outputs/stdout_03_today.txt`](./outputs/stdout_03_today.txt))

- **The options levels moved during the day.** In the archived 0–2-day ladder the call wall/magnet was:
  - 725 until 10:42;
  - 721 from 10:58 to 11:50;
  - 723 from 11:51 to 13:35;
  - 725 again from about 14:08.
  The page draws the latest levels across the whole day, so morning touches look like reactions to lines that
  weren't there yet.
- **The 724 "Ceiling · Magnet 78% · Vol #1" line** comes from the page's *Through Week* view (every expiry through
  Friday). In the archived 0–2-day ladder, 724 never had a wall or magnet role today; it was a volume top-3 strike,
  which is built from where today's trading happened.
- **Coverage.** ATR14 was $15.06, so the page's confluence band was ±$1.51. Price was within that band of some drawn
  level in **100%** of minutes 10:00–15:59. The three shifted copies of the same level set covered 77%, 34% and 68%,
  partly because today's whole range was only $6 (0.4 ATR) and the shifts put some copies outside it.
- **Visits today** (visit rule, 0.05-ATR band $0.75, barrier $1.51): 32 visits; 12 held, 14 broke, 6 still open at
  the close (46% held). Some of the user's circles match:
  - the 720 magnet hold at 10:42;
  - the prior-close hold at 12:16;
  - the 723 magnet hold at 13:37 and 14:34;
  - the 725 / premarket-high / prior-high holds at 14:08–14:23.
  Others broke: premarket low, opening-range low and 723 at 10:00; the 721 magnet three times at 10:44–10:58; 723 at
  12:01–12:11. The 09:45 rejection at the 725.3–725.8 stack was before the 10:00 start.
- One day can't separate a level effect from chance. It shows why the chart looks convincing: with lines every
  $0.65 and a $1.51 band, every bounce and every pause lands "at a level".

## Verdict

- **Coarser candles: doesn't work** (no change at 2, 3 or 5 minutes, any start offset).
- **Visit counting, close-only, re-arm rules, intraday bands: don't work** as separators. They are still the right
  way to count, because they stop one consolidation from becoming 20 events. Use **visit at 1-minute closes** as
  the event definition from here on.
- **Levels hold more often than fake levels: doesn't work at the 4-point size this sample can see.** Consolidation
  near options levels (dwell): can't tell yet, needs ~10× the levels.

## Next testable variants

1. **The bought 2023-03..2026-05 history (815 sessions).** Options levels rebuilt from OPRA (validated in
   [`../options_levels_2026-12-08`](../options_levels_2026-12-08/README.md)), TA levels from SIP bars. Run the visit
   rule, the shifted-copy fakes and dwell once, with rules fixed before the rebuild. MDE about 1–1.5 points.
2. **Confluence and context.** Whether TA and options levels within one band of each other behave differently, by
   gamma sign and time of day, on the same history.
3. **The Through Week view.** The archive and the history use the 0–2-day view; the user watches Through Week.
   Rebuilding it needs Monday/Tuesday expiries 3–4 days out (price to be quoted).
4. **Tape layer (free).** SPY SIP trades + quotes exist for 216 sessions, including all 62 of these. Absorption
   (volume traded at a level while the quote holds) can be measured there before buying more ES book days.

## Sources

No external sources. Data/API: Alpaca SIP 1-minute bars (SPY regular session, premarket, daily); live Amethyst SPY
ladder snapshots (`Data/dealer_positioning/SPY/snapshots`, Schwab chain); levels via
`strategies.dealer_positioning.levels`.
