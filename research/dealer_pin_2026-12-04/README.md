# Do dealer levels pin price? Result (2026-12-04)

Pre-registered in [PLAN.md](PLAN.md) before anything was computed. Code: [pin_test.py](pin_test.py);
outputs: `outputs/results.json`, `outputs/rows.parquet` (one row per symbol, session and decision time).

## Answer

**No measurable pinning in this sample. The pre-registered rule fails.** The rest-of-session price does not
stay inside the walls, or end nearer the magnet or gamma flip, any more often than walls taken from other
days and moved to today's price. The point estimate for the primary test is slightly negative.

| Test (decision times 11:00-15:00 ET, 57 sessions, SPY/QQQ/IWM, 834 rows) | Actual walls | Walls from other days | Effect [95% CI] | MDE80 |
|---|---|---|---|---|
| H1: close inside [put wall, call wall] | 63.1% | 66.3% | −3.6 pp [−8.8, +1.6] | 7.5 pp |
| H2: whole rest of session inside the walls | 34.9% | 37.5% | −2.7 pp [−9.2, +3.8] | 9.2 pp |
| H3: distance of the close to the magnet (% of price) | 0.30% | 0.30% | −0.00 pp [−0.02, +0.02] | 0.03 pp |
| H4: distance of the close to the gamma flip (% of price) | 0.68% | 0.66% | +0.02 pp [−0.09, +0.15] | 0.17 pp |

- **Halves.** H1 is +3.3 pp in the first 29 sessions (June to mid-August) and −10.8 pp [−17.9, −3.9] in the
  last 28. The pass rule needed the same positive sign in both.
- **Net GEX > 0 (the regime where pinning is supposed to happen).** H1 −7.1 pp [−14.4, +0.2]. Not better.
  H4 is the one hint: the close sits 0.11% of price nearer the flip [−0.23, +0.02], about $0.80 on SPY.
  This is a secondary cut with a CI that includes 0, so it is a hypothesis for a new pre-registered test,
  not a finding.
- **Each symbol and each decision time** has an H1 effect at or below zero (SPY −7.6 pp, QQQ −1.4, IWM −1.8).
- **Against a same-width band centred on the price**, the real walls contain the close 12.7 pp LESS often
  (63.1% vs 75.5%). The walls usually sit unevenly around price (one close, one far), so price leaves through
  the near side more often than it would from the middle of a band.
- **Power.** H3 is a power-adequate null: if the magnet pulled the close more than about 0.03% of price
  (about $0.22 on SPY) nearer than a random magnet, this would have shown it. H1 cannot rule out an edge
  smaller than about 7.5 pp.

## What 2026-12-03 looked like, point in time

Rebuilt from the archived 0-2 DTE ladders (not the end-of-day view in the screenshot):

- The 740 call wall was in place from the first ladder (09:56, price 735.91). Price rallied into it and
  stalled.
- The gamma flip held near 739.0 from 10:00 to the close; SPY closed at about 739.0.
- The 738 put wall appears only once price was above 738 (from 11:55). The put wall is defined as the
  largest put-GEX strike BELOW price, so it switched back to 735 whenever price dipped under 738
  (14:00, 15:00).
- Net GEX rose to +$290M to +$430M by midday.

The day fits the pin story. Across 57 sessions, though, a band of the same width with no information about
the day held the price at least as well. Afternoons that stay inside a 0.7% band are common (about 35% of
the time from any given hour), so a day like 12-03 is what the eye remembers. The test asks whether the walls
made it more likely; here they did not.

## Data and checks

- **Levels.** Archived per-minute ladders, `Data/dealer_positioning/{SPY,QQQ,IWM}/snapshots`, built from
  Schwab option chains with expiries 0, 1 and 2 days out (`strategies/dealer_positioning/config.py`
  `dte_offsets`): the short-dated gamma the pin story is about. The level definitions are the live ones,
  `levels._core_levels_from_ladder(q=0.90)`. The snapshot is the latest at or before t and at most
  5 minutes old (median age 24 s).
- **Prices.** Alpaca SIP 1-minute bars, raw (unadjusted, to match strikes), regular hours, cached under
  `Data/research/dealer_pin_2026-12-04/bars_1m/`.
- **Timing check.** The snapshot's own spot vs the 1-minute bar close at t: median gap 0.007%, 99th
  percentile 0.058%, so the levels are not mis-timed.
- **By construction** price sits between the walls at t (98.4%; the rest is price moving across a wall
  in the snapshot's last seconds). The median wall band is 0.70% of price wide.
- **Sessions.** 57 sessions from 2026-06-12 to 2026-12-03. Excluded: the sealed test window
  2026-10-01..2026-11-30, early-close days, and days with no ladder near a decision time.

## Limits

- 57 sessions; three symbols move together, so the session is the unit of inference.
- This tests information content, not a trading rule (no costs or entries). If the walls carry no
  containment information, fading them adds nothing beyond fading any level at the same distance. The
  unconditional range fade was already about 0 (`research/range_fade_2026-11-23`).
- The screenshot used Amethyst's "Through Week" expiry scope; these ladders use 0-2 DTE. On 12-03 the two
  gave the same walls (740/738).

## Next testable variants

1. **Flip attraction when net GEX > 0** (the H4 hint, −0.11%): pre-register it alone, then run it once on
   the sealed Oct-Nov window if the user approves unsealing it for this question, or on sessions collected
   from now on.
2. **Expiration-day pin**: only sessions where the 0 DTE expiry dominates the ladder's gamma (Fridays,
   monthly expiries), measured at the strike with the most 0 DTE open interest.
3. **Strong walls only**: walls whose GEX share is in the top quintile of the ladder. The theory says weak
   walls should not hold, and this test pooled them.

## Round 2 (2026-12-04): the three follow-up tests

Pre-registered in [PLAN_round2.md](PLAN_round2.md) before any round-2 number was computed; code
[round2.py](round2.py); outputs `outputs/round2_results.json`, `outputs/round2_rows.parquet`. Oct-Nov 2026
is excluded (the user's instruction; 0 rows checked). With three primary tests each uses a 98.3% CI.
**All three fail.** None reaches significance, and most point estimates have the wrong sign.

| Test | Set | Effect [98.3% CI] | MDE80 | Verdict |
|---|---|---|---|---|
| V1 flip pulls the close when net GEX > 0 (distance, % of price; predicted < 0) | fresh: GLD, SLV, SPX (41 sessions) | +0.05% [−0.30, +0.45] | 0.43% | fail; not measurable at the hinted size (0.11%) |
| same, discovery set (not counted) | SPY, QQQ, IWM (47) | −0.05% [−0.18, +0.10] | 0.17% | the round-1 hint halves with a matched control |
| V1 secondary: close moves toward the flip (predicted > 0) | fresh / discovery | −0.03% / −0.04% | 0.10% / 0.08% | wrong sign in both |
| V2 expiration-day pin to the largest-OI strike (distance; predicted < 0) | SPY, QQQ, IWM (11 expiration days) | +0.02% [−0.10, +0.13] | 0.14% | fail |
| same | GLD, SLV (10) | +0.03% [−0.08, +0.12] | 0.12% | fail |
| V2 secondary: expiration day minus other days | SPY, QQQ, IWM | −0.01% [−0.14, +0.12] | 0.15% | no difference |
| V2 secondary: close inside the walls on expiration days (pp) | SPY, QQQ, IWM / GLD, SLV | +2.9 / +9.5 [−0.0, +17.9] | 10 / 11 | not significant |
| V3 strong walls hold (pp; predicted > 0) | SPY, QQQ, IWM (51) | −0.4 [−9.7, +9.1] | 11.0 | fail |
| same | GLD, SLV (44) | +0.7 [−12.8, +13.7] | 15.8 | fail |
| V3 secondary: strong minus other walls | SPY, QQQ, IWM | −0.0 [−10.3, +10.3] | 12.3 | no difference |

Notes:
- **V1.** The round-1 hint (−0.11%) used a control that mixed flips from every regime. With flips drawn only
  from other net-GEX > 0 rows, it shrinks to −0.05% on the same data, and price drifts slightly AWAY from the
  flip rather than toward it. On the fresh symbols the MDE (0.43%) is four times the hinted effect, because
  gold and silver flips sit about twice as far from price (1.35% vs 0.64%). So the fresh set cannot settle
  an effect of the hinted size either way: not measurable there, rather than refuted.
- **V2.** With 10-11 expiration days per set, a pin smaller than about 0.14% of price (about $1 on SPY)
  cannot be measured. A larger pull to the largest-OI strike is ruled out. The GLD/SLV containment figure
  (+9.5 pp, CI touching 0) is one of about a dozen secondary numbers, so a near-miss like it is expected by
  chance.
- **V3.** Strong walls (median 42-44% of their side's GEX) sit about half as far from price as other walls
  (0.16-0.17% vs 0.32-0.42%), so their raw hold rate is lower (48% vs 68% on SPY/QQQ/IWM). Against other
  days' strong walls at the same distances they hold no better.

## Where this leaves dealer levels (after rounds 1 and 2)

Seven pre-registered forms of "dealer levels tell you where price goes for the rest of the day" are null on
the unsealed sessions:
- close inside the walls;
- the whole range inside the walls;
- magnet pull;
- flip pull;
- flip pull when net GEX > 0;
- expiration-day max-OI pin;
- strong walls holding.

The magnet test rules out a pull above about 0.03% of price. The others rule out large effects, but not small
ones: about 7-11 pp in hit rates, and 0.14-0.43% in distances. This does not say a trade at the levels can
never work. It says the level LOCATIONS are not measurably better than arbitrary levels at the same distance.
Whatever edge a discretionary trader gets at a wall would have to come from something else, such as the
reaction or the order flow at the touch. Recording of that started 2026-12-03 (`research/order_flow_2026-12-02`
section 7).

**Next testable variant (forward data, no unsealing).** Freeze V1 (the flip test on SPY/QQQ/IWM, net
GEX > 0, matched control) and V2 containment on expiration days, exactly as coded here. Re-run them only on
sessions from 2026-12-04 on. At the current standard error, V1 needs about 108 sessions to detect −0.11%,
about 5 months of the per-minute capture. The archive cannot be extended backwards: there is no historical
open interest for these chains.

## Sources

- Charles Schwab, Trader API (market data: option chains), developer portal https://developer.schwab.com,
  retrieved 2026-12-04. Source of the archived gamma ladders, captured by `strategies/dealer_positioning`.
  The exact option-chain reference page is not recorded here (incomplete).
- Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars), retrieved
  2026-12-04. Fetched with `feed=sip`, `adjustment=raw`, regular hours.
- Round 2 adds the GLD and SLV ladders (same Schwab capture), the SPX ladders from 2026-06-12..07-08 (the
  SPX chain stopped being served after that), and GLD/SLV SIP bars from the same Alpaca endpoint.
- No papers or articles were used. The GEX-pinning idea under test is the common practitioner one; this
  test does not cite a specific source for it.
