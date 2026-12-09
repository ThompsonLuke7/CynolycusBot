# Do dealer levels pin price? Pre-registered test (written 2026-12-04, before any result was computed)

## Why

On 2026-12-03 SPY spent the afternoon between 738 (put wall) and 740 (call wall) and closed at about
739.03, on the gamma flip (about 739.0). The user asked whether that is a tradable pattern, since earlier
studies are remembered as "options levels didn't work". None of those studies tested pinning:

- range_fade_2026-11-23: a fade of the PRICE balance envelope, not of dealer walls. Unconditional = 0
  (power-adequate); conditioned on GEX+ it leaned positive (+3 to +8 bps, all 4 variants) but MDE80 was
  5-10 bps: not measurable.
- order_flow_2026-12-02 section 6: QQQ touches of many level kinds pooled (dealer walls were one kind),
  September only, 203 touches, about 50/50 run/hold, control too small.
- regime E16: prior-day/5-day high/low breaks, not dealer levels.
- Live Dealer Ranker / intraday-structure losses were confounded by bugs (dealer snapshot as-of-open bug,
  stuck index setups, deep-OTM option selection): not a test of the levels.

## Question

Given the dealer levels known at a decision time t (call wall, put wall, magnet, gamma flip, from the
latest archived per-minute ladder at or before t), does the rest of the session stay inside, or end near,
those levels more than levels of the same shape that carry no information about that day?

## Data

- Levels: `Data/dealer_positioning/{SPY,QQQ,IWM}/snapshots/gamma_ladder_<UTC>.csv`, per-minute ladders
  from Schwab option chains (from 2026-06-12). Levels use the live definitions,
  `strategies/dealer_positioning/levels._core_levels_from_ladder(..., magnet_quantile=0.90)`:
  call wall = strike above spot with the largest call GEX; put wall = strike below spot with the most
  negative put GEX; magnet = nearest top-decile |net GEX| strike; flip = nearest net-GEX sign change.
- Prices: Alpaca SIP 1-minute bars, raw (unadjusted, to match strikes), regular hours.
- Sessions: every session with ladders EXCEPT 2026-10-01..2026-11-30, the sealed test window. That
  window is held out for a one-shot confirmation if this test passes and the user approves.

## Design

- Decision times t: 11:00, 12:00, 13:00, 14:00, 15:00 ET. The snapshot must be at most 5 minutes old and
  timestamped at or before t. The price at t is the close of the 1-minute bar that ends at t.
- Outcomes over t to the 16:00 close:
  - H1 (primary): the close is inside [put wall, call wall].
  - H2: the whole rest-of-session high/low stays inside [put wall, call wall].
  - H3: |close − magnet| / price at t (smaller = closer pin).
  - H4: |close − gamma flip| / price at t.
- Null control ("transplant"): for each (symbol, session, t), take every OTHER session's levels for the
  same symbol and time, express them as offsets from that session's price at t, and re-anchor them to
  this session's price at t. The control outcome is the mean over donors. It keeps the band width and
  asymmetry distribution but removes any information about the day. Effect = actual − control.
  A second H1/H2 control: a band of the same width centred on the price at t.
- Unit of inference: the session. Effects are averaged over times and symbols within a session, so one
  number per session; 95% CI from 10,000 session bootstraps; MDE80 = 2.8 × SE.

## Pass rule (fixed now)

H1 passes if the effect is > 0, its 95% CI excludes 0, and it has the same sign in both halves of the
sample (sessions before and after the median date). Secondary, reported regardless: H1-H4 split by the sign
of net GEX at t (the pin story predicts a larger effect when net GEX > 0). A null is reported with its MDE.

## Not tested here

Tradability: costs, entries, stops, option pricing. This only asks whether the levels carry information
about where price goes for the rest of the day.
