# Round 2: three follow-up tests, pre-registered (written 2026-12-04, before any round-2 number was computed)

The user asked for the three next variants from round 1 ([README.md](README.md)), excluding the sealed
Oct-Nov 2026 window. Common rules are unchanged from [PLAN.md](PLAN.md):
- decisions at 11:00-15:00 ET;
- the latest ladder at or before t, at most 5 minutes old, with the live level definitions (q = 0.90);
- SIP raw 1-minute bars;
- sessions outside 2026-10-01..2026-11-30, no early closes;
- the session as the unit of inference, with 10,000 session bootstraps.

**Multiple testing.** There are three primary tests, so each uses a 98.3% CI (Bonferroni, 0.05/3).
A test passes if:
- the effect has the predicted sign;
- its 98.3% CI excludes 0;
- it has the same sign in both halves of its primary set (sessions before/after the median date).

Nulls are reported with their MDE80.

**Data sets.**
- Discovery set: SPY, QQQ, IWM (57 sessions). Already used in round 1.
- Fresh set: GLD and SLV (0-2 DTE ladders, about 61 unsealed sessions each, never looked at), plus SPX
  (11 sessions, 06-12..07-08). There are no SPX bars, so SPX prices come from the ladder's own spot field:
  the spot at t, and the last snapshot between 15:55 and 16:00 as the close. SPX is used only where a test
  needs just t and the close (V1).

## V1: the gamma flip attracts the close when net GEX > 0

This hint came from the discovery set, so the discovery set cannot confirm it.

- **Rows:** net GEX > 0 at t.
- **Primary outcome:** |close − flip| / price at t.
- **Control:** flips of OTHER sessions' net-GEX > 0 rows (same symbol and time), re-anchored to this price.
- **Prediction:** effect < 0 (the close is nearer the real flip).
- **Secondary outcome:** movement toward the flip, sign(flip − p) × (close − p) / p. Prediction: > 0.
- **Primary set:** the fresh set (GLD, SLV, SPX). The discovery set is reported, not counted.

## V2: expiration-day pin to the largest open-interest strike

- **Rows:** weekly expiration days, the last trading day of each calendar week (usually Friday).
- **Pin target:** the strike with the largest call + put open interest within ±1% of price at t, from the
  0-2 DTE ladder. On Fridays that covers the Friday and the next two expiries.
- **Primary outcome:** |close − pin target| / price at t.
- **Control:** other expiration days' targets (same symbol and time), re-anchored.
- **Prediction:** effect < 0.
- **Secondary outcomes:** the same effect on non-expiration days, and the difference (expiration minus
  other days; prediction < 0); H1 containment on expiration days.
- **Primary set:** SPY, QQQ, IWM. **Replication:** GLD, SLV.

## V3: strong walls hold

- **Per side.** The call wall above price: does the rest-of-session high stay at or below it? The put wall
  below price: does the low stay at or above it?
- **Wall strength:** the wall strike's share of that side's GEX in the ladder: call GEX at the call wall
  over total call GEX on strikes above spot; same for puts below spot.
- **Strong:** the top quintile of strength within symbol and side, with cut-offs from the ladders only
  (no outcomes).
- **Primary outcome:** hold rate of strong walls minus a control. The control is OTHER sessions' strong
  walls of the same side, symbol and time, re-anchored, so the distance distribution matches.
- **Prediction:** effect > 0. Sides are pooled per session.
- **Secondary outcome:** the same effect for the other (non-strong) walls, and strong minus non-strong.
- **Primary set:** SPY, QQQ, IWM. **Replication:** GLD, SLV.
