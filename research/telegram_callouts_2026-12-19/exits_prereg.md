# Exit-rule test: pre-registration (written 2026-12-20, before any exit result was computed)

Question (user, 2026-12-20): would different exits have turned PrimeOption's alerts into profits?

Entries: every scored alert, follower fill = first 1-minute bar after the post minute (mid = VWAP,
conservative = bar high), free-channel clock primary, VIP clock secondary. Same contracts and bars as the
2026-12-19 update. Triggers use bar VWAP (not the high), checked from the bar after the fill.
Mid exit = trigger bar VWAP; conservative exit = trigger bar low.

Rules (fixed list, nothing added after results):
* E0 baseline: follow-all R4, settled (their first close/claim, else hold to expiry/15 days).
* E1 flat at 15:45 ET on the fill day (last bar at or before 15:45).
* E2 take profit +25%, else flat 15:45.
* E3 take profit +50%, else flat 15:45.
* E4 take profit +100%, else flat 15:45.
* E5 take profit +50% or stop -50%, else flat 15:45.
* E6 trail: once VWAP has reached +50%, exit when VWAP gives back half of the best gain; else flat 15:45.
* E7 sell half at +50% (VWAP), the other half follows E0.
* E8 take profit +100% (VWAP) before the E0 exit, else E0.

Control: same contract, same fill day, an entry at every minute 09:35-15:45 ET with a print, same rule
(E7/E8 controls share the follower's E0 exit time and price; entries after it are skipped).
Excess = follower minus mean control. t on per-day means; MDE = 2.8 x SE.

Selection: the rule with the highest free-channel mean return (mid) on alerts from 2026-08-14 to 2026-10-16
is THE pick. It is judged on 2026-10-19 to 2026-12-18 (the user's "last two months"), which is not used for
selection. Verdict words: Works only if the pick's test-period mean at conservative fills is > 0 AND its
excess vs random entry is > 0 with t >= 2. All other rules are reported as exploratory (9 rules: multiple
comparisons).
