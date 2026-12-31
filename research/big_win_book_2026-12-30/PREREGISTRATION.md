# Big-win book: rules fixed before any result (2026-12-30)

**Goal.** A paper book of a few long calls a week on stocks likely to run. The model learns from **stocks**: price, volume,
volatility and what the option market charges. Only the answer it is graded on comes from the option: did the call double?

**Universe.** Each week, the 500 common stocks with the highest dollar volume in the *previous calendar month*
(`pit_universe`, includes names that later delisted), raw price at least $5. Not filtered by our modules.

**Clock.** Decide after the last session of each week using data through that close. Enter the next session at the
option's volume-weighted daily price plus half the assumed spread. Expiry: nearest standard monthly at least 28 calendar
days after entry. Contract: listed strike nearest spot (ATM), with at least 10 contracts traded on both the decision day
and the entry day. An OTM call (nearest +7%) is a secondary read.

**Label.** `double`: the call's daily VWAP, or its intrinsic value at a close, reaches 2x the entry cost after the entry
day and by expiry. **Payoff:** sell at 2x, otherwise intrinsic at expiry. Splits are handled through adjusted prices.

**Costs.** Half-spread is charged on entry and on any sale before expiry, from recorded quotes; also shown at double.

**Periods.** Walk-forward by month, training only on trades whose expiry is before the decision date, at least 6 months.
Development: decisions through 2025-12. **Holdout, read once: 2026-01 to decisions whose expiry is by 2026-09-30.**
October-November 2026 stays sealed. The user's 17 swing cases are illustrations only, never used to fit or choose.

**Arms (all fixed).**
- ALL: every eligible name. CHEAP: top third that week by realised (mean of 20/60 sessions) / implied vol.
- MODEL: top 10 a week by predicted chance of doubling (gradient-boosted trees, one fixed setting; logistic as reference).
- STARTED: close above the prior 20-session high on at least 1.5x the 20-day average volume.
- **BOOK = in the model's top 50, CHEAP and STARTED; at most 3 a week by model score.**
- TWIN: same model trained on labels shuffled within week, top 10 and same BOOK rule.

**Primary reads on the holdout.** (1) MODEL top 10 minus ALL, payoff; (2) BOOK payoff above 0 and above ALL. Month-block
bootstrap, 95%. A pass needs the interval above 0, at least 60% of months positive, and to beat TWIN.
Verdicts: Works / Doesn't work / Can't tell yet, with the number of extra trades needed.
