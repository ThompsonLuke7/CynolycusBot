# Cheap big moves: rules fixed before any result was read (2026-12-30)

**T1, SPY 0DTE straddle.** Databento OPRA one-minute quotes, 2023-03 to 2026-09. October-November 2026 stays sealed.
- Expected move = k(clock) x frozen range-model forecast. k is fit on 2016-2022 only. The range model itself was fit
  on 2016-2024, so its coefficients have mildly seen 2023-24.
- Cheapness = expected move / at-the-money straddle ask. A day is "cheap" when cheapness is in the top third of the
  previous 250 sessions (at least 60 needed).
- Buy call + put at the ask, hold to the close, settle at intrinsic, $0.02/share fees.
- **Primary: 10:00 ET, cheap days, mean return on premium above 0, and above the other days.** Session bootstrap, 95%.
- Secondary: 11:00-14:00; share of days paying 2x; one-sided in the direction of the move since the open.

**T2, single stocks.** Cached daily option bars (2024-02 to 2026-09, trade prints).
- One entry per ticker and expiry: first day with 20-35 calendar days left where one strike within 5% of spot has
  call and put volume of at least 10. Spot comes from put-call parity.
- Cheapness = trailing realised vol (mean of 20 and 60 sessions) / straddle-implied vol. Trend = 60-session return.
- Hold to expiry, 5% of premium cost.
- **Primary: call return, top third minus bottom third of cheapness within each expiry month.** Expiry-week bootstrap.
- Secondary: cheap x trend-up; share finishing at 2x.
- Known bias: these tickers were cached because our modules picked them. Only cheap-vs-expensive comparisons are read,
  not levels.

**T3, separability of our own trades.** Entry-time facts only, folds by entry day, against shuffled labels.
