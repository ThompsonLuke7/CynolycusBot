# Swing Watchlist rules: pre-registered historical check

Written 2026-12-18 before the check ran. The rules (`core/swing_watchlist/setups.py`, version `swing-watch@1`) and
ranking weights were frozen earlier the same day from the user's description and common practice. Nothing below is
tuned on the results.

**Question.** Does the page's daily Top 10 do better than other names of similar volatility on the same day?

- **Universe per session:** every file in `Data/shared/bars/1d` with at least 221 sessions of history and a close
  of at least $5, ranked by prior 20-session dollar volume. The top 1,000 form the pool, exactly as on the page.
  A non-organic share-count jump in the last 250 sessions skips the name (as on the page).
- **Sessions:** 2021-07-01 to 2026-09-30. Oct-Nov 2026 is the sealed test window and is not used. Sessions whose
  20-session volume baseline straddles the IEX->SIP switch (2026-06-03) are excluded, because relative volume
  reads about 40x too high there.
- **Trade:** enter at the next session's open. Exit at the close of the 10th session counted from entry
  (secondary: 5th). Forward windows with a non-organic share-count jump are dropped and counted, and so are
  returns above +200% or below -95%.
- **Control:** each pick is compared with the mean return of all pool names on the same session in the same
  ATR%-of-price decile (the volatility/beta tilt that produced fake top-k edges before; see
  `research/execution_quality/23_rank_depth_and_options.md` and the noise-trained-control finding).
- **Primary test:** mean excess return per pick of the Top 10, averaged per session first, Newey-West t-statistic
  with 10 lags over sessions. **Works** if the mean is positive with t >= 2 and holds in at least 3 of the 5 full
  years. **Doesn't work** if the confidence interval excludes the size of a realistic swing edge (+0.5% per
  10-session trade) and the data cannot support the claim. Otherwise **Can't tell yet**.
- **Secondary (descriptive, not used to change anything):** pivots and continuations separately. 5-session hold.
  Top 10 against all live setups on the same day (does the score ordering help?). The plan race (stop vs first
  target on daily bars, stop first when both are hit on the same day, entry at the next open). Results split by
  market state (SPY above or below its EMA50) and by year.
- **Known limits:** the cache is survivor-shaped and mostly unadjusted. Theme labels are not used. Volume before
  2026-06-03 is IEX, so liquidity is a rank only. Fills at the open ignore spread and slippage. On liquid names
  that cost is about 5-10 bp a side.

## Addendum, 2026-12-18 afternoon (written before these runs)

**Why.** (1) The user narrowed the page to the 100 most-traded stocks plus their own watched names. (2) A data
check found the 1d cache's volume before 2026-06-03 mixes feeds **across names**: 355 of the 1,498 loaded names
carry SIP volume all along (no jump at the switch), the rest IEX (15-40x smaller). A pre-switch dollar-volume rank
on the cache therefore put AZN, PBR and W above AAPL in 2024. The original run's pool and its 35% "spotlight"
score term were ranked on that mix. The setups themselves use relative volume (a name against its own history)
and are not affected.

**Fix.** Liquidity = close x volume from the SIP research daily cache (`Data/research/bars_1d_sip_adj*`, fetched
2026-09-25) before the switch, and from the shared cache after it, spliced per name only when the two agree after
the switch (median ratio 0.8-1.25 over at least 20 shared sessions; 1,493 of 1,495 loaded names agree, 1.000).
Funds/ETFs (PIT symbol table `kind == "fund"` plus the universe's ETF theme) and SPY/QQQ/IWM are left out of the
pool. Same code as the page (`spliced_dollar_volume`, `rank_session`).

**Runs.** Everything else is unchanged: sessions, feed-switch exclusion, trade, holds, control (ATR% decile within
the session's pool), Newey-West, verdict rules, secondary splits.
- **A (primary for the page as it now is):** pool = top **100** stocks by clean liquidity. With 100 names the
  control deciles hold about 10 names each, so the control is noisier than before.
- **B (correction of the original run):** pool = top **1,000** on the same clean liquidity, funds excluded.

The verdict for the page comes from A. B says whether the original "Doesn't work" survives the data fix. The
weak-market pivot lead stays a secondary split. It is reported for both runs but not promoted on either.
