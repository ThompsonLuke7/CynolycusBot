# Advisory review: the retrain's hypotheses, reasoning and what to add (2026-12-14)

Written for the owner, before the Colab retrain. It covers the four trained units: SPY, 30m, momentum/HTF and Meta.
`spy_levels` is excluded because its pre-registered recipe is fixed. Companion to [README.md](README.md),
the pre-retrain audit, whose three fixes are now applied (section "Applied 2026-12-14" there).

Everything below is a recommendation. Nothing in this file changes the kit. Items marked
**Optional / Outside Roadmap** are not part of the current retraining plan.

---

## 1. The bar each unit must clear

A score earns the slots' average excess return only to the extent that it ranks the outcome. Grinold's
fundamental law gives the back-of-envelope link
([Grinold 1989](https://doi.org/10.3905/jpm.1989.409211)):

    expected excess of the picks ~ IC x E[z | picked] x (spread of the outcome across choices)

To pay the round-trip cost, the IC must be at least `cost / (E[z] x spread)`. The spreads below were measured on our
own data on 2026-12-14. E[z] is the average standardized score of the slice each unit picks, assuming a normal distribution.

| Unit | What it picks | E[z] | Outcome spread | Round-trip cost | IC needed just to pay costs |
|---|---|---|---|---|---|
| SPY (b) | top ~12% of minutes | 1.67 | 25.6 bp (SD of SPY 40-min returns, SIP 2021-25) | 2 bp | **~0.047** |
| 30m | top 5 of ~1,150 | 2.94 | 4.2% (cross-sectional SD of the 2-session return, 2024) | 10 bp | **~0.008** |
| Momentum | top 10 of ~1,500 | 2.80 | 12.0% (SD of 20-session return across names, 16:00, 2021-25) | 20 bp | **~0.006** |
| HTF | top 10 of ~1,500 | 2.80 | 8.5% (10-session) | 20 bp | **~0.008** |
| Meta | top 10 of ~1,500 | 2.80 | 12.0% | 20 bp | **~0.006** |

How to read it:
- **This is the best case.** It assumes the score works as well in the top slice as on average. Stage 3's momentum score
  had an IC of +0.009 (above 0.006), yet its top-k replay lost money after costs. The score's top tail was partly a
  volatility/beta tilt ([[project_topk_null_control]]). So the working rule is: **IC of at least about twice the hurdle,
  AND the top-k replay beats the shuffled-label twin**.
- **SPY has by far the highest bar.** A score has to correlate about 0.05 with the next 40 minutes of the most-traded
  instrument in the world, at every minute. Where SPY intraday predictability is documented, it is concentrated in
  specific windows. The best-known case: the first half-hour return predicts the last half-hour return, with a
  predictive R² of 1.6%, a correlation of about 0.13
  ([Gao, Han, Li & Zhou 2018](https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:2:p:394-414)).
  So SPY's most likely route over the bar is to concentrate trades where predictability is known to exist, rather
  than scoring every minute equally (section 6, item 2).
- **Multi-ticker units clear their bar mostly through selectivity:** a high E[z] and a wide spread across names.
  That is why concentrating on a small top slice, and costs that match each name's liquidity (section 3), matter
  more there than in SPY.

## 2. Logic of each hypothesis

Each hypothesis should name four things: (1) the mechanism, meaning who is on the other side and why they accept a
worse price; (2) the observable prediction; (3) the control that would show no edge; (4) when it should fail.
All units already have (2) and (3): the label, the walk-forward folds, the twin and the arm rule. Most do not yet
have (1) or (4), and those two decide when to switch a module off.

**SPY day trader.**
- Label (a), "this bar is a swing low/high", is defined by the bars that follow. A random walk scores AUC 0.91 on it,
  above SPY's 0.78, so a high AUC on (a) does not show an edge. The unit already judges (a) only on its trading replay.
  That is the right call; keep it.
- Label (b), "this trade nets more than 2 bp in 40 minutes", is the real hypothesis.
- Mechanism candidates in the literature are flows that must trade regardless of price:
  - option dealers hedging gamma ([Baltussen, Da, Lammers & Martens 2021](https://doi.org/10.1016/j.jfineco.2021.04.029));
  - leveraged-ETF rebalancing into the close ([Cheng & Madhavan 2009](https://www.joim.com/the-dynamics-of-leveraged-and-inverse-exchange-traded-funds/)).
- **Fails when:** those flows are small, for example when dealers hold positive gamma or on quiet days.
- The SPY inputs include neither, nor the overnight gap. A tree can only approximate them from VIXY and price state.

**30m swing (long/short, 2 sessions).**
- At horizons of hours to days, the documented effects are:
  - short-term reversal, which is payment for providing liquidity and pays more when volatility is high
    ([Nagel 2012](https://doi.org/10.1093/rfs/hhs066));
  - a stock's return in a given half-hour continuing in the same half-hour on later days
    ([Heston, Korajczyk & Sadka 2010](https://doi.org/10.1111/j.1540-6261.2010.01573.x)).
- A swing-pivot label mixes reversal and continuation. Expect it to work better on volatile days than calm ones;
  check this by market-volatility bucket after the run.
- The short side assumes shorting is free and always possible. See section 3.

**Momentum (L2_20).**
- Classic momentum ranks on the 12-month return excluding the latest month
  ([Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)). **The momentum matrix has no
  return longer than about 4 weeks** (longest: `weekly_ret_4`; 52-week-high distance and the 200-day average are proxies).
- So this unit predicts the next 20 sessions from short-horizon state. That is closer to short-term continuation
  than to the momentum premium. Our own point-in-time long-horizon study found plain 12-month momentum on liquid
  names beats SPY ([[project_long_horizon_discount]]).
- Mechanisms:
  - slow diffusion of information that arrives gradually, the "frog in the pan" effect: momentum is strongest when
    past gains came in many small steps (Da, Gurun & Warachka 2014; summary:
    [Alpha Architect](https://alphaarchitect.com/2015/11/23/frog-in-the-pan-identifying-the-highest-quality-momentum-stocks/));
  - anchoring to the 52-week high ([George & Hwang 2004](https://doi.org/10.1111/j.1540-6261.2004.00695.x)), which is in the features.
- **Fails when** the market rebounds sharply after a bear market. These momentum crashes are partly forecastable from
  market state ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002)), and scaling momentum by its
  own realized volatility has historically improved its Sharpe
  ([Barroso & Santa-Clara 2015](https://doi.org/10.1016/j.jfineco.2014.11.010)).
- Our E-series found momentum de-risking worked backwards in 2017-2026. That sample holds about one crash episode,
  so on our data this is **Can't tell yet**, not a refutation.

**HTF (buy the dip to a 4H swing low).**
- Read literally, this is the opposite bet to momentum (a reversal). Logically it is a *conditional* claim: "inside an
  uptrend, a pullback is a better entry". That makes it an entry-timing rule for momentum names, not a standalone alpha.
- The test that matches the claim: among momentum's top quintile, do rows with a high HTF score earn more over
  10 sessions than rows with a low one? Meta's `signal_agreement` partly does this. Do it explicitly after the run;
  it needs no kit change, only the two out-of-fold files.

**Meta (stacker).**
- 32 of its 35 inputs are the same for every stock on a given day, while the label ranks stocks within that day.
  A day-level input therefore cannot rank anything by itself. It can only change which base score to trust,
  through interactions.
- There are ~1,700 decision days but only a handful of distinct market regimes (2020 crash, 2022 bear, 2023-24 AI
  rally). Learning "which regime trusts which score" from ~5-8 episodes overfits easily.
- Two recommendations:
  1. After the run, compare Meta's IC with momentum's own out-of-fold score on the same 16:00 rows, as already planned.
  2. If Meta is kept, replace the 28 day inputs with 3-4 state variables chosen in advance on theory: market
     volatility, the HYG/IEI credit z-score, breadth, and the macro-event flag.
- **The L1 "upside" label** (best price within 20 sessions) rewards path volatility that a fixed 20-session exit
  cannot capture. It also tends to pick lottery-like stocks, which on average do worse
  ([Bali, Cakici & Whitelaw 2011](https://doi.org/10.1016/j.jfineco.2010.08.014)). Judge L1 only with an exit rule
  that could capture its peak, such as a trailing stop, or drop it.

## 3. Execution realism

1. **Use our real fills to set costs.**
   - Every order now joins back to its decision (`decision_orders()`, [[project_decision_state_archive]]), and the
     12-14 paper audit matched 358 fills.
   - Measure realized slippage against the decision price for each module and each liquidity decile. Use that in
     place of the flat 2 / 10 / 20 bp.
   - The bottom of a 1,500-name universe, and fills on the opening bar, cost more than 20 bp round trip.
2. **Shares before options.** The models are trained on stock returns. An option round trip on our names costs
   ~35% of premium ([[project_rank_depth_findings]]), and options drove 76.6% of the Dec 9-14 paper loss
   ([daily report](../daily_live_reports/2026-12-09_to_2026-12-14.md)). A stock edge of a few tenths of a percent per
   trade cannot pay for that. Route model signals to shares, or to the most liquid options only, until an
   option-specific edge is shown.
3. **The short side is not free.**
   - Hard-to-borrow names carry fees or cannot be shorted at all.
   - After a 10% intraday drop, Rule 201 restricts short sales to above the national best bid for the rest of that
     day and all of the next ([SEC Release 34-61595](https://www.sec.gov/rules/final/2010/34-61595.pdf)).
   - The 30m short replay assumes neither. Before trusting a short-side result, flag replay trades that a borrow
     list or Rule 201 would have blocked.
4. **Open and close prints.** Meta decides at 16:00 and fills at the next open, which is the opening auction. The
   1h-bar open from IEX differs from the official SIP open by a median ~4 bp (measured today on AAPL/NVDA gaps).
   Small, but it is systematic and lands on every Meta trade.

## 4. Economic theory: why an edge would exist and last

- **Every edge has to be paid for by someone**
  ([Grossman & Stiglitz 1980](https://www.jstor.org/stable/1805228)). Durable edges come in three kinds, and each
  fails in its own way:
  - **(a) Risk premium:** momentum's crash risk, reversal as paid liquidity provision. Fails in the risk event itself.
  - **(b) Forced or constrained flows:** dealer hedging, leveraged-ETF rebalancing, index rebalances. Fails when the flow shrinks.
  - **(c) Slow diffusion of information:** frog in the pan, slow reaction to earnings, lead-lag between related firms.
    Fails when attention catches up.

  Label each module with its kind. The kind says which monitor to watch live.
- **Published effects shrink.** Anomaly returns are on average about 26% lower out of sample and about 58% lower
  after publication ([McLean & Pontiff 2016](https://doi.org/10.1111/jofi.12365)). Use papers for *mechanisms*, and
  treat their *magnitudes* as upper bounds.
- **Choosing the best of many variants inflates the winner.** This run trains 20 variants per unit set, each replayed
  at 2-4 cadences and several thresholds, so the best replay is optimistic by construction.
  - Raise the bar for a new factor ([Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)).
  - Report the deflated Sharpe ratio for the number of variants tried
    ([Bailey & López de Prado 2014](https://doi.org/10.3905/jpm.2014.40.5.094)).
- **XGBoost is the right tool, and it finds the usual drivers.** In large tests, trees and neural nets on stock
  returns get most of their accuracy from price trends (momentum, reversal), liquidity and volatility
  ([Gu, Kelly & Xiu 2020](https://doi.org/10.1093/rfs/hhaa009)). That matches our inputs, and supports adding the
  missing long-horizon trend (section 6, item 1) before more exotic data.

## 5. Proposed ship rule, to fix before the run (user decision)

Write the rule down now, so the results cannot shape it. Proposed: a variant may replace a live model only if, on its
**holdout folds** (never used for any choice):
1. its IC is at least **2 x its hurdle** (section 1) and above its twin's;
2. its replay's net daily Sharpe beats the twin's **and** a named baseline:
   - momentum / HTF / Meta: plain 12-1-month momentum, same universe, slots, hold and costs (computable from the
     bundle's `closes.parquet`);
   - SPY: flat (0);
3. it gains in at least 2/3 of the selection years;
4. the variant was chosen by the selection-window rule, and its deflated Sharpe is reported for the 20 variants tried.

## 6. What to add

### From our own research (proven pieces, not yet wired)

| Item | Evidence | Form |
|---|---|---|
| Earnings inside the hold, as a risk control for momentum | Passed as a risk control, not as a stock picker ([[project_earnings_gap_anatomy]]) | user picks the form: skip the entry / halve the size / exit before the report |
| Volatility-target the index exposure (not momentum entries) | E15, best of the E-series ([[project_regime_experiments_e1_e5]]) | book-level sizing rule |
| Cap the book's beta | Ex-ante betas explained the Oct-Nov selloff best (R² 0.58) ([[project_ai_correction_grouping]]) | risk control, not a ranking input |
| Market-shock pause + headline log | Iran days: volatility up 1.2-2x, direction mixed (README) | pause new SPY entries N minutes after a VIXY z-spike; log headlines to test forward |
| Pre-FOMC overnight drift | Drift was all overnight; morning entries add nothing ([[project_fomc_reaction_study]]) | already shadow-logged; keep |

### New ideas, ranked by value per unit of effort (all **Optional / Outside Roadmap**)

1. **Long-horizon trend inputs for momentum and Meta, and the 12-1 baseline.**
   - Add the 6- and 12-month returns excluding the latest month, plus a frog-in-the-pan "information discreteness"
     score: sign of the past return times (share of down days minus share of up days).
   - Uses daily closes we already have. Needs a 1h matrix rebuild (momentum-htf-1h@3, a few hours) and a new export.
     Run it as its own with/without arm, like the context block.
   - The cheapest and best-supported addition: it is the defining momentum signal, and the unit currently lacks it.
2. **SPY "market intraday momentum" test.**
   - Hypothesis: the first 30 minutes' return plus the overnight gap predicts the last 30 minutes, more strongly on
     volatile days.
   - Test it on its own (Gao et al. 2018). Then condition on dealer gamma sign from the OPRA history (Baltussen et al. 2021).
   - SIP minute bars from 2016 give ~2,500 sessions, so the test is well sized. Pre-register it like the level study.
3. **Same-half-hour pattern for 30m.**
   - The stock's average return in this same 30-minute slot over the last 20/40 sessions (Heston et al. 2010).
   - Causal, cheap, one column in `build_features`.
4. **Leveraged-ETF close pressure for SPY's last hour.**
   - Expected rebalancing ≈ leveraged-ETF assets x leverage x (leverage − 1) x the day's return so far
     (Cheng & Madhavan 2009).
   - Needs daily share counts of the leveraged index ETFs. Check the data source first.
5. **Industry lead-lag**: large firms' returns lead smaller firms in the same industry. **Blocked**: we have no
   point-in-time sector map yet ([[project_momentum_sector_feature_empty]]); SEC SIC codes would be the free route.
6. **Option-implied stock signals** (the call/put implied-volatility spread from mids, skew): collect only for now.
   The nightly Schwab IV capture has to run about two years before it can be trained on
   ([[project_schwab_iv_per_strike]]).

## Sources

- Grinold, R. C. (1989). The Fundamental Law of Active Management. *Journal of Portfolio Management* 15(3), 30-37. https://doi.org/10.3905/jpm.1989.409211
- Gao, L., Han, Y., Li, S. Z., Zhou, G. (2018). Market intraday momentum. *Journal of Financial Economics* 129(2), 394-414. https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:2:p:394-414
- Baltussen, G., Da, Z., Lammers, S., Martens, M. (2021). Hedging demand and market intraday momentum. *Journal of Financial Economics* 142(1), 377-403. https://doi.org/10.1016/j.jfineco.2021.04.029
- Cheng, M., Madhavan, A. (2009). The Dynamics of Leveraged and Inverse Exchange-Traded Funds. *Journal of Investment Management* 7(4), 43-62. https://www.joim.com/the-dynamics-of-leveraged-and-inverse-exchange-traded-funds/ (no DOI found)
- Nagel, S. (2012). Evaporating Liquidity. *Review of Financial Studies* 25(7), 2005-2039. https://doi.org/10.1093/rfs/hhs066
- Heston, S. L., Korajczyk, R. A., Sadka, R. (2010). Intraday Patterns in the Cross-section of Stock Returns. *Journal of Finance* 65(4), 1369-1407. https://doi.org/10.1111/j.1540-6261.2010.01573.x
- Jegadeesh, N., Titman, S. (1993). Returns to Buying Winners and Selling Losers. *Journal of Finance* 48(1), 65-91. https://doi.org/10.1111/j.1540-6261.1993.tb04702.x
- Da, Z., Gurun, U. G., Warachka, M. (2014). Frog in the Pan: Continuous Information and Momentum. *Review of Financial Studies* 27(7). DOI not verified this session; summary used: https://alphaarchitect.com/2015/11/23/frog-in-the-pan-identifying-the-highest-quality-momentum-stocks/
- George, T. J., Hwang, C.-Y. (2004). The 52-Week High and Momentum Investing. *Journal of Finance* 59(5), 2145-2176. https://doi.org/10.1111/j.1540-6261.2004.00695.x
- Daniel, K., Moskowitz, T. J. (2016). Momentum crashes. *Journal of Financial Economics* 122(2), 221-247. https://doi.org/10.1016/j.jfineco.2015.12.002
- Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1), 111-120. https://doi.org/10.1016/j.jfineco.2014.11.010
- Bali, T. G., Cakici, N., Whitelaw, R. F. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. *Journal of Financial Economics* 99(2), 427-446. https://doi.org/10.1016/j.jfineco.2010.08.014
- Grossman, S. J., Stiglitz, J. E. (1980). On the Impossibility of Informationally Efficient Markets. *American Economic Review* 70(3), 393-408. https://www.jstor.org/stable/1805228
- McLean, R. D., Pontiff, J. (2016). Does Academic Research Destroy Stock Return Predictability? *Journal of Finance* 71(1), 5-32. https://doi.org/10.1111/jofi.12365
- Harvey, C. R., Liu, Y., Zhu, H. (2016). ... and the Cross-Section of Expected Returns. *Review of Financial Studies* 29(1), 5-68. https://doi.org/10.1093/rfs/hhv059
- Bailey, D. H., López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5), 94-107. https://doi.org/10.3905/jpm.2014.40.5.094
- Gu, S., Kelly, B., Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies* 33(5), 2223-2273. https://doi.org/10.1093/rfs/hhaa009
- U.S. Securities and Exchange Commission (2010). Amendments to Regulation SHO (Rule 201), Release No. 34-61595. https://www.sec.gov/rules/final/2010/34-61595.pdf (release number from memory; not re-checked this session)
- Data: Alpaca SIP minute bars (SPY, `Data/research/minute_bars_sip_split`), the momentum 1h-clock matrix (`strategies/momentum_expansion/data/training_export_1h_clock`), the 30m retrain bundle; all numbers in section 1 measured 2026-12-14.
