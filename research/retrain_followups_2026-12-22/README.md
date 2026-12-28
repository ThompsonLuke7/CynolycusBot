# Retrain follow-ups (2026-12-22): why the old models looked better, and the next experiments

Written for the owner. This follows [the retrain review](../retrain_review_2026-12-21/README.md). All rules and pass
bars were fixed in [00_preregistration.md](00_preregistration.md) before anything ran. No sealed data was read:
- momentum, HTF and Meta: nothing from 2026-05-15 on;
- SPY and the 30m swing: nothing from 2026-10-01 on.

## Bottom line

1. **The old models were not better; they were measured with a ruler that rewarded volatility.**
   - The live momentum model's headline (IC 0.159 on its own target) reproduces exactly, but a one-line rule, "rank by
     ATR %", scores 0.130 on the same rows and the same target.
   - On the plain forward return the model and the ATR rule are equal (0.075 vs 0.072).
   - The live HTF model doesn't even predict its own target in its test window (IC −0.020).
   - The new pipeline measures something harder and tradable, so its numbers are smaller. They are the first honest
     ones.
2. **One-line rules beat every trained model we have.** Two price rules rank next month's vol-neutral return better
   than the momentum and Meta models in 2019-2025:
   - "how close is the price to its 52-week high": IC +0.026, positive in 6 of 7 years;
   - plain 12-1 momentum: IC +0.024.
   - The models carry **no** information beyond 12-1 in 2019-2023 (E1).
3. **Every follow-up failed its pre-set bar:**
   - momentum/Meta beyond 12-1 (E1);
   - HTF as timing inside the leaders (E2): positive in all 6 selection years, then failed in the holdout;
   - SPY intraday momentum (E3);
   - 30m seasonality (E4a): a real effect, but 4-15x too small for the cost;
   - 30m reversal in volatile markets (E4b): too few days to tell.

## E0: the same old models, measured with the old and the new ruler

Rows: the live models scored on their own matrices from 2025-07-01 (their own test window): 407,698 momentum rows
over 438 decisions, 193,736 HTF rows over 421 decisions. Script: [e0_old_yardstick.py](e0_old_yardstick.py).

| | Pooled Spearman vs own target (old headline style) | IC vs own target, per decision | IC vs plain forward close return | Precision@10 on "strong setup" (base rate) |
|---|---|---|---|---|
| **momentum** live model | **0.159** | 0.158 (0.117..0.196) | 0.075 (0.016..0.133) | 0.51 (0.11) |
| momentum: "rank by ATR %" | 0.130 | 0.130 (0.089..0.171) | 0.072 (0.015..0.131) | 0.43 (0.11) |
| **HTF** live model | 0.010 | −0.020 (−0.036..−0.005) | 0.099 (0.044..0.152) | 0.61 (0.25) |
| HTF: "rank by ATR %" | −0.079 | −0.066 | 0.087 (0.033..0.140) | 0.57 (0.25) |

What this shows:
- **The old targets rewarded volatility.** "Strong setup" meant the price touched +20% (momentum) or +15% (HTF) at
  any point in the window. Volatile names do that more often whichever way they end, so ranking by volatility
  "predicts" it.
- **Most of the old models' measured skill is that volatility tilt.** Almost all of the old momentum headline is
  available from one column.
- **The raw-return IC is also volatility.** It is positive for model and ATR rule alike because high-volatility
  names rallied from 2025-07 to 2026-05. A high-volatility bet looks like skill when volatile names rise and loses
  when they fall.
  - That fits the paper account: by the 2026-11-03 post-mortem it had fallen from $1.0M to $373k, with negative edge
    in every module.
  - The Oct-Nov selloff was explained best by ex-ante beta.
- **The new labels remove this free credit.** They are vol-neutral (ranked within volatility deciles, excess over
  SPY), scored within each decision time, and compared with a shuffled-label twin and with plain 12-1.

## E1: does the momentum / Meta model know anything beyond plain momentum? **Doesn't work**

Rows: the 16:00 ET decisions where entry is allowed, the same rows as the review's replay. 96% of rows have the 1-year
history the baselines need. Script: [e1_e2_beyond_momentum.py](e1_e2_beyond_momentum.py). IC is against the
vol-neutral 20-session label; 95% week-block CIs.

| Score | Selection IC 2019-07..2025-06 | Years > 0 | Holdout IC 2025-07..2026-05 |
|---|---|---|---|
| momentum model | −0.006 (−0.014..+0.001) | 2 of 7 | +0.044 (+0.020..+0.070) |
| shuffled-label twin | −0.006 | 4 of 7 | −0.009 |
| **52-week-high proximity** | **+0.026 (+0.012..+0.040)** | **6 of 7** | +0.077 (+0.028..+0.117) |
| plain 12-1 momentum | +0.024 (+0.006..+0.041) | 5 of 7 | +0.089 (+0.052..+0.127) |
| frog-in-the-pan composite | +0.019 (+0.004..+0.034) | 5 of 7 | +0.100 (+0.058..+0.153) |
| 6-1 momentum | +0.005 (−0.010..+0.021) | 3 of 7 | +0.104 (+0.069..+0.144) |
| smooth path only (−ID) | +0.009 (−0.001..+0.019) | 3 of 7 | +0.079 (+0.040..+0.131) |

- **E1b, the model's information beyond 12-1:**
  - momentum: −0.007 (−0.014..0.000) in selection, +0.038 in holdout;
  - Meta: −0.015 (−0.021..−0.008), negative in every selection year;
  - both fail.
- **E1c, blending the model with 12-1:**
  - momentum: −5 bp/day in selection, +25 (−3..+53) in holdout;
  - Meta: +3 then −5;
  - both fail.
- The **named incumbent** for the next momentum retrain is 52-week-high proximity (highest selection IC, the most
  stable; [George & Hwang 2004](https://doi.org/10.1111/j.1540-6261.2004.00695.x)), with 12-1 a near-tie
  ([Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)).
  - The frog-in-the-pan path measure ([Da, Gurun & Warachka 2014](https://doi.org/10.1093/rfs/hhu003)) adds nothing
    over 12-1 here.
  - A 52-week-high replay needs a tie-break (many names sit exactly at their high), so no P&L is given for it.

## E2: HTF as entry timing inside momentum's top quintile. **Doesn't work**

- **Inside the top 20% by 12-1:**
  - HTF score IC +0.010 (+0.003..+0.017) in selection, positive in **all 6** selection years; the twin got +0.002.
  - Then −0.009 (−0.025..+0.009) in the holdout.
- **Replay vs top-10 by 12-1:** +7 bp/day in selection, −29 (−75..+17) in holdout.
- **What it means:** a small, steady timing effect in 2019-2024 that stopped in 2025-26. The HTF ranker shows the
  same pattern (positive every year until 2026). It fails the pre-set rule.
- **Can't tell yet** whether 2025-26 is a break or noise. The holdout CI is ±0.017 around an effect of 0.010, so
  about 3x the holdout data would settle it.

## E3: SPY market intraday momentum. **Doesn't work**

The rule ([Gao, Han, Li & Zhou 2018](https://doi.org/10.1016/j.jfineco.2018.05.009)): at 15:30 take the side of the
first half-hour's return (previous close to 10:00), exit at 15:59, 2 bp cost. It was run on 2,497 sessions in
2016-2025 and 186 in 2026. Script: [e3_spy_intraday_momentum.py](e3_spy_intraday_momentum.py).

| Rule | Selection net bp/trade | Holdout net | Smallest gross effect detectable (selection) |
|---|---|---|---|
| V1 side = first half-hour | −2.3 (−3.7..−0.8) | −1.5 (−4.0..+1.1) | 1.8 bp |
| V2 only when 14:59-15:29 agrees | −1.5 (−3.7..+0.8) | −1.8 (−4.7..+1.4) | 2.7 bp |
| always long the last half-hour (reference) | −2.5 | −1.9 | 1.8 bp |

The gross edge is about −0.3 bp (the paper's sample is 1993-2013). It was positive only in 2020.

## E4: 30m swing hypotheses. **Doesn't work**

Data: 1,152 names, 1,432 sessions 2021-01..2026-09; 10 half-days dropped. The universe holds names alive when the
store was built, which flatters returns. Script: [e4_30m_hypotheses.py](e4_30m_hypotheses.py).

- **E4a, same half-hour seasonality**
  ([Heston, Korajczyk & Sadka 2010](https://doi.org/10.1111/j.1540-6261.2010.01573.x)): buy each half-hour's
  top-decile stocks by their average return in that same half-hour over the last 20 sessions.
  - The effect is **real**: +0.65 bp gross (+0.34..+0.97) over 14,688 half-hours in selection, and +2.4 bp
    (+1.0..+3.8) in 2026.
  - It is 4-15x smaller than our 10 bp cost. It is a predictive signal, not a tradable edge.
- **E4b, short-term reversal when the market is volatile** ([Nagel 2012](https://doi.org/10.1093/rfs/hhs066)): buy
  the 5-session biggest losers, hold 2 sessions, in the top SPY-volatility tercile.
  - Selection: +6.6 bp gross (−14..+28) on 408 days. Holdout: −25 bp on only 29 high-volatility days.
  - **Can't tell yet** whether a reversal exists. This sample detects only effects of 27 bp or more; an effect the
    size of the selection estimate would need about 17x the data.
  - It fails the pre-set rule.

## Why more and better data did not give better models

1. **The old numbers measured volatility, not edge (E0).** Better data cannot beat a number that was mostly free
   credit.
2. **The old pipelines had leaks, which raise backtests and hurt live trading:**
   - the 30m gap feature saw the session's final close on 36% of rows, and it was the #3 feature of both live 30m
     rankers;
   - Meta's earnings counts used the realized schedule;
   - HTF's evaluation kept only rows inside swings confirmed by future bars;
   - SPY had a same-day options leak, and its pivot label scores 0.91 AUC even on a random walk.

   Each fix lowered the backtest and raised its honesty.
3. **Survivors.** The old matrices held only the ~1,080 names alive in mid-2026. The new universe has 5,110
   point-in-time securities, including the ones that died. Survivors average +2.03% per 20 sessions vs +1.27% for
   everyone.
4. **More years means more regimes, and momentum-style signals flip sign by regime.** The model's IC was negative in
   2019 and 2021-23 and positive in 2020 and 2024-26. A short sample from a good regime looks great; a long honest
   sample averages it out. More data shrank the estimate toward its true size; it did not make the model worse.
5. **Better data removes fake predictability; it cannot add predictability that isn't there.**
   - Early stopping kept only 12-164 trees for momentum and 1-77 for Meta: past that, the model was fitting noise.
   - Price and volume features are the most arbitraged information in liquid US stocks, and the simplest summaries
     of them (12-1, 52-week high) already capture what the trees find.
6. **The bar is higher.** Old models were compared with nothing; new ones must beat a shuffled-label twin, costs, and
   plain 12-1. A model that "beats random" by copying momentum used to count as skill. Now it counts as 12-1.

## Next (roadmap: retraining plan)

- **Momentum/Meta.** The pre-registered next variant is a Colab retrain on the 20-session label's residual after
  12-1, with 52-week-high proximity, 12-1 and 6-1 added as features. It is judged on beating 52-week-high proximity
  and 12-1 (IC and replay).
  - Cost: a matrix rebuild (~25M rows; overnight, not beside the live server in market hours) plus a ~6 h Colab run.
  - It needs your go-ahead.
  - Alternative: adopt the plain rule as the momentum module's baseline and run it in paper/shadow. The
    long-horizon (Roth) study already found top-liquid plain momentum beats SPY while ML and overlays failed.
- **HTF.** Shadow-log the timing signal inside the leaders forward (no trading), to see whether 2025-26 was a break.
- **SPY / 30m.** The pre-registered next steps are order-flow-signed (tick-rule) last-half-hour pressure for SPY, and
  the 30m unit as a range/volatility forecaster for sizing or options rather than a direction picker.

## Sources

- T. J. George & C.-Y. Hwang, "The 52-Week High and Momentum Investing," *Journal of Finance* 59(5): 2145-2176 (2004),
  DOI [10.1111/j.1540-6261.2004.00695.x](https://doi.org/10.1111/j.1540-6261.2004.00695.x).
- N. Jegadeesh & S. Titman, "Returns to Buying Winners and Selling Losers: Implications for Stock Market
  Efficiency," *Journal of Finance* 48(1): 65-91 (1993),
  DOI [10.1111/j.1540-6261.1993.tb04702.x](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x).
- Z. Da, U. G. Gurun & M. Warachka, "Frog in the Pan: Continuous Information and Momentum," *Review of Financial
  Studies* 27(7): 2171-2218 (2014), DOI [10.1093/rfs/hhu003](https://doi.org/10.1093/rfs/hhu003).
- L. Gao, Y. Han, S. Z. Li & G. Zhou, "Market intraday momentum," *Journal of Financial Economics* 129(2): 394-414
  (2018), DOI [10.1016/j.jfineco.2018.05.009](https://doi.org/10.1016/j.jfineco.2018.05.009).
- S. L. Heston, R. A. Korajczyk & R. Sadka, "Intraday Patterns in the Cross-section of Stock Returns," *Journal of
  Finance* 65(4): 1369-1407 (2010),
  DOI [10.1111/j.1540-6261.2010.01573.x](https://doi.org/10.1111/j.1540-6261.2010.01573.x).
- S. Nagel, "Evaporating Liquidity," *Review of Financial Studies* 25(7): 2005-2039 (2012),
  DOI [10.1093/rfs/hhs066](https://doi.org/10.1093/rfs/hhs066).
- DOIs above were written from memory and not re-fetched in this session (flagged).
- Data, all local:
  - retrain OOF results `Data/research/retrain_results/{momentum_htf_1h,meta_ranker}/2026122*`;
  - the bundle's daily closes `strategies/momentum_expansion/data/training_export_1h_clock/closes.parquet`;
  - the live models' matrices and boosters (E0);
  - SPY SIP 1-minute bars `Data/research/minute_bars_sip_split/SPY`;
  - 30m SIP bars `Data/research/bars_30m_sip_split`.
  - The price stores come from Alpaca's [historical stock bars](https://docs.alpaca.markets/us/reference/stockbars)
    (undated documentation).
