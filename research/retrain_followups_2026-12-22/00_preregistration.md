# Retrain follow-ups: pre-registration (written 2026-12-22 10:05 ET, before any of these were run)

Follow-ups to [the retrain review](../retrain_review_2026-12-21/README.md), section 7. Each rule below is fixed now;
results go in [README.md](README.md) with **Works / Doesn't work / Can't tell yet**, plus a minimum detectable
effect for any null.

Sealed data is never read:
- 30m and SPY: 2026-10-01 and later.
- Momentum, HTF and Meta: decision times 2026-05-15 and later.

| Unit | Selection window | Holdout |
|---|---|---|
| Momentum / HTF / Meta | 2019-07-01..2025-06-30 (Meta from 2020-07-01) | 2025-07-01..2026-05-14 |
| SPY | 2016-01-04..2025-12-31 | 2026-01-02..2026-09-30 |
| 30m | 2021-01-04..2025-12-31 | 2026-01-02..2026-09-30 |

The holdouts were already used once, in the retrain review. They can still reject a rule, but a pass needs the
selection window too.

Shared definitions:
- **IC:** Spearman correlation within each decision time.
- **CI:** 95%, week-block bootstrap (2,000 draws).
- **Cost:** 20 bp round trip for daily-horizon equity, 10 bp for 30m, 2 bp for SPY.
- **MDE:** 2.8 x standard error (80% power, two-sided 5%).

## E0: why the old models looked better (descriptive; no pass/fail)

The live momentum and HTF models are scored on their own matrices, on their own test window (decision times from
2025-07-01; old 4H bars), with five yardsticks:

1. pooled Spearman against their own training target (the style of the old headline numbers)
2. per-decision IC against the same target
3. per-decision IC against the plain forward close return
4. the same two measures for a one-line volatility rule (`atr_pct_14`) instead of the model
5. precision@10 against their own "strong setup" flag: momentum `fwd_max_return >= 0.20`, HTF
   `fwd_best_high_return >= 0.15`, for the model and for top-10 by `atr_pct_14`

## E1: does the momentum / Meta model know anything beyond plain momentum?

**Rows:** momentum_L2_20 and meta_L2_20 OOF rows at the 16:00 ET decisions with `can_enter`.

**Baselines** come from the bundle's daily closes, all shifted so only prior sessions are used, the same as
`01_scorecard.momentum_12_1`:
- `mom_12_1` = close[t−22] / close[t−253] − 1
- `mom_6_1` = close[t−22] / close[t−127] − 1
- `hi52` = close[t−1] / max(close[t−252..t−1])
- `fip_id` = sign(mom_12_1) x (share of down days − share of up days) over days t−253..t−22
  (Da, Gurun & Warachka 2014; lower = smoother path)
- `frog` = mean within-decision rank of mom_12_1 and of −fip_id

**Tests:**
- **E1a (descriptive):** IC against the report label of each baseline, by window and year. The baseline with the
  highest selection IC becomes the named incumbent for the next momentum retrain.
- **E1b, model beyond 12-1.** Within each decision, regress rank(score) on rank(mom_12_1) and take the residual;
  IC(residual, label).
  - **Works** if the residual IC is > 0 with CI > 0 in selection AND in holdout, and > 0 in at least 2/3 of
    selection years.
- **E1c, blend.** blend = mean within-decision rank of (score, mom_12_1). Top-10 replay at 20 bp, marked daily, vs
  the mom_12_1 top-10.
  - **Works** if the daily gap is > 0 in selection AND holdout with holdout CI > 0.
  - If both are > 0 but the holdout CI spans 0: **Can't tell yet**.
  - Otherwise: **Doesn't work**.

## E2: HTF as entry timing inside momentum's top quintile

**Rows:** htf_PIV OOF at 16:00 ET with `can_enter`; the subset is the top 20% by mom_12_1 at each decision
(decisions with at least 25 names in the subset).

- **E2a:** IC(HTF score, L2_10) within the subset, vs the twin's IC within the subset.
  - **Works** if the model IC CI > 0 in selection AND holdout and the model beats the twin in both.
- **E2b:** top-10 within the subset by HTF score vs top-10 by mom_12_1 (fret_10 / exit_ts_10, 20 bp).
  - Supporting only: the daily gap must be > 0 in both windows for E2 to count as Works.

## E3: SPY market intraday momentum (Gao, Han, Li & Zhou 2018)

**Data:** SPY SIP 1-minute bars, regular sessions only (half-days excluded: no 15:59 bar). Prices and returns:
- prev close = previous session's 15:59 bar close
- r1 = close(09:59 bar) / prev close − 1
- r11 = close(15:29) / close(14:59) − 1
- trade = enter at close(15:29), exit at close(15:59), 2 bp round trip

**Rules (two fixed):**
- **V1:** side = sign(r1).
- **V2:** trade only when sign(r1) = sign(r11); side = that sign.

**Works** if mean net bp/trade is > 0 with CI > 0 in selection AND mean net > 0 in holdout. Also reported: hit
rate, by year, and the predictive-regression slope.

## E4: 30m swing hypotheses (cross-section of the 1,155-name 30m SIP store; survivor-shaped, flagged)

**E4a, same-half-hour seasonality (Heston, Korajczyk & Sadka 2010).**
- Slots: the bars starting 10:00..15:30 ET (the 09:30 bar is excluded: it carries the overnight gap).
- Return r = close / previous bar close − 1.
- Signal for stock i, slot h, day d = mean r_i(h) over days d−1..d−20 (at least 15 present).
- Each slot, go long the top decile; outcome = r minus the slot's cross-sectional mean.
- **Works** if the top-decile mean excess minus 10 bp is > 0 with CI > 0 in selection AND > 0 in holdout. The gross
  excess and the MDE are reported either way.

**E4b, short-term reversal by market-volatility state (Nagel 2012).**
- Signal on day d's close: the 5-session return (bottom decile = biggest losers).
- Enter at day d+1's 09:30 open, exit at day d+2's close. Outcome = that return minus the cross-sectional mean of the
  same return.
- State: SPY 20-session realized volatility at day d. Tercile cut-offs are fixed on the selection window and applied
  unchanged to the holdout.
- **Works** if the high-volatility tercile's mean excess minus 10 bp is > 0 with CI > 0 in selection AND > 0 in
  holdout.

## Next variants already named (so a null still has a next step)

- E1 fails: train the next momentum unit on the L2_20 residual after mom_12_1, instead of on L2_20 (Colab).
- E2 fails: HTF's 10-session label is retired as a ranker; next is a pre-registered event rule (pivot breakout inside
  the momentum leaders) rather than ML.
- E3 fails: SPY intraday rules on price alone are exhausted here; next is order-flow-signed (tick-rule) last-half-hour
  pressure from the Schwab/Alpaca tick store, pre-registered.
- E4 fails: 30m price-pattern hypotheses are exhausted at a 10 bp cost; next is the 30m unit as a volatility/range
  forecaster for option or sizing use (see the 4H vol-forecaster note), not a direction picker.
