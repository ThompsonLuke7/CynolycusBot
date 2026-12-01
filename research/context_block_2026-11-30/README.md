# Context block `context-block@1`: built and validated (2026-12-01)

Written for the project owner and future agents. The block is a set of candidate inputs for every module's
retrain: stock, sector and market state. It is tested as arm X in each retrain
(`research/retraining_plan_2026-11-30.md`, "Context block arm X"). Nothing trades on it.

## What was built

- **Code:** `signals/group_state/feature_block.py`; tests in `signals/group_state/tests/test_feature_block.py`.
- **Command:** `PYTHONPATH=. .venv/bin/python -m signals.group_state.feature_block --start 2019-06-01`
  (about 9 minutes, 7.2 GB peak).
- **Output:** `Data/research/context_block/context_block_v1_{stock,market,manifest}.*`
  - 8,908,370 stock rows (security × session); 1,839 market rows.
  - Sessions 2019-06-03 to 2026-09-24, from the PIT research bars (delisted names included).
  - No (symbol, session) collisions from reused tickers.
- **Features:** 17 stock and sector columns plus 4 market columns, all prefixed `ctx_`. The plan lists them.
- **Joins:** `join_stock_block` / `join_market_block` give a decision at time T the latest row stamped
  available at or before T. Rows are stamped 20:00 ET on their session, so a decision during session t sees
  session t-1. Rows more than 5 days old are not joined.

## Validation (`01_validate_block.py`, `out/01_validate_results.json`)

### Coverage on each module's own rows (decision at 10:00 ET on each row's date)

| Module (training window) | Rows | Has a block row | Stock features | Sector features | Regime votes |
|---|---|---|---|---|---|
| 30m swing (2021-02..2026-05) | 1,348,911 | 97.0% | 95-97% | 90-92% | 88% |
| Meta (2022-11..2026-05) | 796,425 | 99.6% | 98-99.6% | 93-94% | 100% |
| Momentum/HTF Stage 2 (2020-01..2026-05), all PIT rows | – | – | 92-97% | 88-89% | 72% |
| SPY day trader (2022-04..2026-03), market only | – | – | – | – | 100% (sector shares 99%) |

What the gaps are:
- **The 3% of 30m rows with no block row** are 26 ETFs (SPY, QQQ, sector ETFs, GLD and others) plus 5
  stocks. The stock table covers stocks only, so ETFs get only the market scale.
- **Sector features** are missing where the name's sector had fewer than 20 confident, liquid members that
  month, or too few members trading in the window.
- **Regime votes** start in mid-2021 because the regime table starts on 2020-07-27 and needs warm-up. Stage
  2 rows before then have none.

### Leak screen

Each stock feature's daily rank correlation with a stock's open→close return:
- **As modules will see it:** row t against session t+1's return.
- **Deliberately leaky control:** row t against session t's own return.

| Feature | As joined | Leaky control |
|---|---|---|
| trend vs SPY (50-session) | +0.022 | +0.194 |
| 20-session slope vs SPY | +0.016 | +0.180 |
| above its 20-session average | +0.011 | +0.232 |
| capture asymmetry | −0.014 | −0.167 |
| number of flags | −0.016 | −0.177 |
| trend vs its sector ETF | +0.021 | +0.187 |
| sector features (6) | −0.004..+0.002 | −0.029..+0.047 |
| market breadth (time series vs SPY) | −0.044 | +0.202 |
| regime votes (time series vs SPY) | +0.027 | −0.089 |

**Result: no leak.** Every joined value is 8-20 times smaller than its leaky control. The remaining ±0.02 is
the kind of small next-day effect a real feature can carry. Whether it helps a module is what arm X tests.

### Distributions

Values look sane, with one exception: the stock capture asymmetry has heavy tails (1st-99th percentile −11.7
to +10.2), because it is a ratio of small sums. Trees handle that; a linear model would need it clipped.

## Two bugs found and fixed on the way (both in shared code)

1. **`stock_components` invented history.**
   - Sessions before a listing, or without a bar, counted as flat zero-return days. The first build had 0%
     missing values for the 50-session trend; a stock listed the day before had a full trend, and capture
     ratios reached −195.
   - Fixed in `signals/group_state/state.py`: a window component needs returns on ≥ 90% of its sessions
     and, for the slopes, a bar at the window's start. The rebuild has about 3% missing, as expected.
   - The pre-registered H4 result is unchanged after a rerun (`research/group_state_2026-11-30/06_*`),
     because those names were already UNKNOWN.
   - The block also masks sector windows where fewer than 20 members traded on more than 10% of days.
2. **The shadow log's liquid list kept dead names.**
   - EA (last bar 08-04) and PSTG (last bar 04-16) were still "liquid" in November.
   - Fixed in `signals/group_state/shadow_log.py`: the last bar must fall within 10 days of the month start.
   - The 11-30 `stock_state_log` rows were written before the fix and stay (append-only). See the PREREG
     deviation log.

## Limits and next steps

- **Research only.** The block is built from the PIT research bars, which end 2026-09-24. A module that
  adopts it needs:
  - a nightly build from the live 1d cache;
  - a parity check of the live build against this one over overlapping months.
  Neither is built yet. Building them is only worth it if arm X wins somewhere.
- **The sector assignment is "trades like"**, not GICS. 66% of assignments beat the runner-up by less than
  0.05, so the margin is included as a feature.
- **Next:** each module's exporter joins the block as arm X when its matrix is rebuilt. 30m goes first: it
  is the only retrain without an open decision.
