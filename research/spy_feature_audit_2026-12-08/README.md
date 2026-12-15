# SPY features: which ones peek at the future, and which ones depend on where the data starts?

2026-12-08/09. Scope: the SPY daytrader's tree features, both the **retrain grid**
(`spy-minute-grid@1`, used by `spy.py`) and the **live agent's** tree frame
(`build_tree_feature_frame_from_1m` / `IncrementalTreeFrame`, feeding the live setup models
`competition_20260619` and `swing_support_single`). No model was trained or scored for P&L.
Labels: this is a data-integrity audit, no in-sample/out-of-sample results.

## The question

> make sure there are no leakage indicators or indicators that depend on a certain range ...
> for vhm ... should we just make every window the same? ... indicators that change based on
> data window are fine as long as they are all scaled the same way for the training vs live

## Short answer

- **Look-ahead leak: yes, one family.** `ICS_26` (Ichimoku's lagging line) is pandas-ta's
  `close.shift(-25)`: each bar holds the close 25 bars later. After the higher-timeframe
  one-bar shift, a row sees the close 24 bars of that timeframe ahead: about 2 sessions on 30m,
  3½ on 1h, 12 on 4h, 24 on 1d. It is in the retrain grid on all four and in both live models'
  training data. Live always sees NaN there, because the future isn't there yet. The retrain's
  leak screen did not catch it. **Fixed for the retrain (excluded in spy.py@4).** The live
  models' trees put 0.05-0.25% of their split gain on it.
  - Why the screen missed it: the screen correlates each feature's raw value with the
    rest-of-day return. As a raw price level, `ICS_26__30m` shows rho −0.01 (10:00/12:00 rows,
    @3 bundle phase 0). Measured against the current close (ICS/close − 1) it is **+0.43**
    (1h +0.28, 4h +0.14), and a tree can learn that comparison from two splits. So the screen
    can't see a leak hidden in a price level.
- **Whole-series scale: yes, `VHM_610`.** It divides by one number computed from the whole
  series, so its scale depends on the data window. **Excluded in spy.py@4.** See "VHM and
  'make every window the same'" below for why freezing that number would also work, but isn't
  worth it.
- **4-hour bars that depend on where the data starts: yes, and this one was hurting live today.**
  pandas cuts 4h bins from midnight of the data's first day. The live models were trained on
  bins cut from a winter-time midnight (08:00/12:00 ET in winter). Live cut its bins from its
  buffer's first day, which in December falls in summer time, so it used 07:00/11:00/15:00.
  That changed about 290 4h features, including its clock features (`minutes_from_open__4h`,
  `sin_time__4h`). Daily bars are unaffected: pandas cuts daily bins at local midnight
  whatever the origin. **Fixed in live and pinned in the grid (grid values unchanged).**
  Effect on live probabilities: see "4h bins" below.
- **Running totals** (OBV, AD, PVT, NVI and their averages): depend on the start, by 6-25 sd.
  The spy.py@3 retrain already excluded them, and the live cache carries their level on from
  its first build. PVI was on that list but doesn't actually depend on the start:
  pandas-ta starts it at 100 and, through a kernel bug (`result[i - i]`), it never accumulates.
  It stays excluded as a broken duplicate of a one-bar return.
- **History longer than live has: 19 more features**, all slow recursions on daily bars plus
  two on 4h. They come out right with 600 sessions of history but not with the ~128 sessions
  in the live buffer: `VIDYA_14__1d` off by 3.1 sd, `REFLEX__1d` by 0.95 sd, and the eight
  `vmd_r_*__1d` features are blank with only 128 daily bars. **Excluded in spy.py@4.**
- **Everything else (1,493 kept features): clean.** No other feature uses a future bar. Built
  from 128 sessions instead of 2020, each is within 0.0055 sd of the training value; 1,459 are
  exact. The flagged features all start at 0.010 sd, so the 0.01 cut-off falls in a clear gap.

## What was checked

`audit.py` runs the grid's own feature code (`minute_grid.build_phase` phase 0: 10-minute base
features, liquidity zones, 30m/1h/4h/1d shifted one bar) on the IEX minutes the grid was built
from (`Data/research/minute_bars_iex_split`, 1,594 sessions 2020-07-27..2026-11-30), for all
1,562 grid features, two ways:

- **A. Future bars.** Build on data that stops at the end of bar *t* (what live sees) and on data
  that runs past *t*. A causal feature gives the same value at *t* both times. Ten bars across
  the last 15 sessions, from 09:30 to 15:50 (a half-day uses its last bar), on 150 sessions of
  history.
- **B. Where the data starts.** Build on histories that all end 2026-11-30 but start 2020-07-27
  (as training saw them), 600, 250 and 128 sessions back (128 is about the live 50,000-minute
  buffer). Compare the last two sessions' rows.

Differences are in units of each feature's standard deviation. "Material" means at least
0.01 sd, enough to move a tree split.

| verdict | features | which | retrain @4 |
|---|---|---|---|
| uses future bars | 7 | `ICS_26` 30m/1h/4h (differs at 5-8 of 10 cuts; the earlier cuts' future close lies past the data's end, so both builds are blank); `VHM_610` 10m/30m/1h (every cut, 0.03-0.05 sd: its whole-series denominator includes later bars); `TOS_STDEVALL_LR` (every cut, up to 3.2 sd) | all excluded |
| depends on the start (never converges) | 25 | `AD`, `OBV`, `NVI_1`, `PVT` on every timeframe; `OBVe_12__1d`, `PVIe_255__1d`, `swing_leg_count__1d`; `VHM_610` 1d/4h. 6-25 sd apart with 600 sessions | all excluded (all but VHM since @3) |
| needs more history than live's 128 sessions | 21 | `VIDYA_14__1d` (3.1 sd), `REFLEX_20_20_0.04__1d` (0.95), `KVO`/`KVOs_34_55_13__1d` (0.13/0.21), `VIDYA_14__4h` (0.08), `TRENDFLEX__1d`, `HWW`/`HWPCT_1__1d`, `TRIX`/`TRIXs_30_9__1d`, `ema_20_50_ratio__1d` (0.010-0.03); eight `vmd_r_mode*__1d` (blank from 128 daily bars); `PVIe_255__4h`, `PVI__1d` | all excluded (19 new in @4) |
| ok | 1,509 | worst at 128 sessions: `REFLEX__4h` 0.0055 sd, `ema_50_ratio__1d` 0.0051, `HWM_1__1d` 0.0050 | kept, except 16 excluded for other reasons (PVI, the VIXY price level, and `ICS_26__1d`, the same look-ahead as the other ICS columns, which test A can't see because its future close is 24 sessions out) |

`DPO_20` passes: the repo calls it with `centered=False`, pandas-ta's default is centered.
Pivots and zigzag aren't in the grid (`LEAKY_FEATURE_COLUMNS`).

## 4h bins: the live models saw different bars than they were trained on

pandas' `resample("4h")` cuts bins at 4-hour steps from its `origin`. The default,
`'start_day'`, is midnight of the data's first day ([pandas `DataFrame.resample`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html)).
Those steps run in absolute time, so midnight EST and midnight EDT give grids an hour apart.

- **Training table of the live models** (`Data/processed/spy/datasets/10min_shift1`, starts
  2020-12-01). `BOP__4h` (bar shape: close minus open over the range) rebuilt from SPY minutes on
  each origin and correlated with the table's column:

  | origin | winter 2021 | summer 2021 | winter 2023 | summer 2023 | winter 2025 | summer 2025 |
  |---|---|---|---|---|---|---|
  | midnight EST (2020-12-01) | **0.850** | **0.997** | **0.763** | **0.978** | **0.948** | **0.954** |
  | midnight EDT (2020-07-27) | 0.588 | 0.736 | 0.397 | 0.662 | 0.515 | 0.777 |
  | 1h control, both origins | | | 0.934 | 0.960 | 0.976 | 0.930 |

  (IEX minutes against a table built from another feed, so 1.0 isn't expected; the 1h column
  shows the ceiling.) The models were trained on the midnight-EST grid: 08:00/12:00 ET bins in
  winter, 09:00/13:00 in summer.
- **Live** cut from midnight of its 50,000-minute buffer's first day, about 128 sessions back.
  Roughly from November to April the buffer starts in summer time. The 4h bars then run
  07:00/11:00/15:00 ET in winter instead of 08:00/12:00, and in summer the reverse holds for
  buffers that start in winter time. 4h features carry 5.8% of the live long model's split gain
  and 7.5% of the live short model's. 30m, 1h and daily bins are the same from either midnight;
  pandas cuts daily bins on the local calendar.
- **Retrain grid** cuts from 2020-07-27 (midnight EDT), a fixed grid as long as it's always built
  from that day.

Fix:
- `resample_ohlcv(..., origin=)`; the default keeps every other caller as it was.
- Live passes `TREE_HTF_ORIGIN = 2020-12-01 00:00 ET`, the training table's origin. This covers
  the tree frame, the incremental cache's bar-close key, and the VIXY suite.
- The grid passes `HTF_ORIGIN = 2020-07-27 00:00 ET`. Its 30m/1h/4h/1d bars for SPY and VIXY are
  identical to the built grid's, checked over all 1,594 sessions, so no rebuild is needed.
- When the retrained model goes live, the live builder must pass the grid's origin, not the old
  models'.

Effect on the live models: 16 decisions on 2026-12-04 and 2026-12-07 (live 50,000-minute buffer,
starting 2026-06-03), built with pandas' default origin and with the training origin:
- 291-335 4h features differ at every decision; no other feature differs.
- The competition long probability moves by at most 0.016.
- The swing_support_single short probability moves by at most 0.066 (0.261 → 0.194 at
  2026-12-07 15:30); each model moves by more than 0.01 at 5 of the 16.

Small, but it is the model scoring different bars than it learned from.

## VHM and "make every window the same"

What VHM is meant to be: a volume z-score. It asks how unusual this bar's volume is against the
last 610 bars, i.e. (volume − 610-bar mean) / 610-bar standard deviation. That is useful and
doesn't depend on the data window. What pandas-ta 0.4.71b0 computes instead is
`(volume - SMA610) / pstdev(volume, 610)`. Python's signature is `pstdev(data, mu=None)`
([Python `statistics.pstdev`](https://docs.python.org/3/library/statistics.html#statistics.pstdev)),
so 610 is taken as the mean. The denominator is the root-mean-square distance of every volume
in the series from 610, **one number for the whole series**. Verified on synthetic data: the
pandas-ta output equals that formula exactly, and the same bar changes value when bars are
added after it.

Your rule, that indicators which change with the data window are fine as long as training and
live scale them the same way, holds for some kinds and not others:

| kind | example | match live to training by "scaling the same"? | what to do |
|---|---|---|---|
| fixed look-back (value uses the last N bars) | RSI_14, vol_z_20, ATR | nothing to scale: any history ≥ N (plus warm-up) gives the same number | the target form; "make every window the same" means this |
| one constant for the whole series | VHM_610 (its denominator) | **yes**: save training's constant and use it live | works, but the constant is mostly the IEX volume level, which drifts with IEX market share; we already have `vol_z_20`, so we dropped it |
| running total from the first bar | OBV, AD, PVT, NVI | only by carrying training's running level forward, and even then the level drifts over the years, so 2026 values sit outside the 2020-2025 range and the tree treats it as a clock | use a fixed-window change instead (e.g. OBV now minus 20 bars ago); spy.py@3 already drops the levels |
| fit to the whole series | TOS_STDEVALL (one regression line over all bars) | **no**: in training each row's value uses bars after it, which live can never have | drop (spy.py@3 already does) |
| future value | ICS_26 | **no**: it *is* a future close | drop (spy.py@4) |
| slowly converging recursive | long EMAs, PSAR, SuperTrend | converges once the buffer is long enough; test B says which need more than live has | enough warm-up, or drop |

So yes: **make every window the same**, meaning every feature is a function of a fixed number of
the most recent bars. Then training and live agree automatically, with no constants to save.
The one other thing to pin is where the bars are cut (the 4h origin above), since that changes
the bars themselves.

## Changes

- `strategies/model_training/retrain/spy.py`: `spy-daytrader-retrain@4` excludes `ics_*` and
  `vhm_*` (all timeframes) and, by exact name, the 19 short-history features above:
  1,446 features instead of 1,474. With @4 excluded, all 53 flagged features are out (checked
  against `out/feature_audit.csv`).
- `strategies/spy_intraday/Features/multi_timeframe_features.py`: `resample_ohlcv(origin=)`.
- `strategies/spy_intraday/Features/feature_matrix.py`: `_add_vix_suite_to_frame(resample_origin=)`.
- `strategies/spy_intraday/Features/minute_grid.py`: `HTF_ORIGIN` passed for SPY and VIXY bars
  (grid values unchanged).
- `core/API/Alpaca_API/inference/live_inference.py`: `TREE_HTF_ORIGIN` threaded through
  `build_tree_feature_frame_from_1m`, `_tree_timeframe_features` and `IncrementalTreeFrame`.
  Takes effect at the next combined-server restart.
- `core/tests/test_incremental_tree_frame.py`: the clock-change test now holds a summer-start
  and a winter-start buffer to the same 4h values. With pandas' default origin, 39 of 39 rows
  differ.

Retrain kit (`Data/retrain_kit/cynolycus_retrain`):
- The SPY bundle was re-exported for @4: 588,802 rows (unchanged), 1,446 features, config
  `cb7dd95374793148`.
- Only `bundles/spy_daytrader`, `code/.../spy.py` and the SPY entries of `kit_manifest.json`
  changed (an `updates` note was added). The other units were not touched.
- The @3 bundle is kept at `Data/retrain_kit/_archive/spy_daytrader_v3_20261201`.
- Bundle check: every phase file has all 1,446 features, none blank, and no row at or after
  2026-10-01. The leak screen (10:00/12:00 rows, |rho| ≥ 0.25) flags nothing; the largest
  |rho| is 0.066.
- A full smoke training run was stopped, because WSL memory was down to 1 GB with the
  nightly momentum build running. Rerun it once that build is done.
- **Upload the SPY bundle and spy.py again** if the kit is already on Drive. The notebook
  refuses a bundle whose config hash doesn't match the code.

Live cache after the 4h fix (`scripts/spy_tree_frame_parity.py`, 2026-12-04 and 2026-12-07,
78 decisions replayed, 22 compared against a full rebuild):
- 0 mismatches on 10-minute features, and 0 on higher-timeframe features at each recompute.
- Both live models' probabilities are identical to the full build's, and so is new-row
  scoring against scoring every row.
- 4h recomputes: 4, the 08:00 and 12:00 bars each day. With the old anchor it cut
  07/11/15.
- Update takes 3.4 s median (17 s max) vs 32.9 s for a full build.
- Between recomputes the full build drifts (4h ≤ 0.001 sd, 1d ≤ 0.096 sd) as its buffer's
  first minute moves. That is the slow-converging daily features again, and it doesn't move
  either probability.

## Next

- Restart the combined server after hours. That loads the 4h origin fix and the cache from
  12-08.
- Upload the kit's SPY bundle and spy.py.
- Leak screen: also test price-level features relative to the current close (this is how ICS
  got through); or run `audit.py`'s future-bar test on every unit's features, which needs no
  guess about the feature's form.
- When wiring the @4 model live: `htf_origin=minute_grid.HTF_ORIGIN`, and a live buffer of
  at least 128 sessions.

## Not covered

- Only phase 0 of the grid was audited; the other nine phases run the same code on bars offset by
  1-9 minutes.
- Test A cut bars inside the last 15 sessions only. A feature that leaks only at a rare event
  (a session boundary at a holiday, say) could slip through, though the static review of the
  pandas-ta sources found no other negative shift.
- The live meta base frame (the older meta-XGB path) was not audited.

## Sources

- pandas-ta 0.4.71b0 source, installed in `.venv` ([twopirllc/pandas-ta](https://github.com/twopirllc/pandas-ta)):
  - `overlap/ichimoku.py`: `chikou_span = close.shift(-kijun + 1)`, docstring "Set
    `lookahead=False` to avoid data leakage";
  - `volume/vhm.py`: `pstdev(volume, std_length)`;
  - `volume/pvi.py`: kernel reads `result[i - i]`;
  - `statistics/tos_stdevall.py`: docstring "Possible Data Leak";
  - `trend/dpo.py`: centered by default.
- pandas-ta issue #60, look-ahead in centered/shifted indicators: https://github.com/twopirllc/pandas-ta/issues/60
- Python Software Foundation, `statistics.pstdev(data, mu=None)`: https://docs.python.org/3/library/statistics.html#statistics.pstdev
- pandas 2.3 `DataFrame.resample`, `origin` default `'start_day'`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html
- Data: Alpaca IEX 1-minute SPY/VIXY bars (`Data/research/minute_bars_iex_split`); the live models'
  training table `Data/processed/spy/datasets/10min_shift1`; the live runtime minute cache
  `Data/raw/spy/spy_intraday_1min_runtime_rth_cache.parquet`.
