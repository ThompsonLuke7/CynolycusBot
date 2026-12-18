# Reproduce the closing-bar verification

December 17, 2026 · [Findings and sources](README.md) · [Original methods](../swing_trees_2026-12-15/METHODS.md)

Run from the repo root using the project environment. Local verification used Python 3.12.3, XGBoost 3.2.0, pandas 2.3.2, NumPy 2.2.6, SciPy 1.13.1, PyArrow 23.0.0 and scikit-learn 1.6.1. NVIDIA driver 596.36, RTX 2080 Super Max-Q 8192 MiB. The training path requires CUDA and the memory sampler uses nvidia-smi. Score and report checks need no graphics card.

## Inputs and trials

The repo alone lacks the licensed matrices. The [fingerprint manifest](results/provenance.json) identifies the exact archive paths, code, data and notebook checksums. Keep the archived @2/@6 kit in Data/retrain_kit/_archive/cynolycus_retrain_ctx2_20261215. The frozen [base](../swing_trees_2026-12-15/momentum_htf.json) and [Meta](../swing_trees_2026-12-15/meta.json) recipes must match the archive. The [current kit comparison](results/parity.txt) additionally requires the current @3/@7 kit. The Treasury guard and context checks use the local historical rates, SEC and monthly panels identified in the original methods. Paper and news logs grow over time. Exact paper reproduction needs the original Dec 16 vintage.

[trials.csv](results/trials.csv) has one row per saved model and fold. M uses L2, P uses PIV, Q uses L2 plus the stack, U uses L1 plus the stack. See the ordered [90](results/momentum_htf_1h_features.json) and [31](results/meta_ranker_features.json) inputs. A null suffix shuffles within training date with the displayed seed and reuses the tree count. A liq, mid or mix suffix filters the training population point in time. All fits score every test row. Tree count is determined on the last 15% of training sessions with a 21-session gap, followed by refitting on the outer training sample. A separate 21-session gap precedes each prediction fold. The first M and P fold supplies stack training. Fold numbers are local to each model. Pair by timestamp and security life.

For example, M fold 6 used 3,139,884 training rows through May 29, 2025, 628,760 positives, 353 trees, seed 42. It predicted 325,500 rows from July 1, 2025 through May 14, 2026. Only 197 dates supported the full evaluation horizon. The extraction is independent of the original closing cache and checks that cache when present. The original prediction files are optional. On a new machine the max_abs_change column is blank and check.py verifies the published score digests.

[grid.csv](results/grid.csv) stores fractions. Multiply by 100 for percent, or percentage points for differences. Each period has six rankers × ten rules. The liquid lists use highest lagged 20-session dollar volume. Mid takes the most liquid 250 inside the middle half of daily ATR percent. Mix sums ranks of liquidity, same-clock volume and five-bar SPY-relative strength. Historical peer ranks and labels stay on the parent. Random uses the exact uniform subset expectation of scoring ten from that list without replacement. The control column identifies the comparator. Self-comparison on all has zero differences by construction. The paired intervals and MDE use 2,000 resamples of circular 40-date blocks, seed 42 and 2.8 bootstrap standard errors for MDE. No multiplicity adjustment. A 20-session incomplete path is flat gross with costs for a filled slot. Missing fills stay in cash. The five- and ten-session diagnostics inherit the full-path check. See [original methods](../swing_trees_2026-12-15/METHODS.md) for endpoint sensitivity and non-overlapping portfolios.

## Commands

Run 1 already exists locally. Use a fresh positive integer for every new training run. These commands leave shipped models and old research outputs untouched. They do not submit orders or start Colab.

~~~bash
set -eC
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
study=research/swing_verification_2026-12-16
run=2
out=Data/research/swing_verification_20261216/$run
.venv/bin/python "$study/check.py"
.venv/bin/python "$study/refit.py" all --run "$run"
for task in verify judge combination sensitivity episodes context baseline; do
  .venv/bin/python "$study/replay.py" --run "$run" "$task" > "$out/$task.txt"
done
.venv/bin/python "$study/grid.py" --run "$run"
.venv/bin/python "$study/audit.py" --run "$run"
.venv/bin/python "$study/check.py" --run "$run"
.venv/bin/python "$study/parity.py"
.venv/bin/python -m scripts.decision_state.swing_watch --end 2026-12-16
.venv/bin/python -m research.swing_verification_2026-12-16.paper_check
~~~

The strict verifier checks 51 input and code fingerprints, 94 score vectors, seven text reports, the new grid and quality coverage. A different environment may change floating point results. Investigate the first differing row, fold or input before comparing rounded means. The watch command recomputes state from the ordered decision archive and refuses to overwrite any differing snapshot. Use an explicit later end date to append future observations. It is a research command, with no recurring job installed.

## Tests

~~~bash
.venv/bin/python -m pytest -q core/tests/{test_risk_prices,test_live_risk_pass,test_entry_clock_and_dispositions,test_underlying_option_stop,test_live_readiness,test_decision_order_link,test_trim_decrements_managed_size,test_fractional_exit_remainder,test_swing_watch}.py signals/meta_context/meta_ranker/tests/{test_compatibility,test_decision_state_meta,test_intent_parity}.py strategies/model_training/retrain/tests/test_xsec_unit.py research/swing_trees_2026-12-15/test_replay.py research/swing_alignment_2026-12-15/test_alignment.py
~~~

194 passed with four deprecation warnings. Two test fixtures now control the actual readiness binding and market clock. Four older trim assertions now exercise the ownership cap and confirm the decrement after a simulated fill. The additional partial-fill case checks duplicate observation, cancellation and retry. Production quantity logic was untouched.
