"""Write retrain_all.ipynb (nbformat 4 JSON, no nbformat dependency). Called by kit.py."""
from __future__ import annotations

import json
from pathlib import Path

INTRO = """# CynolycusBot: every retrain in one notebook

**What it does.** Trains every module (SPY, 30m swing, momentum, HTF, Meta) in dependency order, with the
same protocol for every model. Every finished step is saved to Drive at once, so rerunning after a
disconnect resumes. SPY decides at every minute (a complete 10-minute bar ends at each minute); momentum
and HTF decide every hour (09:30-10:00, then hourly to 16:00).

1. Config check: the data bundle must match the recipe (hash).
2. Leak screen: a feature that correlates with the move still to come stops the unit.
3. Walk-forward out-of-fold scores, plus a twin trained on shuffled labels (within each day for SPY,
   within each decision time for the multi-ticker rankers).
4. Optional nested hyperparameter search (off by default; it only uses each fold's training rows).
5. The standard report: AUC / IC by year with confidence intervals, calibration, and **example charts**
   (`plots/example_*.png`: 2 random windows plus the most hits, false signals and missed labels).
6. The module's own trading replay: SPY at every minute and at today's every-10-minutes, with the trigger
   chosen by profit on earlier folds; the rankers with top-K slots marked to market daily, at every decision
   clock. The 2026 rows before October are the holdout; October-November 2026 is sealed and never exported.
7. A final model, then one `results_<unit>.tar` per unit to download.

**How to run**
1. Upload the `cynolycus_retrain` folder (from `Data/retrain_kit/` in the repo) to `MyDrive/`.
2. Open this notebook from Drive in Colab with a **GPU runtime AND High-RAM** (Runtime > Change runtime type).
   The momentum/HTF matrix alone is ~24M rows; a standard 12 GB runtime runs out of memory. Expect several
   hours in total; every finished fold is saved, so a disconnect only costs the fold in progress.
3. Run all cells. Units that are not ready print why and are skipped.
4. Download `MyDrive/cynolycus_retrain/results/results_<unit>.tar` and import it locally:
   `PYTHONPATH=. .venv/bin/python -m strategies.model_training.retrain.import_results results_spy_daytrader.tar`
"""

SETUP = """from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import sys
KIT = Path('/content/drive/MyDrive/cynolycus_retrain')
assert (KIT / 'kit_manifest.json').exists(), f'upload the cynolycus_retrain folder to MyDrive first ({KIT})'
sys.path.insert(0, str(KIT / 'code'))
print(open(KIT / 'kit_manifest.json').read()[:1500])"""

INSTALL = """# Match the repo's xgboost so final models load locally exactly as trained
%pip install -q xgboost==3.2.0
import xgboost, pandas, numpy
print('xgboost', xgboost.__version__, '| pandas', pandas.__version__, '| numpy', numpy.__version__)"""

SETTINGS = """# ---- settings -------------------------------------------------------------
ENABLED = ['spy_daytrader', 'swing_30m', 'momentum_htf_1h', 'meta_ranker', 'spy_levels']   # Meta after momentum_htf_1h
# Level-touch study only (minutes on a standard CPU runtime): ENABLED = ['spy_levels']
HP_SEARCH = False               # nested search, ~20 trials per fold: several times slower
N_EXAMPLES = 2                  # example charts per kind (random, most hits, false signals, missed labels)
import subprocess
DEVICE = 'cuda' if subprocess.run(['nvidia-smi'], capture_output=True).returncode == 0 else 'cpu'
print('device:', DEVICE)
import psutil
RAM_GB = psutil.virtual_memory().total / 1e9
print(f'RAM: {RAM_GB:.0f} GB')
if RAM_GB < 40 and 'momentum_htf_1h' in ENABLED:
    raise SystemExit(f'Only {RAM_GB:.0f} GB RAM: switch to a High-RAM runtime (Runtime > Change runtime type) '
                     'before the overnight run; momentum_htf_1h needs ~30 GB.')

from strategies.model_training.retrain.runner import status_table
import pandas as pd
pd.DataFrame(status_table(KIT, ENABLED))"""

RUN = """from strategies.model_training.retrain.runner import run_all
index = run_all(KIT, enabled=ENABLED, device=DEVICE, hp_search=HP_SEARCH, n_examples=N_EXAMPLES)"""

SHOW = """# Headline: skill vs the shuffled-label twin, and the trading replay (selection window vs 2026 holdout)
import json
from IPython.display import Image, Markdown, display
for unit, info in index['units'].items():
    display(Markdown(f"## {unit}: {info.get('last_status')}"))
    if info.get('headline'):
        display(pd.DataFrame(info['headline']).round(3))
    res_dir = KIT / 'results' / unit
    for variant_dir in sorted(p for p in res_dir.glob('*') if (p / 'report').exists()):
        display(Markdown(f"### {variant_dir.name}"))
        plots = variant_dir / 'report' / 'plots'
        for name in ['metric_by_year.png'] + sorted(p.name for p in plots.glob('example_*.png')):
            if (plots / name).exists():
                display(Markdown(f"`{name}`"))
                display(Image(filename=str(plots / name), width=1100))"""

DONE = """## Download
For each unit that finished: `MyDrive/cynolycus_retrain/results/results_<unit>.tar` (and `results/index.json`).
Import locally with `python -m strategies.model_training.retrain.import_results <tar>`; nothing goes live
until it passes the parity check and the module's own replay on validation."""


def _cell(kind: str, src: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def build_notebook(path: Path) -> Path:
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}},
          "cells": [_cell("markdown", INTRO), _cell("code", SETUP), _cell("code", INSTALL), _cell("code", SETTINGS),
                    _cell("code", RUN), _cell("code", SHOW), _cell("markdown", DONE)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1))
    return path


if __name__ == "__main__":
    print(build_notebook(Path(__file__).with_name("retrain_all.ipynb")))
