"""Every retrain unit, in dependency order, with what each one is waiting for.

User 2026-12-01: the notebook trains ALL the modules. The trained modules are SPY, the 30m swing,
momentum, HTF and Meta; the dealer ranker and intraday structure are rule-based (nothing to train).

A unit runs in the notebook only when it is `ready`, enabled in the notebook's settings and its bundle is
on Drive. Waiting units print their reason instead of failing. Two training recipes:
  * `spy.py`   SPY on the 1-minute decision grid (one ticker, timing within the day);
  * `xsec.py`  every multi-ticker ranker (momentum, HTF, 30m, Meta): one recipe, a CONFIG per module;
  * `levels.py` SPY level touches, real vs fake lines (research unit; nothing deploys from it).
A waiting unit becomes `ready` when its data is built and its module (CONFIG + export_bundle + run)
is added here.
"""
from __future__ import annotations

UNITS: list[dict] = [
    {"name": "spy_daytrader", "order": 1, "status": "ready", "recipe": "spy",
     "module": "strategies.model_training.retrain.spy",
     "what": "SPY, a decision at every minute (10-minute bars at 10 offsets): label (a) swing pivots vs "
             "label (b) the trade's net move, long and short, plus the market context arm"},
    {"name": "swing_30m", "order": 2, "status": "ready", "recipe": "xsec",
     "module": "strategies.model_training.retrain.swing30",
     "what": "30m swing long and short on the rebuilt (leak-fixed) 30m matrix, plus the context arm"},
    {"name": "momentum_htf_1h", "order": 3, "status": "ready", "recipe": "xsec",
     "module": "strategies.model_training.retrain.momentum_htf",
     "what": "momentum (L2_20) and HTF (all-rows pivot label) deciding every hour on one point-in-time matrix, "
             "replayed at 1h / 2h / 4h / daily decisions, plus the context arm"},
    {"name": "meta_ranker", "order": 4, "status": "ready", "recipe": "xsec",
     "module": "strategies.model_training.retrain.meta",
     "what": "Meta stacks THIS run's momentum/HTF out-of-fold scores (runs after them) with its day-level "
             "inputs; quality and upside labels, plus the context arm"},
    {"name": "spy_levels", "order": 5, "status": "ready", "recipe": "levels",
     "module": "strategies.model_training.retrain.levels",
     "what": "SPY level touches (TA + options levels vs shifted fake lines): can context pick touches worth fading, "
             "and is it the level? Pre-registered 2026-12-14 (research/level_scope_2026-12-09); small, CPU is fine"},
]


def by_name(name: str) -> dict:
    for u in UNITS:
        if u["name"] == name:
            return u
    raise KeyError(f"unknown unit {name!r}; known: {[u['name'] for u in UNITS]}")
