"""Frozen rule versions for the level-fade shadow trader.

A version is never edited after its ``frozen_on`` date. A change is a new version with its own
``forward_from``; every registered version keeps running nightly so versions are compared on the
same forward sessions. Band sizes are multiples of the prior-session daily ATR (user rule
2026-12-06: tolerance bands, anchored on each level, never exact price equality).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Mapping

# Oct-Nov 2026 is the sealed test window for this repo's studies: never replayed here.
SEALED = (date(2026, 10, 1), date(2026, 11, 30))

ENGINE_LEVEL_SOURCES = ("call_wall", "put_wall", "magnet", "PDH", "PDL", "PDC", "PMH", "PML")


@dataclass(frozen=True)
class RuleConfig:
    version: str
    frozen_on: date
    forward_from: date                 # sessions on/after this are forward evidence; earlier = development
    symbol: str = "QQQ"
    bull_letf: str = "TQQQ"
    bear_letf: str = "SQQQ"
    atr_days: int = 14
    # Bands, in multiples of ATR
    k_touch: float = 0.02              # a touch/target counts within this distance
    k_at_level: float = 0.05           # the decision-bar close must be this close to the level
    k_stop: float = 0.10               # stop sits this far past the faded level
    k_target_min: float = 0.15         # the target must be at least this far beyond the entry (dev note in README)
    k_rearm: float = 0.10              # a level re-arms after a close this far away from it
    target_max_pct: float = 0.03       # no target further than 3% away -> no trade
    scalp_fraction: float = 1 / 3      # the "quick" exit: this share of the way to the target
    # Levels
    level_sources: tuple[str, ...] = ENGINE_LEVEL_SOURCES
    ladder_max_age_s: int = 300        # dealer levels need a ladder snapshot this fresh
    magnet_band_pct: float = 0.03      # Amethyst display rule (UI/amethyst_dashboard.py _rank_levels)
    magnet_band_min_strikes: int = 10
    magnet_max: int = 6
    magnet_min_strength: float = 0.25
    # Session clock (ET, regular-session times; moved for half-days with close_relative_time)
    entry_start: str = "09:35"
    entry_end: str = "15:00"
    exit_time: str = "15:45"
    max_trades: int = 8
    # Execution assumptions for pricing (raw prints are stored, so these can be re-applied)
    max_fill_wait_s: int = 180         # no print within this long after a decision -> no fill
    half_spread: Mapping[str, float] = field(default_factory=lambda: MappingProxyType(
        {"QQQ": 0.005, "TQQQ": 0.0075, "SQQQ": 0.01}))   # 12-04 Roll estimates, halved and rounded up
    fee_per_contract: float = 0.65


VERSIONS: dict[str, RuleConfig] = {
    "levelfade@1": RuleConfig(version="levelfade@1", frozen_on=date(2026, 12, 7), forward_from=date(2026, 12, 7)),
}


def get(version: str) -> RuleConfig:
    if version not in VERSIONS:
        raise KeyError(f"unknown rule version {version!r}; registered: {sorted(VERSIONS)}")
    return VERSIONS[version]


def is_sealed(session: date) -> bool:
    return SEALED[0] <= session <= SEALED[1]
