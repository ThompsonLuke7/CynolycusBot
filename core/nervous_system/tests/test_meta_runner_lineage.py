"""Meta runner config lineage, as recorded in the decision-state archive.

These used to pin the scoring context and versions the runner fed governed
intents. Meta left the governed path on 2026-11-30 (user decision), so the
intent helpers went with it; the config version stays because the decision
archive records it, and two different policies must not share one.
"""

from __future__ import annotations

import argparse

import pytest

from signals.meta_context.meta_ranker.live_runner import runner_config_version


def _args(**updates: object) -> argparse.Namespace:
    payload: dict[str, object] = {
        "mode": "equity",
        "matrix": "/somewhere/meta_ranker_matrix.parquet",
        "top_k": 10,
        "liquidity_floor": 0.6,
        "combo_floor": 0.90,
        "quality_floor": 0.4,
        "min_dollar_volume": 5_000_000.0,
        "target_notional": 1875.0,
        "take_profit": 0.30,
        "scale_frac": 0.16,
        "horizon_bars": 53,
        "grace_bars": None,
        "stop_loss": 0.39,
        "trail_stop": None,
        "roll_trading_days": 5,
    }
    payload.update(updates)
    return argparse.Namespace(**payload)


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------


def test_the_config_version_is_stable_for_identical_settings() -> None:
    assert runner_config_version(_args()) == runner_config_version(_args())


@pytest.mark.parametrize(
    "field,value",
    [
        ("top_k", 5),
        ("combo_floor", 0.95),
        ("quality_floor", 0.5),
        ("min_dollar_volume", 1_000_000.0),
        ("target_notional", 2500.0),
        ("take_profit", 0.25),
        ("scale_frac", 0.20),
        ("horizon_bars", 40),
        ("grace_bars", 3),
        ("stop_loss", 0.25),
        ("trail_stop", 0.15),
        ("liquidity_floor", 0.7),
        ("mode", "options"),
        ("roll_trading_days", 10),
    ],
)
def test_every_decision_relevant_setting_changes_the_config_version(
    field: str, value: object
) -> None:
    """If a setting can change what we trade, it must change the recorded
    version. A silent change would make two different policies indistinguishable
    in the audit trail.
    """

    assert runner_config_version(_args()) != runner_config_version(_args(**{field: value}))


def test_a_non_decision_setting_does_not_change_the_config_version() -> None:
    assert runner_config_version(_args()) == runner_config_version(
        _args(matrix="/elsewhere/other.parquet", submit=True)
    )
