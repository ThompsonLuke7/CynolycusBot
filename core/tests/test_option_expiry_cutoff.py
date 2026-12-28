"""Every sleeve sells an expiring option at the same time, ahead of the broker.

Policy (user, 2026-12-24): always sell, never exercise. Alpaca's own expiry
sell-out starts at 15:30 ET when the account cannot pay to exercise; the old
15:40/15:45 cutoffs lost that race on 2026-09-18, 10-02, 10-05 and 12-18.
"""
from __future__ import annotations

from datetime import time

from core.option_expiry import EXPIRY_SELL_CUTOFF_ET, EXPIRY_SELL_CUTOFF_HHMM


def test_cutoff_is_before_the_brokers_sellout():
    assert EXPIRY_SELL_CUTOFF_ET < time(15, 30)
    assert EXPIRY_SELL_CUTOFF_HHMM == EXPIRY_SELL_CUTOFF_ET.strftime("%H:%M")


def test_every_sleeve_uses_the_shared_cutoff():
    from core.live_risk_pass import RiskPassConfig
    from strategies.intraday_structure.config import ExecutionPolicy
    from strategies.multi_ticker_swing.live import position_manager as pm
    from strategies.spy_intraday.Policy.order_policy import OptionOrderPolicyConfig

    hm = (EXPIRY_SELL_CUTOFF_ET.hour, EXPIRY_SELL_CUTOFF_ET.minute)
    assert RiskPassConfig().expiry_cutoff_et == hm
    assert ExecutionPolicy().expiring_exit_hhmm == EXPIRY_SELL_CUTOFF_HHMM
    assert OptionOrderPolicyConfig().expiring_position_exit_hhmm == EXPIRY_SELL_CUTOFF_HHMM
    assert (pm._EXPIRING_ITM_CLOSE_HOUR, pm._EXPIRING_ITM_CLOSE_MINUTE) == hm
