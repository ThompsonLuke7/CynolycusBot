from __future__ import annotations

from datetime import datetime, timezone

import pytest

from strategies.dealer_positioning.levels import zero_gamma_level
from strategies.dealer_positioning.models import OptionContractRow

pytestmark = pytest.mark.safe

NOW = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)


def _row(strike, option_type, oi, expiration="2026-12-04"):
    return OptionContractRow(
        timestamp=NOW, symbol="SPY", expiration=expiration, dte=0, strike=strike,
        option_type=option_type, open_interest=oi, volume=0.0, gamma=0.0, iv=20.0,
    )


def test_symmetric_put_and_call_walls_cross_midway():
    level = zero_gamma_level([_row(99.0, "P", 1000), _row(101.0, "C", 1000)], spot=100.4, now=NOW)

    assert level == pytest.approx(100.0, abs=0.05)


def test_one_signed_book_has_no_crossing():
    assert zero_gamma_level([_row(100.0, "C", 1000)], spot=100.0, now=NOW) is None


def test_expired_contracts_are_ignored():
    rows = [_row(99.0, "P", 1000, "2026-12-03"), _row(101.0, "C", 1000, "2026-12-03")]

    assert zero_gamma_level(rows, spot=100.0, now=NOW) is None
