from datetime import date

import numpy as np
import pandas as pd

from strategies.momentum_scalper.configs.v1 import ScannerConfigV1
from strategies.momentum_scalper.data.candidates import adjustment_factors, scan

D = date(2026, 11, 30)


def _block(symbol, prior_close, gap, pm_high_gap, pm_low_gap, pm_volume, rvol):
    return {"symbol": symbol, "session_date": D, "available_at": pd.Timestamp("2026-11-30 14:46", tz="UTC"),
            "prior_close": prior_close, "pm_gap_pct": gap, "pm_high": prior_close * (1 + pm_high_gap),
            "pm_low": prior_close * (1 + pm_low_gap), "pm_volume": pm_volume, "pm_volume_rel": rvol}


def _run(rows, factors, open30=None, stocks=None):
    block = pd.DataFrame(rows)
    o30 = open30 if open30 is not None else pd.DataFrame(
        {"symbol": block["symbol"], "session_date": D, "high": np.nan, "low": np.nan, "volume": 0.0})
    f = pd.DataFrame(factors)
    return scan(block, o30, f, stocks or set(block["symbol"]), ScannerConfigV1()).set_index("symbol")


def test_strict_and_superset_pass():
    r = _run([_block("AAA", 5.0, 0.15, 0.20, 0.0, 300_000, 6.0)],
             [{"symbol": "AAA", "session_date": D, "price_factor": 1.0, "volume_factor": 1.0}])
    assert r.loc["AAA", "strict_available"] and r.loc["AAA", "superset"]
    assert np.isnan(r.loc["AAA", "float_ok"])          # unavailable, never assumed


def test_later_reverse_split_uses_raw_values():
    """A later 1:10 reverse split makes adjusted prices 10x and volume /10; the factors undo it."""
    r = _run([_block("RSX", 50.0, 0.15, 0.20, 0.0, 30_000, 6.0)],
             [{"symbol": "RSX", "session_date": D, "price_factor": 0.1, "volume_factor": 10.0}])
    assert r.loc["RSX", "raw_pm_last"] == 5.0 * 1.15
    assert r.loc["RSX", "raw_pm_volume"] == 300_000
    assert r.loc["RSX", "strict_available"]
    no_factor = _run([_block("RSX", 50.0, 0.15, 0.20, 0.0, 30_000, 6.0)],
                     [{"symbol": "RSX", "session_date": D, "price_factor": 1.0, "volume_factor": 1.0}])
    assert not no_factor.loc["RSX", "strict_available"]   # adjusted $57 and 30k shares would wrongly fail


def test_faded_gap_kept_in_superset_only():
    r = _run([_block("FDE", 5.0, 0.05, 0.12, -0.01, 300_000, 6.0)],
             [{"symbol": "FDE", "session_date": D, "price_factor": 1.0, "volume_factor": 1.0}])
    assert not r.loc["FDE", "strict_available"] and r.loc["FDE", "superset"]


def test_missing_premarket_never_passes_and_non_stocks_excluded():
    rows = [_block("NOPM", 5.0, np.nan, np.nan, np.nan, 0.0, np.nan), _block("SPY", 5.0, 0.15, 0.2, 0.0, 9e6, 9.0)]
    f = [{"symbol": s, "session_date": D, "price_factor": 1.0, "volume_factor": 1.0} for s in ("NOPM", "SPY")]
    r = _run(rows, f, stocks={"NOPM"})
    assert list(r.index) == ["NOPM"]
    assert not r.loc["NOPM", "strict_available"] and not r.loc["NOPM", "superset"]


def test_adjustment_factors():
    adj = pd.DataFrame({"symbol": ["A"], "session_date": [D], "close": [50.0], "volume": [100.0]})
    raw = pd.DataFrame({"symbol": ["A"], "session_date": [D], "close": [5.0], "volume": [1000.0]})
    f = adjustment_factors(adj, raw).iloc[0]
    assert f["price_factor"] == 0.1 and f["volume_factor"] == 10.0
