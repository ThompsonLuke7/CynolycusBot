from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.telegram.exit_rules import exit_index, rel_matrix, score


def _rel(path: list[float], entry: float = 1.0) -> np.ndarray:
    vw = np.array([entry, *path])
    return rel_matrix(np.array([entry]), np.array([0]), vw)


def test_take_profit_first_hit_else_last_bar() -> None:
    rel = _rel([1.1, 1.3, 1.6, 1.2])          # +10%, +30%, +60%, +20%
    assert exit_index(rel, ("tp", 0.25))[0] == 2
    assert exit_index(rel, ("tp", 0.50))[0] == 3
    assert exit_index(rel, ("tp", 1.00))[0] == 4  # never hit: flat at the last bar
    assert exit_index(rel, ("flat",))[0] == 4


def test_stop_and_trail() -> None:
    rel = _rel([0.8, 0.45, 2.0])
    assert exit_index(rel, ("tpsl", 0.5, 0.5))[0] == 2   # -55% stop before the +100% bar
    rel = _rel([1.6, 2.0, 1.6, 1.4])                       # peak +100%, give back half -> exit at +50% or less
    assert exit_index(rel, ("trail", 0.5))[0] == 4
    rel = _rel([1.3, 1.1])                                 # never armed (+30% peak): flat
    assert exit_index(rel, ("trail", 0.5))[0] == 2


def test_score_same_day_and_combined_rules() -> None:
    # fill at 10:00 ET at 1.00; +60% at 10:05; back to 0.50 at 15:40; E0 = hold to expiry, settled at 0.
    times = ["15:00", "15:05", "15:10", "20:40"]  # UTC on 2026-12-14 (EST): 10:00, 10:05, 10:10, 15:40 ET
    vw = [1.00, 1.60, 1.20, 0.50]
    b = pd.DataFrame({"t": pd.to_datetime([f"2026-12-14T{t}:00Z" for t in times]), "vw": vw,
                      "l": [v * 0.95 for v in vw], "h": [v * 1.05 for v in vw], "n": 5})
    b["et"] = b.t.dt.tz_convert("America/New_York")
    b = b.set_index("t")
    idea = pd.Series({"fill_t": "2026-12-14T15:00:00Z", "fill_mid": 1.0, "fill_cons": 1.05, "r4s_mid": -1.0,
                      "r4s_cons": -1.0, "r4_rule": "R2", "r2_exit_t": "2026-12-14T20:40:00Z", "r3_exit_t": None,
                      "r4_mid": -1.0, "r4_excess": np.nan})
    out = score(idea, b)
    assert abs(out["E1_mid"] - (-0.5)) < 1e-9           # flat at 15:40
    assert abs(out["E3_mid"] - 0.6) < 1e-9              # +50% target hit on the 10:05 bar (VWAP 1.60)
    assert abs(out["E3_cons"] - (1.52 / 1.05 - 1)) < 1e-9
    assert abs(out["E4_mid"] - (-0.5)) < 1e-9           # +100% never hit
    assert abs(out["E7_mid"] - (0.5 * 0.6 + 0.5 * -1.0)) < 1e-9
    assert abs(out["E8_mid"] - (-1.0)) < 1e-9
