from __future__ import annotations

import pandas as pd

from scripts.telegram.score_callouts import actionable, control_r2, fill, verify


def bars(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    """rows: (UTC minute, low, high, vwap) on 2026-09-23 (a Wednesday)."""
    b = pd.DataFrame([{"t": f"2026-09-23T{m}:00Z", "l": lo, "h": hi, "vw": vw, "n": 10} for m, lo, hi, vw in rows])
    b["t"] = pd.to_datetime(b.t, utc=True)
    b["et"] = b.t.dt.tz_convert("America/New_York")
    return b.set_index("t")


# 10:53 ET spike 4.9 -> 7.7, alert posted 10:54:34 ET claiming a 5.15 entry
B = bars([("14:52", 3.9, 4.9, 4.4), ("14:53", 4.9, 7.7, 6.0), ("14:54", 6.1, 8.8, 7.3),
          ("14:55", 5.6, 7.5, 6.8), ("14:56", 5.6, 6.5, 6.1), ("14:57", 5.1, 6.6, 5.8)])
T0 = pd.Timestamp("2026-09-23T14:54:34Z")


def test_backdated_entry_prints_nearby_but_is_not_actionable() -> None:
    assert verify(B, T0, 5.15) == ("verified", 0.0)
    assert actionable(B, T0, 5.15) == "not_actionable"
    assert actionable(B, T0, 7.0) == "actionable"


def test_verify_reports_side_and_gap() -> None:
    st, gap = verify(B, T0, 10.0)
    assert st == "above_range" and round(gap, 2) == 0.12
    assert verify(B, pd.Timestamp("2026-09-23T17:00:00Z"), 5.0)[0] == "no_print"


def test_fill_is_next_minute_vwap_and_high_for_buys() -> None:
    f = fill(B, T0, "buy")
    assert f["t"] == pd.Timestamp("2026-09-23T14:55:00Z") and (f["mid"], f["cons"]) == (6.8, 7.5)
    assert fill(B, T0, "sell")["cons"] == 5.6
    assert fill(B, pd.Timestamp("2026-09-23T14:20:00Z"), "buy") is None  # in session, no bar within 15 min


def test_control_r2_averages_every_minute() -> None:
    c = control_r2(B, pd.Timestamp("2026-09-23").date(), exit_mid=6.0)
    expected = sum(6.0 / v - 1 for v in [4.4, 6.0, 7.3, 6.8, 6.1, 5.8]) / 6
    assert abs(c - expected) < 1e-12
