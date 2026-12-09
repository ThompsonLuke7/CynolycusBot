from __future__ import annotations

from datetime import date

import pytest

from scripts.research_data.fetch_sip_ticks import SCHEMAS, fetch_session, session_paths, to_table


def test_to_table_quotes_keeps_nbbo_fields_and_joins_conditions():
    rows = [{"ap": 603.66, "as": 7, "ax": "P", "bp": 603.64, "bs": 4, "bx": "T", "c": ["R"],
             "t": "2025-06-11T14:00:00.004166881Z", "z": "B"}]
    tab = to_table("quotes", rows)
    assert tab.schema == SCHEMAS["quotes"]
    row = tab.to_pylist()[0]
    assert (row["bp"], row["bs"], row["bx"], row["ap"], row["as"], row["ax"], row["c"]) == (603.64, 4.0, "T", 603.66, 7.0, "P", "R")
    assert tab.column("t").to_pandas().iloc[0].value == 1749650400004166881  # nanoseconds preserved


def test_to_table_trades_keeps_sweep_flag_and_venue():
    rows = [{"c": [" ", "F", "I"], "i": 52983542010693, "p": 603.66, "s": 22,
             "t": "2025-06-11T14:00:00.023887882Z", "x": "D", "z": "B"}]
    row = to_table("trades", rows).to_pylist()[0]
    assert row["c"] == " FI" and "F" in row["c"] and row["x"] == "D" and row["i"] == 52983542010693


def test_session_paths_and_guards(tmp_path):
    paths = session_paths("spy", date(2024, 3, 5), tmp_path)
    assert paths["quotes"] == tmp_path / "SPY" / "2024-03-05_quotes.parquet"
    with pytest.raises(ValueError):
        fetch_session(None, "SPY", date(2024, 3, 9), tmp_path)  # Saturday


def test_existing_session_is_never_refetched(tmp_path):
    for p in session_paths("SPY", date(2024, 3, 5), tmp_path).values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert fetch_session(None, "SPY", date(2024, 3, 5), tmp_path) is None  # no network touched
