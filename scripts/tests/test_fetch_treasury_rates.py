"""Market holidays sit on the weekday grid whether or not FRED has posted them yet."""
import pandas as pd
import pytest

from scripts import fetch_treasury_rates as ft

pytestmark = pytest.mark.safe


@pytest.mark.parametrize("fred_has_holiday", [True, False])
def test_holiday_row_does_not_depend_on_fred_timing(tmp_path, monkeypatch, fred_has_holiday):
    days = pd.to_datetime(["2026-12-24", "2026-12-28"])
    rates = pd.DataFrame({c: [4.0, 4.1] for c in ("month3", "year2", "year10", "year30")}, index=days)
    fred = rates.reindex(days.insert(1, pd.Timestamp("2026-12-25"))) if fred_has_holiday else rates
    monkeypatch.setattr(ft, "_fetch_fred_rates", lambda: fred)
    monkeypatch.setattr(ft, "_fetch_treasury_rates", lambda start_year=0: rates)
    monkeypatch.setattr(ft, "OUT", tmp_path / "t.parquet")
    ft.main()
    got = pd.read_parquet(tmp_path / "t.parquet").set_index("date")["year10"]
    assert got.to_dict() == {pd.Timestamp("2026-12-24"): 4.0, pd.Timestamp("2026-12-25"): 4.0,
                             pd.Timestamp("2026-12-28"): 4.1}
