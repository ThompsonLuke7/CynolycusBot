from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from signals.options_flow.daily_flow import build

pytestmark = pytest.mark.safe


def _night(root, day: str, rows, captured: str | None = None):
    folder = root / day.replace("-", "")
    folder.mkdir(parents=True)
    stamp = captured or f"{day}T17:50:00-05:00"
    frame = pd.DataFrame([{
        "symbol": r[0], "expiration": r[1], "strike": r[2], "option_type": r[3], "dte": r[4], "delta": r[5],
        "mark": r[6], "open_interest": r[7], "volume": r[8], "spot": 100.0, "captured_at": stamp, "non_standard": False,
    } for r in rows])
    frame.to_parquet(folder / "iv_contracts.parquet", index=False)


def test_opening_is_the_next_nights_oi_change_bounded_by_volume(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    # Mon 12-07: calls open 600 of 1,000 traded; a put shows a jump bigger than its volume (missing OI) -> excluded;
    # a 0DTE contract cannot be confirmed (gone on Tuesday).
    _night(src, "2026-12-07", [
        ("XYZ", "2026-12-18", 105.0, "C", 11, 0.40, 2.0, 100, 1000),
        ("XYZ", "2026-12-18", 95.0, "P", 11, -0.30, 1.5, 0, 10),
        ("XYZ", "2026-12-07", 100.0, "C", 0, 0.50, 0.5, 50, 4000),
        ("XYZ", "2026-12-18", 90.0, "P", 11, -0.10, 0.2, 500, 300),
    ])
    _night(src, "2026-12-08", [
        ("XYZ", "2026-12-18", 105.0, "C", 10, 0.45, 2.5, 700, 50),
        ("XYZ", "2026-12-18", 95.0, "P", 10, -0.28, 1.4, 5000, 20),
        ("XYZ", "2026-12-18", 90.0, "P", 10, -0.08, 0.1, 400, 30),
    ])
    summary = build(src, out)
    daily = pd.read_parquet(out / "options_flow_daily_v1.parquet").set_index("flow_date")
    mon = daily.loc[date(2026, 12, 7)]

    assert summary["nights_with_opening"] == 1
    assert mon["call_volume"] == 5000 and mon["put_volume"] == 310
    assert mon["call_oi_added"] == 600 and mon["put_oi_added"] == 0  # the 5,000 jump on 10 traded is excluded
    assert mon["put_oi_net"] == -100
    assert mon["pcr_open"] == 0.0
    assert mon["confirmable_volume_share"] == pytest.approx(1300 / 5310)  # 0DTE and the bad put excluded
    assert mon["opening_share"] == pytest.approx(600 / 1300)
    assert mon["lottery_share"] == 0.0
    assert pd.Timestamp(mon["opening_available_at"]) == pd.Timestamp("2026-12-08T22:50:00Z")
    assert pd.isna(daily.loc[date(2026, 12, 8), "pcr_open"])  # no next night yet

    unusual = pd.read_parquet(out / "unusual_contracts_options_flow_daily_v1.parquet")
    assert unusual.set_index("strike").loc[105.0, "confirmed"]  # 1,000 traded on 100 OI, 600 opened
    assert not unusual.set_index("strike").loc[100.0, "confirmed"]  # 0DTE: cannot be confirmed


def test_late_captures_and_session_gaps_leave_opening_blank(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    row = ("XYZ", "2026-12-18", 105.0, "C", 11, 0.40, 2.0, 100, 1000)
    _night(src, "2026-12-07", [row])
    _night(src, "2026-12-08", [row], captured="2026-12-09T03:00:00-05:00")  # catch-up after midnight: dropped
    _night(src, "2026-12-09", [row])
    _night(src, "2026-12-11", [row])  # 12-10 missing: 12-09 cannot be confirmed

    build(src, out)
    daily = pd.read_parquet(out / "options_flow_daily_v1.parquet").set_index("flow_date")

    assert date(2026, 12, 8) not in daily.index
    assert daily["pcr_open"].isna().all()
    assert daily["call_oi_added"].isna().all()


def test_zscores_use_only_earlier_nights(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    days = pd.bdate_range("2026-12-01", periods=13)
    for i, day in enumerate(days):
        volume = 1000 if i < 12 else 100_000
        _night(src, day.date().isoformat(), [("XYZ", "2027-01-15", 105.0, "C", 30, 0.4, 2.0, 100, volume + i)])

    build(src, out)
    daily = pd.read_parquet(out / "options_flow_daily_v1.parquet").sort_values("flow_date")

    assert daily["volume_z"].iloc[:10].isna().all()  # fewer than 10 earlier nights
    assert daily["volume_z"].iloc[-1] > 10  # the spike against its own history
    assert abs(daily["volume_z"].iloc[-2]) < 3
