"""The Meta matrix must not append a 4H bar before all its hours are fetched (2026-11-22)."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from signals.meta_context.meta_ranker.update_meta_matrix import complete_bars_only

ET = ZoneInfo("America/New_York")


def _panel(stamps):
    idx = pd.MultiIndex.from_product([pd.DatetimeIndex(stamps).tz_convert("UTC"), ["AAPL", "NVDA"]],
                                     names=["timestamp", "ticker"])
    return pd.DataFrame({"x": range(len(idx))}, index=idx)


def test_holds_back_the_bar_whose_last_hour_was_not_fetched():
    bar_b_prev = pd.Timestamp("2026-11-19 14:00", tz=ET)
    bar_a = pd.Timestamp("2026-11-20 10:00", tz=ET)
    panel = _panel([bar_b_prev, bar_a])
    # 13:45 cycle: fetched through 13:25 ET -> today's 10:00 bar is incomplete.
    out = complete_bars_only(panel, fetched_through=datetime(2026, 11, 20, 13, 25, tzinfo=ET))
    assert set(out.index.get_level_values(0)) == {bar_b_prev.tz_convert("UTC")}
    # 14:20:30 cycle: fetched through 14:00:30 ET -> both bars complete.
    out = complete_bars_only(panel, fetched_through=datetime(2026, 11, 20, 14, 0, 30, tzinfo=ET))
    assert len(out) == 4


def test_without_a_stamp_falls_back_to_the_wall_clock():
    bar_a = pd.Timestamp("2026-11-20 10:00", tz=ET)
    now = datetime(2026, 11, 20, 14, 10, tzinfo=ET).astimezone(timezone.utc)   # 14:10 - 20 min < 14:00
    assert complete_bars_only(_panel([bar_a]), fetched_through=None, now=now).empty


def test_the_forming_reference_bar_is_not_the_bar_the_rebuild_is_measured_against(tmp_path, monkeypatch):
    """2026-12-04: during 14:00-16:00 ET the matrix step held the forming 14:00 bar back,
    then measured itself against that same bar and exited 1 after writing the matrix
    (7 of 17 refresher cycles "FAILED", ~13 min of discarded feature builds each)."""
    import signals.meta_context.meta_ranker.update_meta_matrix as umm

    stamps = pd.DatetimeIndex([pd.Timestamp("2026-12-03 14:00", tz=ET), pd.Timestamp("2026-12-04 10:00", tz=ET),
                               pd.Timestamp("2026-12-04 14:00", tz=ET)]).tz_convert("UTC")
    for sym in ("SPY", "QQQ"):
        pd.DataFrame({"timestamp": stamps, "close": [1.0, 2.0, 3.0]}).to_parquet(tmp_path / f"{sym}.parquet")
    monkeypatch.setattr(umm, "BARS_4H", tmp_path)

    at_1535 = datetime(2026, 12, 4, 15, 30, tzinfo=ET)          # 14:00 bar still forming
    assert umm._latest_reference_bar_timestamp(fetched_through=at_1535) == stamps[1]
    after_close = datetime(2026, 12, 4, 22, 0, tzinfo=ET)
    assert umm._latest_reference_bar_timestamp(fetched_through=after_close) == stamps[2]
    # The rebuild that added the 10:00 bar is then a success, not "behind the newest input bar".
    assert umm.rebuild_staleness_reason(new_max_ts=stamps[1], previous_max_ts=stamps[0],
        latest_reference_ts=umm._latest_reference_bar_timestamp(fetched_through=at_1535)) is None
