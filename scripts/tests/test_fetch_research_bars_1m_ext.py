import os
from datetime import date, datetime, timezone

import pandas as pd

from scripts.research_data.fetch_research_bars_1m_ext import SymbolLives, last_complete_session, pipeline_busy, windows


def _hm(dt):
    return dt.strftime("%H:%M")


def test_windows_normal_and_early_close():
    w = windows(date(2026, 11, 30))
    assert [_hm(x) for x in w["pre_open"]] == ["04:00", "10:00"]
    assert [_hm(x) for x in w["post"]] == ["16:00", "20:00"]
    e = windows(date(2026, 11, 27))                      # day after Thanksgiving, 13:00 close
    assert [_hm(x) for x in e["post"]] == ["13:00", "17:00"]


def test_last_complete_session_waits_for_after_hours_plus_delay():
    # 2026-12-01 01:10 UTC = 11-30 20:10 ET: 11-30's after-hours ended 10 min ago (< 20 min delay)
    assert last_complete_session(datetime(2026, 12, 1, 1, 10, tzinfo=timezone.utc)) == date(2026, 11, 27)
    assert last_complete_session(datetime(2026, 12, 1, 1, 30, tzinfo=timezone.utc)) == date(2026, 11, 30)
    # Sunday -> Friday
    assert last_complete_session(datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)) == date(2026, 11, 27)


def test_symbol_lives_margins_still_trading_and_new_listings():
    sec = pd.DataFrame({
        "symbol": ["OLD", "LIVE", "FUND"], "kind": ["stock", "stock", "fund"],
        "first_bar": pd.to_datetime(["2016-01-04", "2019-01-02", "2016-01-04"], utc=True),
        "last_bar": pd.to_datetime(["2018-06-29", "2026-09-24", "2026-09-24"], utc=True),
    })
    lives = SymbolLives(sec, extra_after_build=["NEWCO"], etfs=["SPY"])
    assert lives.on(date(2018, 7, 3)) == ["OLD", "SPY"]           # within the 5-day margin
    assert lives.on(date(2018, 8, 1)) == ["SPY"]
    assert lives.on(date(2026, 11, 30)) == ["LIVE", "NEWCO", "SPY"]  # still trading at build; new listing
    assert "FUND" not in lives.all()


def test_pipeline_busy_reads_owner_pid(tmp_path):
    lock = tmp_path / "live_data_jobs.lock"
    assert not pipeline_busy(lock)                                   # missing file
    lock.write_text("")
    assert not pipeline_busy(lock)                                   # released (truncated)
    lock.write_text(f"weekly_refresh pid={os.getpid()} started=x\n")
    assert pipeline_busy(lock)
    lock.write_text("weekly_refresh pid=999999999 started=x\n")      # owner gone
    assert not pipeline_busy(lock)
