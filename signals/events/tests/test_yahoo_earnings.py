"""Yahoo bulk earnings: day paging, timing/availability, day-level replacement, calendar shape."""
from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from signals.events import yahoo_earnings as ye
from signals.events.earnings_calendar import add_earnings_features


def _row(ticker, ts, code="TAS", est=1.0, act=None):
    return {"ticker": ticker, "companyshortname": f"{ticker} Inc", "startdatetime": ts,
            "startdatetimetype": code, "epsestimate": est, "epsactual": act, "epssurprisepct": None}


class FakeClient:
    """Serves {day: [rows]} in pages, the way the visualization endpoint does."""

    def __init__(self, by_day, *, total_override=None):
        self.by_day = by_day
        self.total_override = total_override
        self.calls = []

    def post(self, body):
        ops = body["query"]["operands"]
        assert ops[0]["operator"] == "gte" and ops[1]["operator"] == "lt"  # half-open day window
        day = date.fromisoformat(ops[0]["operands"][1])
        assert date.fromisoformat(ops[1]["operands"][1]) == day + pd.Timedelta(days=1)
        self.calls.append((day, body["offset"]))
        rows = self.by_day.get(day, [])
        page = rows[body["offset"]: body["offset"] + body["size"]]
        total = self.total_override if self.total_override is not None else len(rows)
        cols = [{"id": f} for f in ye.FIELDS]
        return {"finance": {"result": [{"total": total, "documents": [
            {"columns": cols, "rows": [[r[f] for f in ye.FIELDS] for r in page]}]}], "error": None}}


def test_fetch_day_pages_until_total():
    rows = [_row(f"T{i:03d}", "2024-05-01T20:05:00.000Z") for i in range(600)]
    client = FakeClient({date(2024, 5, 1): rows})
    got = ye.fetch_day(client, date(2024, 5, 1))
    assert len(got) == 600
    assert [o for _, o in client.calls] == [0, 250, 500]


def test_fetch_day_raises_when_pages_do_not_add_up():
    client = FakeClient({date(2024, 5, 1): [_row("AAA", "2024-05-01T20:05:00.000Z")]}, total_override=7)
    with pytest.raises(RuntimeError, match="Yahoo reports 7"):
        ye.fetch_day(client, date(2024, 5, 1))


def _raw(rows, day="2024-05-01"):
    df = pd.DataFrame(rows)
    df["query_day"] = pd.Timestamp(day)
    df["observed_at"] = pd.Timestamp("2026-12-02T05:00:00Z")
    return df


def test_timing_and_availability_follow_et_clock_and_trading_calendar():
    ev = ye.normalize(_raw([
        _row("PRE", "2024-05-01T11:00:00.000Z"),           # 07:00 EDT  -> bmo, known same day
        _row("MID", "2024-05-01T16:00:00.000Z"),           # 12:00 EDT  -> intraday, next session
        _row("AMC", "2024-05-01T20:05:00.000Z"),           # 16:05 EDT  -> amc, next session
        _row("WIN", "2024-01-24T12:30:00.000Z"),           # 07:30 EST  -> bmo (winter offset)
        _row("FRI", "2024-05-03T20:05:00.000Z"),           # Friday amc -> Monday
        _row("TNS", "2024-05-01T10:00:00.000Z", "TNS"),    # placeholder time -> unknown, next session
        _row("BMO", "2024-05-01T10:00:00.000Z", "BMO"),
        _row("HOL", "2024-07-03T17:30:00.000Z"),           # 13:30 EDT on a 13:00 half-day -> amc
        _row("XMS", "2024-12-25T13:00:00.000Z", "BMO"),    # bmo on a holiday -> next session
    ]))
    got = ev.set_index("ticker")
    assert got.loc["PRE", "timing"] == "bmo" and got.loc["PRE", "available_date"] == pd.Timestamp("2024-05-01")
    assert got.loc["MID", "timing"] == "intraday" and got.loc["MID", "available_date"] == pd.Timestamp("2024-05-02")
    assert got.loc["AMC", "timing"] == "amc" and got.loc["AMC", "available_date"] == pd.Timestamp("2024-05-02")
    assert got.loc["WIN", "timing"] == "bmo"
    assert got.loc["FRI", "available_date"] == pd.Timestamp("2024-05-06")
    assert got.loc["TNS", "timing"] == "unknown" and got.loc["TNS", "available_date"] == pd.Timestamp("2024-05-02")
    assert got.loc["BMO", "available_date"] == pd.Timestamp("2024-05-01")
    assert got.loc["HOL", "timing"] == "amc"
    assert got.loc["XMS", "available_date"] == pd.Timestamp("2024-12-26")
    assert (got["report_date"] == pd.to_datetime(got["report_ts"].dt.tz_convert("America/New_York").dt.date)).all()


def test_report_date_is_the_new_york_date_not_the_utc_date():
    ev = ye.normalize(_raw([_row("LATE", "2024-05-02T00:30:00.000Z")], day="2024-05-02"))  # 20:30 EDT on 05-01
    assert ev.loc[0, "report_date"] == pd.Timestamp("2024-05-01")
    assert ev.loc[0, "timing"] == "amc" and ev.loc[0, "available_date"] == pd.Timestamp("2024-05-02")


def test_merge_replaces_refetched_days_only():
    old = ye.normalize(_raw([_row("MOVED", "2026-12-10T21:00:00.000Z")], day="2026-12-10"))
    keep = ye.normalize(_raw([_row("KEEP", "2026-11-02T21:00:00.000Z")], day="2026-11-02"))
    prior = pd.concat([old, keep], ignore_index=True)
    new = ye.normalize(_raw([_row("MOVED", "2026-12-12T21:00:00.000Z")], day="2026-12-12"))
    out = ye.merge_events(prior, new, [date(2026, 12, 10), date(2026, 12, 11), date(2026, 12, 12)])
    assert sorted(out["ticker"]) == ["KEEP", "MOVED"]
    assert out.set_index("ticker").loc["MOVED", "report_date"] == pd.Timestamp("2026-12-12")


def test_run_window_writes_immutable_raw_and_merges(tmp_path):
    client = FakeClient({date(2026, 12, 1): [_row("AAA", "2026-12-01T21:05:00.000Z", act=1.2)],
                         date(2026, 12, 3): [_row("BBB", "2026-12-03T12:00:00.000Z", "BMO")]})
    now = datetime(2026, 12, 2, 5, 0, tzinfo=timezone.utc)
    kw = dict(label="snapshot", raw_dir=tmp_path / "raw", events_path=tmp_path / "ev.parquet", throttle=0, now=now)
    ye.run_window(client, date(2026, 12, 1), date(2026, 12, 3), **kw)
    raws = list((tmp_path / "raw").glob("*.parquet"))
    assert [p.name for p in raws] == ["20261202T050000Z_snapshot_2026-12-01_2026-12-03.parquet"]
    assert list(pd.read_parquet(raws[0]).columns) == ye.RAW_COLUMNS
    ev = ye.load_yahoo_earnings(tmp_path / "ev.parquet")
    assert sorted(ev["ticker"]) == ["AAA", "BBB"] and list(ev.columns) == ye.EVENT_COLUMNS
    with pytest.raises(FileExistsError):
        ye.run_window(client, date(2026, 12, 1), date(2026, 12, 3), **kw)


def test_failed_day_writes_nothing(tmp_path):
    client = FakeClient({date(2026, 12, 1): [_row("AAA", "2026-12-01T21:05:00.000Z")]}, total_override=3)
    with pytest.raises(RuntimeError):
        ye.run_window(client, date(2026, 12, 1), date(2026, 12, 2), label="snapshot", raw_dir=tmp_path / "raw",
                      events_path=tmp_path / "ev.parquet", throttle=0)
    assert not (tmp_path / "raw").exists() and not (tmp_path / "ev.parquet").exists()


def test_backfill_month_windows_and_skip_existing(tmp_path):
    assert ye._month_windows(date(2024, 1, 15), date(2024, 3, 2)) == [
        (date(2024, 1, 15), date(2024, 1, 31)), (date(2024, 2, 1), date(2024, 2, 29)), (date(2024, 3, 1), date(2024, 3, 2))]
    client = FakeClient({})
    kw = dict(raw_dir=tmp_path / "raw", events_path=tmp_path / "ev.parquet", throttle=0)
    assert ye.backfill(client, date(2024, 1, 30), date(2024, 2, 2), **kw) == 2
    assert ye.backfill(client, date(2024, 1, 30), date(2024, 2, 2), skip_existing=True, **kw) == 0


def test_to_calendar_feeds_add_earnings_features():
    ev = ye.normalize(_raw([_row("AAA", "2024-05-01T20:05:00.000Z", est=1.0, act=1.1)]))
    cal = ye.to_calendar(ev)
    assert {"ticker", "date", "eps_estimate", "reported_eps", "available_date"} <= set(cal.columns)
    frame = pd.DataFrame({"ticker": ["AAA", "AAA"], "date": pd.to_datetime(["2024-04-29", "2024-05-03"])})
    out = add_earnings_features(frame, calendar=cal)
    assert out["days_to_earnings"].tolist()[0] == 2.0
    assert out["days_since_earnings"].tolist()[1] == 2.0


# ── as-of features (meta-ranker-retrain@2) ────────────────────────────────────

def _events(rows):
    return ye.normalize(_raw(rows))


def _spine(ticker, *stamps):
    return pd.DataFrame({"ticker": ticker, "timestamp": pd.to_datetime(list(stamps)).tz_localize("America/New_York")})


def test_asof_after_close_report_is_pending_at_the_close_and_before_open_has_happened():
    ev = _events([_row("AMC", "2024-02-01T21:05:00.000Z"), _row("AMC", "2023-11-15T21:05:00.000Z"),
                  _row("BMO", "2024-02-01T12:00:00.000Z"), _row("BMO", "2023-11-01T12:00:00.000Z")])
    spine = pd.concat([_spine("AMC", "2024-02-01 16:00", "2024-02-02 16:00"),
                       _spine("BMO", "2024-02-01 16:00")], ignore_index=True)
    f = ye.earnings_features_asof(spine, ev)
    amc_day, amc_next, bmo_day = f.iloc[0], f.iloc[1], f.iloc[2]
    assert amc_day["days_to_earnings"] == 0 and amc_day["days_since_earnings"] == 78   # previous quarter
    assert amc_day["is_pre_earnings_3d"] == 1 and amc_day["is_post_earnings_3d"] == 0 and amc_day["is_earnings_today"] == 1
    assert amc_next["days_since_earnings"] == 1 and amc_next["is_post_earnings_3d"] == 1
    assert bmo_day["days_since_earnings"] == 0 and np.isnan(bmo_day["days_to_earnings"])  # next one > 90 days away
    assert bmo_day["is_post_earnings_3d"] == 1 and bmo_day["is_earnings_today"] == 1


def test_asof_report_at_the_decision_minute_or_late_evening_is_still_pending():
    ev = _events([_row("AT16", "2024-05-01T20:00:00.000Z"),        # 16:00 EDT exactly
                  _row("LATE", "2024-05-02T00:30:00.000Z")], )      # 20:30 EDT on 05-01 (UTC date 05-02)
    f = ye.earnings_features_asof(pd.concat([_spine("AT16", "2024-05-01 16:00"), _spine("LATE", "2024-05-01 16:00")],
                                            ignore_index=True), ev)
    assert f["days_to_earnings"].tolist() == [0.0, 0.0] and f["is_earnings_today"].tolist() == [1.0, 1.0]
    assert f["days_since_earnings"].isna().all()


def test_asof_unknown_time_counts_from_the_next_session_open():
    ev = _events([_row("TNS", "2024-05-03T10:00:00.000Z", "TNS")])   # Friday, time not supplied
    f = ye.earnings_features_asof(_spine("TNS", "2024-05-03 16:00", "2024-05-06 09:30", "2024-05-06 10:00"), ev)
    assert f["days_to_earnings"].tolist()[:2] == [0.0, 0.0]          # pending through Monday's open minute
    assert f["days_since_earnings"].tolist()[2] == 3.0                # known after Monday's open


def test_asof_without_events_gives_empty_features_and_requires_timestamps():
    f = ye.earnings_features_asof(_spine("AAA", "2024-05-01 16:00"), ye.normalize(pd.DataFrame()))
    assert f["days_to_earnings"].isna().all() and (f["is_earnings_today"] == 0).all()
    bad = pd.DataFrame({"ticker": ["AAA"], "timestamp": [pd.NaT]})
    with pytest.raises(ValueError):
        ye.earnings_features_asof(bad, _events([_row("AAA", "2024-05-01T21:05:00.000Z")]))


def test_supplement_fills_only_missing_reports_as_untimed():
    ev = _events([_row("AAA", "2024-02-01T21:05:00.000Z")])
    extra = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB"],
                          "event_date": pd.to_datetime(["2024-02-02", "2023-11-01", "2024-03-01"])})
    out = ye.supplement_events(ev, extra, source="yf")
    added = out[out["source"] == "yf"].sort_values("report_date")
    assert list(zip(added["ticker"], added["report_date"].dt.date.astype(str))) == [("AAA", "2023-11-01"), ("BBB", "2024-03-01")]
    assert (added["timing"] == "unknown").all()
    f = ye.earnings_features_asof(_spine("AAA", "2023-11-01 16:00", "2023-11-02 16:00"), out)
    assert f["days_to_earnings"].tolist()[0] == 0 and f["days_since_earnings"].tolist()[1] == 1
