from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from scripts.stream_recorder import futures_bars as fb
from scripts.stream_recorder.futures import (
    FUTURES_ROOTS,
    MARKET_INDICES,
    active_contracts,
    calendar_contracts,
    next_quarterly,
    split_contract,
)
from scripts.stream_recorder.schwab_book_recorder import Recorder

ET = ZoneInfo("America/New_York")


def test_split_and_next_quarterly():
    assert split_contract("/ESZ26") == ("/ES", "Z", 26)
    assert split_contract("/SR3H27") == ("/SR3", "H", 27)
    assert split_contract("/6EZ26") == ("/6E", "Z", 26)
    assert next_quarterly("/ESZ26") == "/ESH27"
    assert next_quarterly("/NQH27") == "/NQM27"
    assert next_quarterly("/ESZ99") == "/ESH00"
    with pytest.raises(ValueError):
        next_quarterly("/CLF27")  # monthly contract
    with pytest.raises(ValueError):
        split_contract("/ES")


def test_active_contracts_does_not_confuse_micro_and_mini():
    quotes = {"/MESZ26": {}, "/ESZ26": {}, "/NQZ26": {}, "errors": {"invalidSymbols": ["/VX"]}}
    assert active_contracts(quotes, ("/ES", "/NQ")) == {"/ES": "/ESZ26", "/NQ": "/NQZ26"}


class _Resp:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(self.status_code)

    def json(self):
        return self.body


def test_calendar_contracts_front_and_next_and_fails_on_missing_root():
    class Client:
        def get_quotes(self, symbols):
            return _Resp({"/ESZ26": {}, "/NQZ26": {}})

    assert calendar_contracts(Client(), ("/ES", "/NQ")) == ["/ESZ26", "/ESH27", "/NQZ26", "/NQH27"]
    with pytest.raises(RuntimeError):
        calendar_contracts(Client(), ("/ES", "/RTY"))


def test_universe_has_no_duplicates_or_symbols_schwab_refused():
    assert len(set(FUTURES_ROOTS)) == len(FUTURES_ROOTS)
    assert len(set(MARKET_INDICES)) == len(MARKET_INDICES)
    refused = {"/DX", "/VX", "/VXM", "$ADDQ", "$VOLDQ"}  # invalidSymbols from Schwab /quotes, 2026-12-07
    assert not refused & set(FUTURES_ROOTS + MARKET_INDICES)


def test_recorder_tracks_futures_and_index_symbols(tmp_path):
    r = Recorder(["SPY"], ["/ES", "/CL"], root=tmp_path / "rec", status_path=tmp_path / "status.json",
                 indices=["$TICK", "$ADD"])
    r.writer.background = False
    r.futures_contracts = ["/ESZ26", "/ESH27"]
    r.on_message("LEVELONE_FUTURES", {"timestamp": 1, "content": [{"key": "/ES"}, {"key": "/ESZ26"}]})
    r.on_message("LEVELONE_EQUITIES", {"timestamp": 1, "content": [{"key": "SPY"}, {"key": "$TICK"}]})
    r.write_status()
    status = json.loads((tmp_path / "status.json").read_text())
    assert set(status["symbols_last_seen"]) == {"/ES", "/ESZ26", "$TICK"}
    assert status["symbols_never_seen"] == ["/CL", "/ESH27", "$ADD"]
    assert status["indices"] == ["$TICK", "$ADD"] and status["futures_contracts"] == ["/ESZ26", "/ESH27"]


def _candle(ts_et: datetime, close=1.0):
    ms = int(ts_et.timestamp() * 1000)
    return {"open": close, "high": close, "low": close, "close": close, "volume": 1, "datetime": ms}


FETCHED = datetime(2026, 12, 7, 21, 0, tzinfo=timezone.utc)


def test_candles_frame_et_date_and_conflicts():
    late = datetime(2026, 12, 6, 23, 59, tzinfo=ET)  # Sunday evening ET = Monday UTC
    df = fb.candles_frame([_candle(late), _candle(late)], "/ES", "/ESZ26", FETCHED)
    assert len(df) == 1 and df.loc[0, "et_date"] == date(2026, 12, 6)
    with pytest.raises(ValueError):
        fb.candles_frame([_candle(late, 1.0), _candle(late, 2.0)], "/ES", "/ESZ26", FETCHED)


def test_complete_days_keeps_finished_days_and_drops_edge_day_only_for_old_starts():
    now = datetime(2026, 12, 7, 16, 45, tzinfo=ET)  # Monday nightly
    bars = [_candle(datetime(2026, 12, 4, 10, 0, tzinfo=ET)), _candle(datetime(2026, 12, 6, 18, 0, tzinfo=ET)),
            _candle(datetime(2026, 12, 7, 10, 0, tzinfo=ET))]
    df = fb.candles_frame(bars, "/ES", "/ESZ26", FETCHED)
    # recent start (Saturday after Friday's file): Sunday evening is a whole day; today is not finished
    assert sorted(fb.complete_days(df, date(2026, 12, 5), now)) == [date(2026, 12, 4), date(2026, 12, 6)]
    # first run, 50 days back: the earliest returned day may be cut by the rolling window
    assert sorted(fb.complete_days(df, date(2026, 10, 18), now)) == [date(2026, 12, 6)]
    # just after midnight the previous day is not yet settled
    assert date(2026, 12, 6) not in fb.complete_days(df, date(2026, 12, 5), datetime(2026, 12, 7, 0, 10, tzinfo=ET))


def test_write_day_never_overwrites(tmp_path):
    df = pd.DataFrame({"a": [1]})
    assert fb.write_day(tmp_path, date(2026, 12, 4), df)
    assert not fb.write_day(tmp_path, date(2026, 12, 4), pd.DataFrame({"a": [2]}))
    assert pd.read_parquet(tmp_path / "2026-12-04.parquet")["a"].tolist() == [1]


class _HistClient:
    """Serves one bar at 10:00 ET on every weekday in the requested window."""

    def __init__(self, cap=False):
        self.calls, self.cap = [], cap

    def get_price_history_every_minute(self, symbol, *, start_datetime, end_datetime, need_extended_hours_data):
        self.calls.append((start_datetime, end_datetime))
        if self.cap:
            return _Resp({"symbol": symbol, "candles": [{}] * 40_000})
        d, out = start_datetime.date(), []
        while datetime.combine(d, datetime.min.time(), ET) <= end_datetime:
            if d.weekday() < 5:
                out.append(_candle(datetime(d.year, d.month, d.day, 10, 0, tzinfo=ET)))
            d += timedelta(days=1)
        return _Resp({"symbol": "/ESZ26" if symbol == "/ES" else symbol, "candles": out})


def test_fetch_minutes_pages_in_windows_and_refuses_capped_responses(monkeypatch):
    monkeypatch.setattr(fb, "REQUEST_SLEEP", 0)
    client = _HistClient()
    candles, contract = fb.fetch_minutes(client, "/ES", date(2026, 11, 1), date(2026, 12, 1))
    assert contract == "/ESZ26" and len(client.calls) == 3
    assert all(a < b for a, b in client.calls)
    assert len({c["datetime"] for c in candles}) == len(candles) == 21  # weekdays in November 2026
    with pytest.raises(RuntimeError):
        fb.fetch_minutes(_HistClient(cap=True), "/ES", date(2026, 11, 1), date(2026, 11, 5))


def test_archive_symbol_backfills_then_resumes_after_latest_day(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "REQUEST_SLEEP", 0)
    client = _HistClient()
    first = fb.archive_symbol(client, "/ES", tmp_path, datetime(2026, 12, 4, 16, 45, tzinfo=ET))
    files = sorted(p.stem for p in (tmp_path / "futures" / "ES").glob("*.parquet"))
    assert first["written"] == len(files) and files[-1] == "2026-12-03"
    assert files[0] > (date(2026, 12, 4) - timedelta(days=fb.LOOKBACK_DAYS)).isoformat()  # edge day dropped
    client.calls.clear()
    again = fb.archive_symbol(client, "/ES", tmp_path, datetime(2026, 12, 7, 16, 45, tzinfo=ET))
    assert again["written"] == 1 and again["last_day"] == "2026-12-04"  # Friday; weekend had no bars
    assert client.calls[0][0].date() == date(2026, 12, 4)
    row = pd.read_parquet(tmp_path / "futures" / "ES" / "2026-12-04.parquet").iloc[0]
    assert row["contract_at_fetch"] == "/ESZ26" and row["symbol"] == "/ES"


def test_archive_symbol_fails_loudly_on_empty_history(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "REQUEST_SLEEP", 0)

    class Empty(_HistClient):
        def get_price_history_every_minute(self, symbol, **kw):
            return _Resp({"symbol": symbol, "candles": []})

        def get_price_history_every_day(self, symbol, **kw):
            return _Resp({"symbol": symbol, "candles": []})

    with pytest.raises(RuntimeError, match="no minute bars"):
        fb.archive_symbol(Empty(), "$TICKQ", tmp_path, datetime(2026, 12, 7, 16, 45, tzinfo=ET))
    # an archived symbol over a weekend: nothing to write, not a failure
    fb.write_day(tmp_path / "indices" / "TICK", date(2026, 12, 4), pd.DataFrame({"a": [1]}))
    out = fb.archive_symbol(Empty(), "$TICK", tmp_path, datetime(2026, 12, 7, 1, 0, tzinfo=ET))
    assert out["written"] == 0 and "weekend" in out["note"]
    with pytest.raises(RuntimeError, match="no daily bars"):
        fb.snapshot_daily(Empty(), "$TICKQ", tmp_path, date(2026, 12, 7))
    assert [p.stem for p in tmp_path.rglob("*.parquet")] == ["2026-12-04"]


def test_snapshot_daily_drops_the_forming_day(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "REQUEST_SLEEP", 0)
    ct = ZoneInfo("America/Chicago")
    today = datetime.now(ct).date()
    stamps = [datetime.combine(today - timedelta(days=1), datetime.min.time(), ct),
              datetime.combine(today, datetime.min.time(), ct)]

    class Daily:
        def get_price_history_every_day(self, symbol, **kw):
            return _Resp({"symbol": "/ESZ26", "candles": [_candle(t) for t in stamps]})

    out = fb.snapshot_daily(Daily(), "/ES", tmp_path, today)
    df = pd.read_parquet(tmp_path / today.isoformat() / "futures" / "ES.parquet")
    assert out["bars"] == 1 and df["bar_date_ct"].tolist() == [today - timedelta(days=1)]
