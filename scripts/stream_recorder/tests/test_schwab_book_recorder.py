from __future__ import annotations

import gzip
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from scripts.stream_recorder.schwab_book_recorder import (
    DayWriter,
    Recorder,
    compress_day,
    compress_finished_days,
    et_day,
    needs_relogin,
    record_line,
)

ET = ZoneInfo("America/New_York")


def _ns(y, mo, d, h, mi, tz=ET) -> int:
    return int(datetime(y, mo, d, h, mi, tzinfo=tz).timestamp() * 1e9)


def test_et_day_uses_new_york_date_not_utc():
    # 23:30 ET on Dec 2 is 04:30 UTC on Dec 3: the file belongs to Dec 2's session.
    assert et_day(_ns(2026, 12, 2, 23, 30)) == "2026-12-02"
    assert et_day(_ns(2026, 12, 3, 0, 1)) == "2026-12-03"


def test_record_line_round_trips_content():
    msg = {"service": "NASDAQ_BOOK", "timestamp": 1796258867818,
           "content": [{"key": "SPY", "BIDS": [{"BID_PRICE": 736.16, "TOTAL_VOLUME": 480}]}]}
    rec = json.loads(record_line("NASDAQ_BOOK", msg, 123))
    assert rec == {"recv_ns": 123, "service": "NASDAQ_BOOK", "timestamp": 1796258867818, "content": msg["content"]}


def test_day_writer_rolls_over_and_gzips_previous_day(tmp_path):
    w = DayWriter(tmp_path, compress_in_background=False)
    w.write("NYSE_BOOK", '{"a":1}', _ns(2026, 12, 2, 15, 0))
    w.write("NYSE_BOOK", '{"a":2}', _ns(2026, 12, 2, 15, 1))
    w.write("NYSE_BOOK", '{"a":3}', _ns(2026, 12, 3, 9, 30))
    w.close()
    old = tmp_path / "2026-12-02" / "NYSE_BOOK.jsonl.gz"
    assert old.exists() and not (tmp_path / "2026-12-02" / "NYSE_BOOK.jsonl").exists()
    assert gzip.open(old, "rt").read().splitlines() == ['{"a":1}', '{"a":2}']
    assert (tmp_path / "2026-12-03" / "NYSE_BOOK.jsonl").read_text().splitlines() == ['{"a":3}']


def test_compress_never_overwrites_existing_gz(tmp_path):
    day = tmp_path / "2026-12-01"
    day.mkdir()
    (day / "X.jsonl").write_text("new\n")
    with gzip.open(day / "X.jsonl.gz", "wt") as fh:
        fh.write("original\n")
    assert compress_day(day) == []
    assert gzip.open(day / "X.jsonl.gz", "rt").read() == "original\n"
    assert (day / "X.jsonl").read_text() == "new\n"


def test_startup_compresses_only_finished_days(tmp_path):
    for d in ("2026-12-01", "2026-12-02"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "S.jsonl").write_text("x\n")
    compress_finished_days(tmp_path, "2026-12-02")
    assert (tmp_path / "2026-12-01" / "S.jsonl.gz").exists()
    assert (tmp_path / "2026-12-02" / "S.jsonl").exists()


def test_needs_relogin_daily_and_when_stale_in_market_window():
    login = datetime(2026, 12, 2, 9, 0, tzinfo=ET)
    mono = time.monotonic()
    assert needs_relogin(datetime(2026, 12, 3, 3, 31, tzinfo=ET), login, mono, mono, True) == "daily relogin"
    assert needs_relogin(datetime(2026, 12, 2, 10, 0, tzinfo=ET), login, mono, mono + 30, True) is None
    assert "no messages" in needs_relogin(datetime(2026, 12, 2, 10, 0, tzinfo=ET), login, mono, mono + 601, True)
    # silence is normal overnight and on holidays
    assert needs_relogin(datetime(2026, 12, 2, 22, 0, tzinfo=ET), login, mono, mono + 5000, True) is None
    holiday_login = datetime(2026, 12, 25, 3, 31, tzinfo=ET)
    assert needs_relogin(datetime(2026, 12, 25, 11, 0, tzinfo=ET), holiday_login, mono, mono + 5000, False) is None


def test_recorder_counts_and_status(tmp_path):
    r = Recorder(["SPY"], ["/ES"], root=tmp_path / "rec", status_path=tmp_path / "status.json")
    r.writer.background = False
    r.on_message("LEVELONE_EQUITIES", {"timestamp": 1, "content": [{"key": "SPY"}]})
    r.writer.flush()
    r.write_status()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["messages_today"]["LEVELONE_EQUITIES"] == 1
    assert status["last_message_at"]["LEVELONE_EQUITIES"] is not None
    files = list((tmp_path / "rec").glob("*/LEVELONE_EQUITIES.jsonl"))
    assert len(files) == 1 and json.loads(files[0].read_text())["content"] == [{"key": "SPY"}]


def test_main_writes_own_pid_file_and_removes_it_on_exit(tmp_path, monkeypatch):
    import os
    import sys

    import scripts.stream_recorder.schwab_book_recorder as rec

    seen = {}

    def fake_run_forever(self):
        seen["pid_file"] = (tmp_path / "rec.pid").read_text().strip()

    monkeypatch.setattr(rec.Recorder, "run_forever", fake_run_forever)
    monkeypatch.setattr(rec.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["rec", "--out", str(tmp_path / "out"), "--pid-file", str(tmp_path / "rec.pid")])
    rec.main()
    assert seen["pid_file"] == str(os.getpid())
    assert not (tmp_path / "rec.pid").exists()


def _chain(spot, expiries, strikes):
    def side(kind):
        return {f"{e}:3": {f"{k:.1f}": [{"symbol": f"QQQ   {e[2:4]}{e[5:7]}{e[8:]}{kind}{int(k * 1000):08d}"}]
                           for k in strikes} for e in expiries}
    return {"underlyingPrice": spot, "callExpDateMap": side("C"), "putExpDateMap": side("P")}


def test_option_selection_takes_nearest_strikes_in_nearest_expiries():
    from datetime import date

    from scripts.stream_recorder.schwab_book_recorder import select_option_contracts

    chain = _chain(100.4, ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"], [97, 98, 99, 100, 101, 102, 103])

    symbols = select_option_contracts(chain, strikes_each_side=2, expirations=2, today=date(2026, 12, 7))

    assert len(symbols) == 16  # 2 expiries x 4 strikes x call/put
    assert {s[6:12] for s in symbols} == {"261207", "261208"}  # the expired 12-04 is skipped
    assert {int(s[13:]) / 1000 for s in symbols} == {99.0, 100.0, 101.0, 102.0}


def test_option_refresh_keeps_accepted_chunks_and_records_the_refusal(monkeypatch):
    import asyncio

    import scripts.stream_recorder.schwab_book_recorder as rec

    class Stream:
        def __init__(self):
            self.subscribed, self.calls = [], []

        async def level_one_option_subs(self, symbols, fields=None):
            self.calls.append(("SUBS", len(symbols)))
            self.subscribed = list(symbols)

        async def level_one_option_add(self, symbols, fields=None):
            self.calls.append(("ADD", len(symbols)))
            if len(self.subscribed) + len(symbols) > 500:
                raise RuntimeError("REACHED_SYMBOL_LIMIT")
            self.subscribed += symbols

        async def level_one_option_unsubs(self, symbols):
            self.calls.append(("UNSUBS", len(symbols)))
            self.subscribed = [s for s in self.subscribed if s not in set(symbols)]

    recorder = rec.Recorder([], [], option_underlyings=["QQQ"])
    stream = Stream()
    monkeypatch.setattr(recorder, "_choose_option_symbols", lambda client: ([f"S{i}" for i in range(700)], set()))

    asyncio.run(recorder.refresh_options(stream, None, first=True))

    assert stream.calls == [("SUBS", 250), ("ADD", 250), ("ADD", 200)]
    assert recorder.option_status["subscribed"] == 500 and recorder.option_status["refused_at"] == 700
    assert recorder.option_symbols == stream.subscribed

    monkeypatch.setattr(recorder, "_choose_option_symbols", lambda client: ([f"S{i}" for i in range(100, 550)], set()))
    asyncio.run(recorder.refresh_options(stream, None, first=False))

    assert stream.calls[3:] == [("UNSUBS", 100), ("ADD", 50)]
    assert sorted(recorder.option_symbols) == sorted(stream.subscribed) and len(stream.subscribed) == 450


def test_option_refresh_holds_streamed_contracts_inside_the_wider_band(monkeypatch):
    """Price drift must not churn the edge strikes: held contracts stay, up to the symbol cap."""
    import asyncio

    import scripts.stream_recorder.schwab_book_recorder as rec

    class Stream:
        def __init__(self):
            self.subscribed = []

        async def level_one_option_subs(self, symbols, fields=None):
            self.subscribed = list(symbols)

        async def level_one_option_add(self, symbols, fields=None):
            self.subscribed += symbols

        async def level_one_option_unsubs(self, symbols):
            self.subscribed = [s for s in self.subscribed if s not in set(symbols)]

    recorder = rec.Recorder([], [], option_underlyings=["QQQ"], option_max=7)
    stream = Stream()
    monkeypatch.setattr(recorder, "_choose_option_symbols", lambda client: (["A", "B", "C", "D"], {"A", "B", "C", "D"}))
    asyncio.run(recorder.refresh_options(stream, None, first=True))

    # price moved: the core is now C..F; A and B are still inside the wider band, but only one fits under the cap
    monkeypatch.setattr(recorder, "_choose_option_symbols",
                        lambda client: (["C", "D", "E", "F", "G", "H"], set("ABCDEFGHIJ")))
    asyncio.run(recorder.refresh_options(stream, None, first=False))
    assert recorder.option_symbols == ["A", "C", "D", "E", "F", "G", "H"] and stream.subscribed == recorder.option_symbols

    # once a held contract leaves the wider band it is dropped
    monkeypatch.setattr(recorder, "_choose_option_symbols", lambda client: (["C", "D", "E", "F"], set("CDEFG")))
    asyncio.run(recorder.refresh_options(stream, None, first=False))
    assert sorted(recorder.option_symbols) == ["C", "D", "E", "F", "G"]


def test_option_choice_returns_the_core_and_a_two_strike_wider_band():
    from datetime import date, timedelta

    import scripts.stream_recorder.schwab_book_recorder as rec

    # an expiry after today: the chooser drops expired ones (a fixed 2026-12-08 broke this test from 12-09)
    chain = _chain(100.4, [(date.today() + timedelta(days=3)).isoformat()], list(range(90, 111)))

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return chain

    class Client:
        def __init__(self):
            self.strike_counts = []

        def get_option_chain(self, underlying, *, from_date, to_date, strike_count):
            self.strike_counts.append(strike_count)
            return Response()

    recorder = rec.Recorder([], [], option_underlyings=["QQQ"], option_strikes=2)
    recorder.plan_options()
    client = Client()
    chosen, band = recorder._choose_option_symbols(client)
    assert client.strike_counts == [2 * (2 + rec.OPTION_KEEP_EXTRA_STRIKES) + 4]
    assert {int(s[13:]) / 1000 for s in chosen} == {99.0, 100.0, 101.0, 102.0}
    assert {int(s[13:]) / 1000 for s in band} == {97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0}
    assert set(chosen) <= band


def test_ranked_names_follow_median_near_week_volume_and_skip_the_fixed_list(tmp_path):
    import pandas as pd

    from scripts.stream_recorder.schwab_book_recorder import Recorder, rank_option_names

    for day, mu in (("20261203", 900), ("20261204", 100)):
        (tmp_path / day).mkdir()
        pd.DataFrame({"symbol": ["SPY", "MU", "INTC", "MU"], "scope": ["daily_week", "daily_week", "daily_week", "two_months"],
                      "total_option_volume": [10_000, mu, 400, 99_999]}).to_parquet(tmp_path / day / "dealer_level_summary.parquet")

    assert rank_option_names(tmp_path, count=5, exclude={"SPY"}) == ["MU", "INTC"]  # MU median 500 > INTC 400

    recorder = Recorder([], [], option_underlyings=["SPY"], option_ranked=1, snapshot_root=tmp_path)
    recorder.plan_options()
    assert recorder.option_plan == [("SPY", 10, 2), ("MU", 6, 1)]

    broken = Recorder([], [], option_underlyings=["SPY"], option_ranked=5, snapshot_root=tmp_path / "missing")
    broken.plan_options()
    assert broken.option_plan == [("SPY", 10, 2)] and broken.option_status["errors"]


def test_late_option_command_failures_do_not_drop_the_stream():
    from scripts.stream_recorder.schwab_book_recorder import is_late_option_response

    class Late(Exception):
        def __init__(self, service):
            self.response = {"response": [{"service": service, "command": "ADD", "content": {"code": 24}}]}

    assert is_late_option_response(Late("LEVELONE_OPTIONS"))
    assert not is_late_option_response(Late("NASDAQ_BOOK"))
    assert not is_late_option_response(RuntimeError("socket closed"))


def test_failed_connection_reloads_the_token_file_next_time(tmp_path, monkeypatch):
    import scripts.stream_recorder.schwab_book_recorder as rec
    from core.API.Schwab_API import schwab_client

    monkeypatch.setattr(schwab_client, "_cached_client", object())  # a client holding a dead refresh token

    async def failing_run_once(self):
        raise RuntimeError("invalid_grant")

    monkeypatch.setattr(rec.Recorder, "run_once", failing_run_once)
    monkeypatch.setattr(rec.STOP, "wait", lambda seconds: rec.STOP.set())
    try:
        Recorder(["SPY"], ["/ES"], root=tmp_path / "rec", status_path=tmp_path / "status.json").run_forever()
    finally:
        rec.STOP.clear()
    assert schwab_client._cached_client is None


def test_option_stream_check_matches_big_prints_on_exchange_trade_time(tmp_path):
    """A print counts as caught by the first event at or after its exchange time, whatever the local clock says."""
    import json
    from datetime import datetime, timezone

    from scripts.stream_recorder.check_option_stream import check
    from UI.amethyst_live_flow import LiveOptionFlow

    now = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
    base = int(now.timestamp() * 1000) - 600_000
    key = "QQQ   261207C00655000"

    def line(recv_ms, **item):
        return json.dumps({"recv_ns": recv_ms * 1_000_000, "content": [{"key": key, **item}]})

    (tmp_path / "2026-12-07").mkdir()
    (tmp_path / "2026-12-07" / "LEVELONE_OPTIONS.jsonl").write_text("\n".join([
        line(base, TOTAL_VOLUME=0, LAST_PRICE=2.0, OPEN_INTEREST=10),
        # received 800 ms "before" its exchange time: the local clock lags; the old 0-10 s window missed this
        line(base + 1_000, TOTAL_VOLUME=500, LAST_PRICE=2.0, LAST_SIZE=500, TRADE_TIME_MILLIS=base + 1_800),
        line(base + 5_000, TOTAL_VOLUME=520, LAST_PRICE=2.0, LAST_SIZE=20, TRADE_TIME_MILLIS=base + 5_000),
    ]) + "\n")
    flow = LiveOptionFlow(root=tmp_path, status_path=tmp_path / "none.json", clock=lambda: now)
    flow.query(symbol="QQQ")
    prints = {key.replace(" ", ""): [(base + 1_800, 2.0, 500), (base + 4_000, 2.0, 400)] + [(base, 0.1, 1)] * 150}

    out = check(flow, prints, "QQQ")

    assert out["big_prints"] == 2  # the 500-lot is caught; the 400-lot's first event after it holds only 20
    assert out["caught"] == 0.5 and out["exact"] == 0.5


def test_pinned_names_follow_the_fixed_list_and_use_up_ranked_slots(tmp_path):
    import pandas as pd

    from scripts.stream_recorder.schwab_book_recorder import Recorder

    for day in ("20261203", "20261204"):
        (tmp_path / day).mkdir()
        pd.DataFrame({"symbol": ["SPY", "MU", "INTC", "AMD"], "scope": ["daily_week"] * 4,
                      "total_option_volume": [10_000, 900, 400, 300]}).to_parquet(tmp_path / day / "dealer_level_summary.parquet")

    # SPY is already fixed, so only NOK and MU are pinned; they take two of the three ranked slots, and MU is not
    # ranked a second time.
    recorder = Recorder([], [], option_underlyings=["SPY"], option_ranked=3, option_pinned=["SPY", "NOK", "MU"],
                        snapshot_root=tmp_path)
    recorder.plan_options()
    assert recorder.option_plan == [("SPY", 10, 2), ("NOK", 6, 1), ("MU", 6, 1), ("INTC", 6, 1)]

    # Pinned names stream even with ranking off or the snapshots missing.
    for ranked, root in ((0, tmp_path), (5, tmp_path / "missing")):
        other = Recorder([], [], option_underlyings=["SPY"], option_ranked=ranked, option_pinned=["XLF"],
                         snapshot_root=root)
        other.plan_options()
        assert other.option_plan[:2] == [("SPY", 10, 2), ("XLF", 6, 1)]


def test_status_lists_pinned_and_ranked_names_separately(tmp_path):
    import json

    from scripts.stream_recorder.schwab_book_recorder import Recorder

    recorder = Recorder([], [], root=tmp_path, status_path=tmp_path / "status.json", option_underlyings=["SPY"],
                        option_pinned=["NOK"])
    recorder.option_plan = [("SPY", 10, 2), ("NOK", 6, 1), ("MU", 6, 1)]
    recorder.write_status()

    options = json.loads((tmp_path / "status.json").read_text())["options"]
    assert (options["pinned_names"], options["ranked_names"]) == (["NOK"], ["MU"])


def test_every_extended_hours_option_underlier_is_streamed_by_default():
    from scripts.stream_recorder.schwab_book_recorder import DEFAULT_EQUITIES, EXTENDED_HOURS_OPTION_NAMES

    assert len(set(EXTENDED_HOURS_OPTION_NAMES)) == len(EXTENDED_HOURS_OPTION_NAMES) == 29
    assert {"NOK", "XLF"} <= set(EXTENDED_HOURS_OPTION_NAMES) - set(DEFAULT_EQUITIES)


def test_option_contracts_are_rechosen_from_before_the_early_session_to_the_after_hours_close():
    from datetime import datetime

    from scripts.stream_recorder.schwab_book_recorder import ET, in_option_refresh_window

    def at(hhmm: str, trading_day: bool = True) -> bool:
        return in_option_refresh_window(datetime.fromisoformat(f"2026-12-22T{hhmm}").replace(tzinfo=ET), trading_day)

    assert not at("07:14:59") and at("07:15") and at("07:30") and at("16:14:59") and not at("16:15")
    assert not at("10:00", trading_day=False)
