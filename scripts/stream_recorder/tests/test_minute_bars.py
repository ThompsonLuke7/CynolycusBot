"""SIP-equivalent minute bars from Schwab level one (scripts/stream_recorder/minute_bars.py) and their recorder wiring."""
import json

import pandas as pd
import pytest

from scripts.stream_recorder.minute_bars import (LIVE_GLOB, MAX_WAIT_MS, MinuteBarBuilder, compact_day,
                                                 compact_finished_days, read_bars, read_live_bars, select_universe)

T0 = int(pd.Timestamp("2026-12-15 10:00", tz="America/New_York").value // 1_000_000)   # a minute start, ms
M = 60_000


def _b(tmp_path, **kw):
    b = MinuteBarBuilder(root=tmp_path / "bars", background_compaction=False, **kw)
    b.on_subscribed(T0 - 5 * M)
    return b


def _trade(key, total, px=None, **extra):
    it = {"key": key, "TOTAL_VOLUME": total, **extra}
    if px is not None:
        it["LAST_PRICE"] = px
    return it


def test_bars_follow_running_volume_and_trade_prices(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("SPY", 1_000, 700.0)], T0 - 1_000)        # first total after subscribing: mark only
    b.on_items([_trade("SPY", 1_300, 700.5)], T0 + 1_000)
    b.on_items([_trade("SPY", 1_500, 699.8)], T0 + 20_000)
    b.on_items([_trade("SPY", 1_600)], T0 + 40_000)               # a trade at the same price: no LAST_PRICE
    b.on_items([{"key": "SPY", "BID_PRICE": 699.7, "ASK_PRICE": 699.9}], T0 + 50_000)
    b.on_items([_trade("SPY", 1_700, 700.1)], T0 + M + 500)       # stream clock passes 10:01: 10:00 is written
    bars = read_bars(tmp_path / "bars" / "2026-12-15")
    row = bars[bars["minute"] == pd.Timestamp(T0, unit="ms", tz="UTC")].iloc[0]
    assert (row["open"], row["high"], row["low"], row["close"]) == (700.5, 700.5, 699.8, 699.8)
    assert row["volume"] == 600 and row["trades"] == 3 and row["complete"]
    assert (row["bid"], row["ask"]) == (699.7, 699.9)
    # the pre-10:00 snapshot alone made no bar
    assert (bars["minute"] < pd.Timestamp(T0, unit="ms", tz="UTC")).sum() == 0


def test_a_minute_without_trades_has_no_bar_and_quiet_minutes_close_by_the_wall_clock(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("AAA", 10, 5.0)], T0 - 1_000)
    b.on_items([{"key": "AAA", "BID_PRICE": 4.99}], T0 + 5_000)   # quote only
    b.on_items([_trade("AAA", 20, 5.01)], T0 + M + 5_000)          # writes 10:00 (empty: no row)
    assert b.tick(T0 + 2 * M + MAX_WAIT_MS - 1) == 0               # not yet: within the wait
    assert b.tick(T0 + 2 * M + MAX_WAIT_MS) == 1                   # 10:01 written by the wall clock
    bars = read_bars(tmp_path / "bars" / "2026-12-15")
    assert bars["minute"].tolist() == [pd.Timestamp(T0 + M, unit="ms", tz="UTC")]
    assert bars["volume"].tolist() == [10]


def test_a_late_message_goes_into_the_open_minute(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("AAA", 0, 5.0)], T0 - 1_000)
    b.on_items([_trade("AAA", 100, 5.0)], T0 + 10_000)
    b.on_items([_trade("AAA", 150, 5.1)], T0 + M + 1_000)          # 10:00 written
    b.on_items([_trade("AAA", 400, 5.2)], T0 + 59_000)             # stamped 10:00 but arrives late
    b.on_items([_trade("AAA", 410, 5.2)], T0 + 2 * M + 1_000)
    bars = read_bars(tmp_path / "bars" / "2026-12-15").set_index("minute")["volume"]
    assert bars.tolist() == [100, 300]


def test_small_drop_is_a_correction_big_drop_or_new_day_is_the_reset(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("QQQ", 19_800_000, 600.0)], T0 - 1_000)
    b.on_items([_trade("QQQ", 19_808_426, 600.1)], T0 + 1_000)
    b.on_items([_trade("QQQ", 19_800_672, 600.1)], T0 + 2_000)     # correction: -7,754
    b.on_items([_trade("QQQ", 19_810_000, 600.2)], T0 + 3_000)
    b.on_items([_trade("QQQ", 19_810_100, 600.2)], T0 + M + 1_000)
    v = read_bars(tmp_path / "bars" / "2026-12-15").set_index("minute")["volume"]
    assert v.iloc[0] == 10_000                                     # net, not a reset (would be ~19.8M)
    # the daily reset: a drop to under half
    b.on_items([_trade("QQQ", 1_418_126, 601.0)], T0 + 2 * M + 1_000)
    b.on_items([_trade("QQQ", 1_418_200, 601.0)], T0 + 3 * M + 1_000)
    v = read_bars(tmp_path / "bars" / "2026-12-15").set_index("minute")["volume"]
    assert v.iloc[-1] == 1_418_126


def test_reconnect_never_dumps_the_missed_volume_and_flags_the_gap(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("AAA", 1_000, 5.0)], T0 - 1_000)
    b.on_items([_trade("AAA", 1_100, 5.0)], T0 + 1_000)
    b.on_disconnected(T0 + 30_000)
    b.tick(T0 + 3 * M)                                             # 10:00 written while down
    b.on_subscribed(T0 + 3 * M + 10_000)
    b.on_items([_trade("AAA", 9_000, 5.5)], T0 + 3 * M + 11_000)   # 7,900 traded while away: mark only
    b.on_items([_trade("AAA", 9_050, 5.6)], T0 + 3 * M + 12_000)
    b.on_items([_trade("AAA", 9_060, 5.6)], T0 + 4 * M + 1_000)    # 10:03 written
    b.on_items([_trade("AAA", 9_070, 5.6)], T0 + 5 * M + 1_000)    # 10:04 written
    bars = read_bars(tmp_path / "bars" / "2026-12-15").set_index("minute")
    assert bars["volume"].tolist() == [100, 50, 10]
    assert bars["complete"].tolist() == [False, False, True]       # 10:00 (dropped), 10:03 (reconnect), 10:04
    gaps = json.loads((tmp_path / "bars" / "2026-12-15" / "gaps.json").read_text())["gaps_utc"]
    assert len(gaps) == 1 and gaps[0][0].startswith("2026-12-15T15:00")


def test_a_restart_keeps_earlier_gaps_and_ends_the_open_one_at_its_subscription(tmp_path):
    a = _b(tmp_path)                                               # run 1: subscribed T0 - 5M
    a.on_disconnected(T0 - 3 * M + 5_000)
    a.on_subscribed(T0 - 2 * M + 5_000)                            # a reconnect: gap [T0-3M, T0-M)
    a.on_disconnected(T0 + 10 * M + 5_000)                         # run 1 stops: open to the day's end on disk
    day = tmp_path / "bars" / "2026-12-15"
    first = json.loads((day / "gaps.json").read_text())["gaps_utc"]
    assert len(first) == 2 and first[1][1].startswith("2026-12-16T05:00")
    b = MinuteBarBuilder(root=tmp_path / "bars", background_compaction=False)   # run 2
    b.on_subscribed(T0 + 20 * M + 5_000)
    b.on_disconnected(T0 + 30 * M + 5_000)
    gaps = json.loads((day / "gaps.json").read_text())["gaps_utc"]
    iso = lambda ms: pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()
    assert gaps[:2] == [[iso(T0 - 3 * M), iso(T0 - M)], [iso(T0 + 10 * M), iso(T0 + 21 * M)]]
    assert gaps[2][0] == iso(T0 + 30 * M) and len(gaps) == 3


def test_parts_survive_a_torn_last_batch_and_compact_to_sorted_parquet(tmp_path):
    b = _b(tmp_path)
    b.on_items([_trade("BBB", 0, 2.0), _trade("AAA", 0, 1.0)], T0 - 1_000)
    b.on_items([_trade("BBB", 5, 2.0), _trade("AAA", 7, 1.0)], T0 + 1_000)
    b.on_items([_trade("AAA", 9, 1.0)], T0 + M + 1_000)
    b._close_writer()                                              # a recorder restart: next rows go to part 001
    b.on_items([_trade("AAA", 12, 1.1)], T0 + 2 * M + 1_000)
    day = tmp_path / "bars" / "2026-12-15"
    parts = sorted(day.glob(LIVE_GLOB))
    assert [p.name for p in parts] == ["bars_1m.000.arrows", "bars_1m.001.arrows"]
    with open(parts[-1], "ab") as fh:                              # torn write at the end of the last part
        fh.write(b"\xff\xff\xff\xff\x10\x00")
    live = read_live_bars(day)
    assert len(live) == 3
    out = compact_day(day)
    assert out.name == "bars_1m.parquet" and not list(day.glob(LIVE_GLOB))
    f = pd.read_parquet(out)
    assert f["symbol"].tolist() == ["AAA", "AAA", "BBB"] and f["volume"].tolist() == [7, 2, 5]
    assert compact_day(day) is None                                # nothing left to compact


def test_compaction_never_overwrites_and_skips_today(tmp_path):
    root = tmp_path / "bars"
    b = MinuteBarBuilder(root=root, background_compaction=False)
    b.on_subscribed(T0 - M)
    b.on_items([_trade("AAA", 0, 1.0)], T0 - 1_000)
    b.on_items([_trade("AAA", 3, 1.0)], T0 + 1_000)
    b.close(T0 + 2 * M)
    assert compact_finished_days(root, "2026-12-15") == []         # today: left live
    assert len(compact_finished_days(root, "2026-12-16")) == 1
    (root / "2026-12-15" / "bars_1m.000.arrows").write_bytes(b"")
    assert compact_day(root / "2026-12-15") is None                # parquet exists: refuse


def test_quote_snapshot(tmp_path):
    b = _b(tmp_path, quotes_path=tmp_path / "q.feather", quotes_every_s=0)
    b.on_items([{"key": "AAA", "BID_PRICE": 1.0, "ASK_PRICE": 1.02, "QUOTE_TIME_MILLIS": T0}, {"key": "$TICK"}], T0)
    b.tick(T0 + 1_000)
    q = pd.read_feather(tmp_path / "q.feather")
    assert q["symbol"].tolist() == ["AAA"] and q["ask"].iloc[0] == 1.02 and bool(q["live"].iloc[0])


def test_universe_selection(tmp_path):
    csv = tmp_path / "u.csv"
    pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "DDD", "$X", "EEE"],
                  "is_eligible": [True, True, False, True, True, True],
                  "avg_dollar_volume_20d": [5.0, 9.0, 99.0, 1.0, 50.0, None]}).to_csv(csv, index=False)
    got = select_universe(csv, cap=4, required=["VIXY", "SPY"], exclude={"SPY"})
    assert got == ["VIXY", "BBB", "AAA", "DDD"]


def test_universe_selection_skips_names_that_stopped_trading_even_when_required(tmp_path):
    """A name whose last daily bar is more than MAX_STALE_DAYS behind the file's newest holds no slot (2026-12-18:
    90 of 91 such subscribed names sent Schwab no bar). Staleness is measured against the file, not the wall clock,
    so an old file drops nothing; a name with no date is kept."""
    csv = tmp_path / "u.csv"
    pd.DataFrame({"ticker": ["AAA", "DEAD", "BBB", "HALT", "NODATE"],
                  "is_eligible": [True, True, True, True, True],
                  "avg_dollar_volume_20d": [5.0, 99.0, 4.0, 3.0, 2.0],
                  "px_as_of": ["2026-12-17", "2026-08-04", "2026-12-12", "2026-12-11", None]}).to_csv(csv, index=False)
    got = select_universe(csv, cap=10, required=["DEAD", "KEEP"], exclude=set())
    assert got == ["KEEP", "AAA", "BBB", "NODATE"]     # BBB 5 days behind stays, HALT 6 days behind goes
    old = tmp_path / "old.csv"     # the same file a year older: same gaps, same answer
    pd.read_csv(csv).assign(px_as_of=lambda d: pd.to_datetime(d["px_as_of"]) - pd.Timedelta(days=365)).to_csv(
        old, index=False)
    assert select_universe(old, cap=10, required=[], exclude=set()) == ["AAA", "BBB", "NODATE"]


# ------------------------------------------------------------------ recorder wiring

def test_recorder_writes_raw_only_for_its_own_symbols_and_feeds_the_rest_to_the_bars(tmp_path):
    from scripts.stream_recorder.schwab_book_recorder import Recorder

    r = Recorder(["SPY"], [], root=tmp_path / "rec", status_path=tmp_path / "status.json", indices=["$TICK"],
                 minute_universe=tmp_path / "u.csv", minute_root=tmp_path / "bars", quotes_path=None)
    r.writer.background = False
    r.minutes.background_compaction = False
    r.minutes.on_subscribed(T0 - M)
    r.on_message("LEVELONE_EQUITIES", {"timestamp": T0 - 1_000, "content": [
        _trade("SPY", 100, 700.0), _trade("NVDA", 1_000, 180.0), {"key": "$TICK", "LAST_PRICE": 300}]})
    r.on_message("LEVELONE_EQUITIES", {"timestamp": T0 + 1_000, "content": [_trade("NVDA", 1_500, 180.5)]})
    r.on_message("LEVELONE_EQUITIES", {"timestamp": T0 + M + 1_000, "content": [_trade("NVDA", 1_600, 180.4)]})
    r.writer.flush()
    lines = [json.loads(x) for x in next((tmp_path / "rec").glob("*/LEVELONE_EQUITIES.jsonl")).read_text().splitlines()]
    assert len(lines) == 1 and [c["key"] for c in lines[0]["content"]] == ["SPY", "$TICK"]
    assert "$TICK" in r.last_seen
    bars = read_bars(tmp_path / "bars" / "2026-12-15")
    assert bars["symbol"].tolist() == ["NVDA"] and bars["volume"].tolist() == [500]
    r.write_status()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["minute_bars"]["rows_today"] == 1 and status["messages_today"]["LEVELONE_EQUITIES"] == 3
    # lag gauge: the oldest send time is the max lag, 62 s more than the last message's
    mb = status["minute_bars"]
    assert abs(mb["max_lag_s_today"] - mb["lag_s"] - 62.0) < 1.0


def test_recorder_without_minute_universe_records_everything_as_before(tmp_path):
    from scripts.stream_recorder.schwab_book_recorder import Recorder

    r = Recorder(["SPY"], [], root=tmp_path / "rec", status_path=tmp_path / "status.json")
    r.writer.background = False
    r.on_message("LEVELONE_EQUITIES", {"timestamp": 1, "content": [{"key": "SPY"}, {"key": "NVDA"}]})
    r.writer.flush()
    line = json.loads(next((tmp_path / "rec").glob("*/LEVELONE_EQUITIES.jsonl")).read_text())
    assert [c["key"] for c in line["content"]] == ["SPY", "NVDA"] and r.minutes is None


def test_minute_universe_fits_under_schwabs_cap_with_the_fixed_symbols(tmp_path):
    from scripts.stream_recorder import schwab_book_recorder as rec

    csv = tmp_path / "u.csv"
    pd.DataFrame({"ticker": [f"T{i:04d}".replace("0", "A") for i in range(4000)], "is_eligible": True,
                  "avg_dollar_volume_20d": range(4000)}).to_csv(csv, index=False)
    r = rec.Recorder(list(rec.DEFAULT_EQUITIES), [], root=tmp_path / "rec", status_path=tmp_path / "s.json",
                     indices=list(rec.DEFAULT_INDICES), minute_universe=csv, minute_root=tmp_path / "bars",
                     quotes_path=None)
    chosen = r.choose_minute_symbols()
    assert len(chosen) + len(r.own_equity_keys) <= rec.LEVELONE_EQUITIES_CAP - rec.MINUTE_HEADROOM
    assert chosen[0] == "VIXY" and "SPY" not in chosen               # SPY is already a fixed symbol


def test_every_30m_swing_model_name_is_streamed_ahead_of_the_liquidity_fill(tmp_path):
    """The SIP-trained 30m model needs live SIP bars for its whole universe, eligible in the shared file or not."""
    from scripts.stream_recorder import schwab_book_recorder as rec
    from strategies.multi_ticker_swing.config.pipeline_config import UNIVERSE_CSV
    from strategies.multi_ticker_swing.live.universe import _DEFAULT_PATH, swing_model_tickers

    swing = swing_model_tickers()
    listed = {*pd.read_csv(UNIVERSE_CSV)["ticker"].str.upper(), *json.loads(_DEFAULT_PATH.read_text())}
    assert set(swing) == listed and len(swing) == len(listed)
    csv = tmp_path / "u.csv"         # 4,000 more liquid names that are not swing names
    pd.DataFrame({"ticker": [f"Z{i:04d}".replace("0", "Q") for i in range(4000)], "is_eligible": True,
                  "avg_dollar_volume_20d": 1e12}).to_csv(csv, index=False)
    own = {*rec.DEFAULT_EQUITIES, *rec.DEFAULT_INDICES}
    chosen = rec.minute_symbols(csv, own)
    assert len(chosen) == rec.LEVELONE_EQUITIES_CAP - len(own) - rec.MINUTE_HEADROOM
    assert {"TQQQ", "SOXL", "KRE", "IBIT"} <= set(chosen) and set(swing) - own <= set(chosen)


@pytest.mark.parametrize("service,ok", [("LEVELONE_EQUITIES", True), ("LEVELONE_OPTIONS", True), ("NASDAQ_BOOK", False)])
def test_late_equity_and_option_replies_do_not_drop_the_stream(service, ok):
    from scripts.stream_recorder.schwab_book_recorder import is_late_command_response

    class Late(Exception):
        def __init__(self):
            self.response = {"response": [{"service": service, "command": "SUBS", "content": {"code": 0}}]}

    assert is_late_command_response(Late()) is ok
    assert not is_late_command_response(RuntimeError("socket closed"))


def test_option_chains_are_fetched_while_the_stream_keeps_being_read(tmp_path, monkeypatch):
    """The 15-minute option refresh must not stop message handling (41.5 s lag seen at the 2026-12-14 start)."""
    import asyncio
    import threading
    import time as _time

    import schwab.streaming as streaming

    import core.calendar as calendar
    from core.API.Schwab_API import schwab_client
    from scripts.stream_recorder import schwab_book_recorder as rec

    (tmp_path / "u.csv").write_text("ticker,eligible,avg_dollar_volume_20d\nNVDA,True,9\nAMD,True,8\n")
    log: list = []
    fetching = threading.Event()

    class SC:
        client = object()

        def get_stream_account_id(self):
            return "x"

    class Stream:
        LevelOneOptionFields = streaming.StreamClient.LevelOneOptionFields

        def __init__(self, client, account_id=None):
            self.handled = 0
            self.during_fetch = 0

        async def login(self, **kw):
            pass

        async def logout(self):
            pass

        def __getattr__(self, name):                                  # add_*_handler, *_subs, *_add, *_unsubs
            async def command(*a, **kw):
                log.append(name)
            if name.startswith("add_") and name.endswith("_handler"):
                return lambda h: None
            return command

        async def handle_message(self):
            await asyncio.sleep(0.005)
            self.handled += 1
            if fetching.is_set():
                self.during_fetch += 1
                log.append("msg-during-fetch")

    calls = {"n": 0}

    def choose(client):
        calls["n"] += 1
        if calls["n"] == 1:
            return (["O1"], {"O1"})
        fetching.set()
        _time.sleep(0.5)                                              # a slow chain fetch in its thread
        fetching.clear()
        return (["O1", "O2"], {"O1", "O2"})

    real_dtime = rec.dtime

    def session_dtime(h, m=0, *a):                                    # make "now" inside 09:00-16:15
        return real_dtime.min if (h, m) == (9, 0) else real_dtime.max if (h, m) == (16, 15) else real_dtime(h, m, *a)

    monkeypatch.setattr(schwab_client, "SchwabClient", SC)
    monkeypatch.setattr(streaming, "StreamClient", Stream)
    monkeypatch.setattr(calendar, "is_trading_day", lambda d: True)
    monkeypatch.setattr(rec, "dtime", session_dtime)
    monkeypatch.setattr(rec, "OPTION_REFRESH_SECONDS", 0.0)
    r = rec.Recorder(["SPY"], [], root=tmp_path / "rec", status_path=tmp_path / "s.json", option_underlyings=["QQQ"],
                     minute_universe=tmp_path / "u.csv", minute_root=tmp_path / "bars", quotes_path=None)
    r.writer.background = False
    monkeypatch.setattr(r, "plan_options", lambda: setattr(r, "option_plan", [("QQQ", 1, 1)]))
    monkeypatch.setattr(r, "_choose_option_symbols", choose)

    def stop_after_second_refresh(*a, **kw):
        if calls["n"] >= 2 and r.option_symbols == ["O1", "O2"]:
            rec.STOP.set()
    monkeypatch.setattr(r, "write_status", stop_after_second_refresh)
    monkeypatch.setattr(rec, "STATUS_SECONDS", 0.0)
    rec.STOP.clear()
    try:
        asyncio.run(asyncio.wait_for(r.run_once(), timeout=10))
    finally:
        rec.STOP.clear()
    assert log.index("level_one_option_subs") < log.index("level_one_equity_add")   # options before the universe
    assert log.count("msg-during-fetch") >= 10                                      # the stream kept being read
    assert r.option_symbols == ["O1", "O2"]
