from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from UI.amethyst_dashboard import _PAGE, AmethystDashboardApp
from UI.amethyst_live_flow import LiveOptionFlow, classify_side, parse_option_symbol

pytestmark = pytest.mark.safe

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)  # 10:00 ET
CALL = "QQQ   261207C00655000"
PUT = "QQQ   261207P00650000"
NVDA = "NVDA  261209C00135000"


def _line(seconds, *items):
    recv_ns = int((NOW.timestamp() - 600 + seconds) * 1e9)
    return json.dumps({"recv_ns": recv_ns, "service": "LEVELONE_OPTIONS", "timestamp": recv_ns // 10**6,
                       "content": [dict(item) for item in items]})


def _write(tmp_path, lines, partial=""):
    day = tmp_path / "2026-12-07"
    day.mkdir(exist_ok=True)
    (day / "LEVELONE_OPTIONS.jsonl").write_text("\n".join(lines) + "\n" + partial)
    return LiveOptionFlow(root=tmp_path, status_path=tmp_path / "none.json", clock=lambda: NOW)


def test_symbol_parsing_and_side():
    assert parse_option_symbol(CALL)[1:] == (datetime(2026, 12, 7).date(), "C", 655.0)
    assert parse_option_symbol("QQQ") is None
    assert [classify_side(p, 1.0, 1.1) for p in (1.1, 1.0, 1.05)] == [1, 2, 0]


def test_volume_rises_become_events_and_snapshots_only_set_the_baseline(tmp_path):
    lines = [
        _line(0, {"key": CALL, "BID_PRICE": 2.0, "ASK_PRICE": 2.1, "LAST_PRICE": 2.05, "TOTAL_VOLUME": 1000, "OPEN_INTEREST": 500}),
        _line(1, {"key": PUT, "BID_PRICE": 1.0, "ASK_PRICE": 1.1, "TOTAL_VOLUME": 50, "OPEN_INTEREST": 5000}),
        _line(2, {"key": CALL, "LAST_PRICE": 2.1, "LAST_SIZE": 400, "TOTAL_VOLUME": 1400}),  # one 400-lot at the ask
        _line(3, {"key": PUT, "LAST_PRICE": 1.0, "LAST_SIZE": 3, "TOTAL_VOLUME": 80, "BID_PRICE": 0.95}),  # burst at the bid
        _line(4, {"key": CALL, "LAST_PRICE": 2.08, "TOTAL_VOLUME": 1402}),  # $416, under the listing floor: totals only
        _line(5, {"key": CALL, "TOTAL_VOLUME": 900, "OPEN_INTEREST": 500}),  # reconnect snapshot resets the baseline
        _line(6, {"key": CALL, "TOTAL_VOLUME": 910, "LAST_PRICE": 2.0}),
        _line(7, {"key": NVDA, "TOTAL_VOLUME": 10, "LAST_PRICE": 5.0, "OPEN_INTEREST": 10}),
        _line(8, {"key": NVDA, "TOTAL_VOLUME": 30, "LAST_PRICE": 5.0, "ASK_PRICE": 5.0}),
    ]
    flow = _write(tmp_path, lines, partial='{"recv_ns": 1, "content": [')  # the recorder is mid-write

    out = flow.query(symbol="QQQ", sort="time")

    assert out["status"]["caught_up"] and out["status"]["lines"] == 9 and out["status"]["anomalies"] == 0
    rows = out["rows"]
    assert [(r["type"], r["size"], r["side"], r["condition"]) for r in rows] == [
        ("C", 10, "bid", "Burst · Vol>OI"),  # 2.00 against the 2.00 bid
        ("P", 30, "bid", "Burst"),
        ("C", 400, "ask", "Single · Vol>OI"),
    ]
    assert rows[2]["premium"] == pytest.approx(84_000)
    s = out["summary"]
    assert (s["call_contracts"], s["put_contracts"]) == (412, 30)
    assert s["call_ask_premium"] == pytest.approx(84_000) and s["put_bid_premium"] == pytest.approx(3_000)
    assert out["streamed"] == ["NVDA", "QQQ"]
    both = flow.query(symbol="QQQ", scope="all", sort="premium")
    assert [r["symbol"] for r in both["rows"]] == ["QQQ", "NVDA", "QQQ", "QQQ"]
    assert flow.query(symbol="QQQ", side="ask")["matched"] == 1
    assert flow.query(symbol="QQQ", min_premium=50_000)["matched"] == 1
    assert flow.query(symbol="QQQ", minutes=1)["matched"] == 0  # all events are ~10 minutes old


def test_reader_picks_up_appended_lines(tmp_path):
    flow = _write(tmp_path, [_line(0, {"key": CALL, "TOTAL_VOLUME": 100, "LAST_PRICE": 3.0})])
    assert flow.query(symbol="QQQ")["matched"] == 0
    with open(tmp_path / "2026-12-07" / "LEVELONE_OPTIONS.jsonl", "a") as fh:
        fh.write(_line(1, {"key": CALL, "TOTAL_VOLUME": 300, "LAST_PRICE": 3.0}) + "\n")

    assert flow.query(symbol="QQQ")["matched"] == 1


def test_a_quiet_contract_trading_after_a_long_silence_is_a_real_event(tmp_path):
    """Only snapshots carry OPEN_INTEREST, so a trade after minutes of silence is not a baseline."""
    flow = _write(tmp_path, [
        _line(0, {"key": CALL, "TOTAL_VOLUME": 100, "LAST_PRICE": 3.0, "OPEN_INTEREST": 50}),
        _line(400, {"key": CALL, "TOTAL_VOLUME": 350, "LAST_PRICE": 3.0, "LAST_SIZE": 250}),  # 6+ min later
    ])
    rows = flow.query(symbol="QQQ")["rows"]
    assert [(r["size"], r["condition"]) for r in rows] == [(250, "Single · Vol>OI")]


def test_missing_stream_says_so(tmp_path):
    app = AmethystDashboardApp(bars_root=tmp_path, live_flow=LiveOptionFlow(root=tmp_path, status_path=tmp_path / "x"))
    out = app.live_flow({"symbol": "QQQ"})
    assert out["status"]["lines"] == 0 and out["rows"] == [] and out["summary"] is None
    assert "/api/live_flow?" in _PAGE and "id=tapeSource" in _PAGE and "createSeriesMarkers" in _PAGE


def test_daily_swing_view_serves_history_scanner_and_markers(tmp_path):
    from datetime import date

    import pandas as pd

    from signals.options_flow.daily_flow import build
    from UI.amethyst_daily_flow import DailyFlowView

    src = tmp_path / "src"
    days = pd.bdate_range("2026-12-01", periods=13)
    for i, day in enumerate(days):
        folder = src / day.strftime("%Y%m%d")
        folder.mkdir(parents=True)
        spike = i == 11
        pd.DataFrame([
            {"symbol": "XYZ", "expiration": "2027-01-15", "strike": 105.0, "option_type": "C", "dte": 30, "delta": 0.4,
             "mark": 2.0, "open_interest": 1000 + 100 * i + (5000 if i == 12 else 0), "volume": 6000 if spike else 2500 + 37 * (i % 4),
             "spot": 100.0, "captured_at": f"{day.date()}T17:50:00-05:00", "non_standard": False},
            {"symbol": "XYZ", "expiration": "2027-01-15", "strike": 95.0, "option_type": "P", "dte": 30, "delta": -0.3,
             "mark": 1.0, "open_interest": 500, "volume": 300, "spot": 100.0,
             "captured_at": f"{day.date()}T17:50:00-05:00", "non_standard": False},
        ]).to_parquet(folder / "iv_contracts.parquet", index=False)
    build(src, tmp_path / "out")
    view = DailyFlowView(out_dir=tmp_path / "out", source=src, auto_build=False)

    one = view.query(symbol="XYZ")
    assert one["rows"][0]["flow_date"] == "2026-12-17" and one["rows"][0]["call_oi_added"] is None
    assert one["summary"]["latest_opening"]["flow_date"] == "2026-12-16"
    assert one["summary"]["latest_opening"]["call_oi_added"] == 5100  # 1,000 + 100/night + the 5,000 jump
    assert [m["flow_date"] for m in one["markers"]] == ["2026-12-16"]  # the volume spike
    assert one["unusual"] and one["unusual"][0]["confirmed"]
    assert view.query(symbol="NOPE")["summary"] is None

    scan = DailyFlowView(out_dir=tmp_path / "out", source=src, auto_build=False)
    import UI.amethyst_daily_flow as module
    module.MIN_NAMES_FOR_OPENING_DATE = 1
    result = scan.query(symbol="XYZ", scope="all")
    assert result["scanner_date"] == "2026-12-16" and result["scanner"][0]["symbol"] == "XYZ"
    assert result["scanner"][0]["top_contract"].startswith("01-15 105C +5,100 OI")
    assert "/api/daily_flow?" in _PAGE and "value=daily" in _PAGE
