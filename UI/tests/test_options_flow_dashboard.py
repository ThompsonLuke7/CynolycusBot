"""Options Flow page: the live all-names overview, the nightly all-names overview and the read-only server."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from UI.amethyst_live_flow import LiveOptionFlow
from UI.ui_chrome import NAV_HTML

pytestmark = pytest.mark.safe

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)  # 10:00 ET
CALL = "QQQ   261207C00655000"
PUT = "QQQ   261207P00650000"
NVDA = "NVDA  261209C00135000"


def _line(at: datetime, *items) -> str:
    recv_ns = int(at.timestamp() * 1e9)
    return json.dumps({"recv_ns": recv_ns, "service": "LEVELONE_OPTIONS", "timestamp": recv_ns // 10**6,
                       "content": [dict(item) for item in items]})


def _flow(tmp_path, lines, clock) -> LiveOptionFlow:
    day = tmp_path / "2026-12-07"
    day.mkdir(exist_ok=True)
    (day / "LEVELONE_OPTIONS.jsonl").write_text("\n".join(lines) + "\n")
    return LiveOptionFlow(root=tmp_path, status_path=tmp_path / "none.json", clock=lambda: clock)


def test_live_overview_prices_seen_trades_and_reads_lean_and_unusual(tmp_path):
    t0 = NOW - timedelta(minutes=10)
    s = lambda sec: t0 + timedelta(seconds=sec)  # noqa: E731
    flow = _flow(tmp_path, [
        _line(s(0), {"key": CALL, "BID_PRICE": 2.0, "ASK_PRICE": 2.1, "LAST_PRICE": 2.05, "TOTAL_VOLUME": 1000,
                     "OPEN_INTEREST": 100}),
        _line(s(1), {"key": PUT, "BID_PRICE": 1.0, "ASK_PRICE": 1.1, "TOTAL_VOLUME": 50, "OPEN_INTEREST": 5000}),
        _line(s(2), {"key": CALL, "LAST_PRICE": 2.1, "LAST_SIZE": 400, "TOTAL_VOLUME": 1400}),  # bought at the ask
        _line(s(3), {"key": PUT, "LAST_PRICE": 1.0, "TOTAL_VOLUME": 80, "BID_PRICE": 0.95}),  # sold at the bid
        _line(s(4), {"key": NVDA, "TOTAL_VOLUME": 10, "LAST_PRICE": 5.0, "OPEN_INTEREST": 10}),
        _line(s(5), {"key": NVDA, "TOTAL_VOLUME": 30, "LAST_PRICE": 5.0, "ASK_PRICE": 5.0}),
    ], NOW)

    out = flow.overview(window_minutes=30)

    assert out["status"]["caught_up"] and [r["symbol"] for r in out["names"]] == ["QQQ", "NVDA"]
    qqq, nvda = out["names"]
    # Seen trades at their price, unseen volume (the snapshot's 1,000 and 50) at the midpoint:
    # call 400 x 2.10 + 1,000 x 2.05; put 30 x 1.00 + 50 x 1.025; x100 each.
    assert qqq["premium"] == pytest.approx(84_000 + 205_000 + 3_000 + 5_125)
    assert qqq["call_share"] == pytest.approx(289_000 / 297_125)
    assert qqq["net_premium"] == pytest.approx(87_000)  # calls bought at the ask, puts sold at the bid
    assert qqq["lean"] == pytest.approx(1.0) and qqq["unusual"] == 1 and qqq["contracts"] == 1480
    assert nvda["premium"] == pytest.approx(15_000) and nvda["lean"] is None  # under $50k sided: no lean
    assert qqq["pace"] is None and out["pace_available"] is False  # no 30 recorded minutes before the window
    (call,) = out["contracts"]
    assert (call["symbol"], call["type"], call["strike"], call["dte"]) == ("QQQ", "C", 655.0, 0)
    assert call["vol_oi"] == pytest.approx(14.0) and call["ask_share"] == pytest.approx(1.0)
    assert call["seen_share"] == pytest.approx(400 / 1400)


def test_live_pace_compares_the_window_with_earlier_recorded_minutes(tmp_path):
    open_ = datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    lines = [_line(open_ + timedelta(seconds=5), {"key": CALL, "TOTAL_VOLUME": 0, "LAST_PRICE": 1.0,
                                                   "OPEN_INTEREST": 100})]
    volume = 0
    for k in range(1, 90):  # 09:31 .. 10:59, $1,000 a minute, then $3,000 a minute after 10:30
        volume += 30 if k > 60 else 10
        lines.append(_line(open_ + timedelta(minutes=k, seconds=5), {"key": CALL, "TOTAL_VOLUME": volume,
                                                                      "LAST_PRICE": 1.0}))
    flow = _flow(tmp_path, lines, open_ + timedelta(minutes=90))  # 11:00 ET

    out = flow.overview(window_minutes=30)

    assert out["pace_available"] and out["recent_minutes_up"] == 29
    assert out["names"][0]["pace"] == pytest.approx(3.0)

    after_close = _flow(tmp_path, lines, datetime(2026, 12, 8, 1, 0, tzinfo=timezone.utc))  # 20:00 ET
    assert after_close.overview()["window_end"].startswith("2026-12-07T16:00:00")


def test_daily_overview_ranks_names_opened_positions_and_tags_contracts(tmp_path, monkeypatch):
    from signals.options_flow.daily_flow import build
    import UI.amethyst_daily_flow as module
    from UI.amethyst_daily_flow import DailyFlowView, ExDividends, NextReports

    monkeypatch.setattr(module, "MIN_NAMES_FOR_OPENING_DATE", 1)
    src = tmp_path / "src"
    days = pd.bdate_range("2026-12-01", periods=13)
    for i, day in enumerate(days):
        folder = src / day.strftime("%Y%m%d")
        folder.mkdir(parents=True)
        stamp = f"{day.date()}T17:50:00-05:00"
        rows = [
            {"symbol": "XYZ", "expiration": "2027-01-15", "strike": 105.0, "option_type": "C", "dte": 30,
             "delta": 0.4, "mark": 2.0, "open_interest": 1000 + 100 * i + (5000 if i == 12 else 0),
             "volume": 6000 if i == 11 else 2500 + 37 * (i % 4), "spot": 100.0, "captured_at": stamp,
             "non_standard": False},
            {"symbol": "XYZ", "expiration": "2027-01-15", "strike": 95.0, "option_type": "P", "dte": 30,
             "delta": -0.3, "mark": 1.0, "open_interest": 500, "volume": 300, "spot": 100.0, "captured_at": stamp,
             "non_standard": False},
        ]
        if i == 12:  # unusual on the last night: its opening is not known yet
            rows.append({"symbol": "XYZ", "expiration": "2027-01-15", "strike": 110.0, "option_type": "C", "dte": 29,
                         "delta": 0.95, "mark": 0.5, "open_interest": 0, "volume": 900, "spot": 100.0,
                         "captured_at": stamp, "non_standard": False})
        pd.DataFrame(rows).to_parquet(folder / "iv_contracts.parquet", index=False)
    build(src, tmp_path / "out")
    reports_path = tmp_path / "earnings.parquet"
    pd.DataFrame({"ticker": ["XYZ", "XYZ"], "report_date": pd.to_datetime(["2026-09-30", "2026-12-31"])}
                 ).to_parquet(reports_path, index=False)
    dividends_path = tmp_path / "dividends.parquet"
    pd.DataFrame({"symbol": ["XYZ"], "ex_date": ["2026-12-17"], "record_date": ["2026-12-17"],
                  "payable_date": ["2027-01-05"], "rate": [0.5], "special": [False], "fetched_at": ["x"]}
                 ).to_parquet(dividends_path, index=False)
    view = DailyFlowView(out_dir=tmp_path / "out", source=src, auto_build=False, reports=NextReports(reports_path),
                         dividends=ExDividends(dividends_path))

    out = view.overview()

    assert (out["names_date"], out["opened_date"]) == ("2026-12-17", "2026-12-16")
    assert out["nights"] == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
    (name,) = out["names"]
    assert name["symbol"] == "XYZ" and name["next_er"] == "2026-12-31" and name["er_days"] == 14
    assert name["unusual"] == 1 and name["top_contract"] == "01-15 110C"
    (opened,) = out["opened"]
    assert opened["call_oi_net"] == 5100 and opened["put_oi_net"] == 0 and opened["net_oi"] == 5100
    assert opened["oi_growth"] == pytest.approx(5100 / 2600)  # starting OI 2,100 calls + 500 puts
    assert opened["confirmed_unusual"] == 1 and opened["top_contract"] == "01-15 105C"
    by_night = {c["flow_date"]: c for c in out["contracts"]}
    assert set(by_night) == {"2026-12-16", "2026-12-17"}
    spike, pending = by_night["2026-12-16"], by_night["2026-12-17"]
    assert spike["confirmed"] is True and spike["repeat"] == 2  # also unusual on 12-04, inside the 10 nights
    assert spike["er_before_expiry"] is True and spike["lottery"] is False
    assert spike["delta_dollars"] == pytest.approx(6000 * 0.4 * 100 * 100)
    assert pending["confirmed"] is None and pending["vol_oi"] == pytest.approx(900.0)
    # 12-16 is the last session before the 12-17 ex-date; the 105C is out of the money, so not a dividend play
    assert spike["ex_div_next"] == 0.5 and spike["dividend_play"] is False
    assert pending["ex_div_next"] is None and opened["ex_div_next"] == 0.5 and name["ex_div_next"] is None


def test_server_serves_page_and_overviews_read_only(tmp_path):
    from UI.options_flow_dashboard import OptionsFlowApp, make_server

    class Daily:
        def overview(self):
            return {"names": [{"symbol": "XYZ", "volume_z": float("nan")}]}

    app = OptionsFlowApp(live_flow=LiveOptionFlow(root=tmp_path, status_path=tmp_path / "x", clock=lambda: NOW),
                         daily_flow=Daily())
    server = make_server("127.0.0.1", 0, app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "<title>Options Flow" in page and "cyno-nav" in page and "/api/live_overview" in page
        assert "__THEME__" not in page and "__NAV__" not in page
        daily = json.loads(urllib.request.urlopen(base + "/api/daily_overview").read())
        assert daily["names"][0]["volume_z"] is None  # NaN goes out as null
        live = json.loads(urllib.request.urlopen(base + "/api/live_overview?window=15").read())
        assert live["names"] == [] and live["window_minutes"] == 15 and live["status"]["lines"] == 0
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/api/orders")
        assert missing.value.code == 404
    finally:
        server.shutdown()
    assert '"Options Flow",8781' in NAV_HTML
