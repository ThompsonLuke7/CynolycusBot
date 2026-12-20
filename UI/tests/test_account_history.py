"""Account value history for the hub chart: parsing, baselines, caching, and the hub route."""
from __future__ import annotations

import http.client
import json
import math
import threading
from datetime import datetime, timezone

import pytest

from UI import hub_dashboard as hub
from UI.account_history import (
    RANGES,
    AccountHistory,
    build_payload,
    chart_time,
    parse_points,
    summarize,
)
from UI.ui_chrome import CHART_LIB_FILE, CHART_LIB_SCRIPT, CHART_LIB_URL

pytestmark = pytest.mark.safe


def _utc(*args) -> int:
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def test_parse_points_drops_nulls_and_unfunded_lead_in_but_keeps_later_zeros():
    raw = {"timestamp": [5, 1, 2, 3, 4, 6], "equity": [0.0, 0.0, None, 100.0, float("nan"), 90.0]}
    points, dropped = parse_points(raw)
    # sorted first: t1=0.0 (unfunded), t2 null, t3=100, t4 nan, t5=0.0 (kept: after funding), t6=90
    assert points == [(3, 100.0), (5, 0.0), (6, 90.0)]
    assert dropped == {"null": 2, "pre_funding": 1}


def test_parse_points_refuses_misaligned_arrays():
    with pytest.raises(ValueError, match="misaligned"):
        parse_points({"timestamp": [1, 2], "equity": [1.0]})


def test_chart_time_uses_new_york_wall_clock_and_session_dates():
    # 09:30 ET open in winter is 14:30 UTC; the chart gets 09:30 written as UTC.
    assert chart_time(_utc(2026, 12, 17, 14, 30), intraday=True) == _utc(2026, 12, 17, 9, 30)
    # Alpaca stamps a daily point 4h after the close (20:00 ET = 01:00 UTC next day).
    assert chart_time(_utc(2026, 12, 17, 1, 0), intraday=False) == _utc(2026, 12, 16)
    # Half-day session (13:00 close) is stamped 17:00 ET.
    assert chart_time(_utc(2026, 11, 27, 22, 0), intraday=False) == _utc(2026, 11, 27)
    # Summer (EDT): 20:00 EDT = 00:00 UTC next day.
    assert chart_time(_utc(2026, 7, 9, 0, 0), intraday=False) == _utc(2026, 7, 8)


def test_summarize_reports_change_extremes_and_largest_drawdown():
    pts = [(_utc(2026, 12, 1, 15, m), v) for m, v in enumerate([100.0, 120.0, 90.0, 130.0, 110.0])]
    out = summarize(pts, 100.0, intraday=True)
    assert out["change"] == {"abs": 10.0, "pct": 0.1}
    assert out["high"]["value"] == 130.0 and out["low"]["value"] == 90.0
    dd = out["drawdown"]
    assert dd["abs"] == -30.0 and math.isclose(dd["pct"], -0.25)
    assert dd["peak_t"] == chart_time(pts[1][0], intraday=True)
    assert dd["trough_t"] == chart_time(pts[2][0], intraday=True)


def test_one_day_draws_the_latest_session_against_the_prior_close():
    prior = [(_utc(2026, 12, 16, 14, 30), 250.0), (_utc(2026, 12, 16, 21, 0), 260.0)]
    today = [(_utc(2026, 12, 17, 14, 30), 270.0), (_utc(2026, 12, 17, 21, 0), 286.0)]
    p = build_payload(RANGES["1D"], prior + today, {"null": 0, "pre_funding": 0},
                      account="paper", fetched_at=datetime(2026, 12, 17, 22, tzinfo=timezone.utc))
    assert p["session"] == "2026-12-17"
    assert [v for _, v in p["points"]] == [270.0, 286.0]
    assert p["baseline"] == {"value": 260.0, "label": "Prior close · Dec 16"}
    assert p["change"]["abs"] == 26.0 and math.isclose(p["change"]["pct"], 0.1)
    assert p["points"][0][0] == _utc(2026, 12, 17, 9, 30)
    assert json.dumps(p, allow_nan=False)


def test_one_day_without_a_prior_session_uses_the_open():
    today = [(_utc(2026, 12, 17, 14, 30), 270.0), (_utc(2026, 12, 17, 21, 0), 280.0)]
    p = build_payload(RANGES["1D"], today, {"null": 0, "pre_funding": 0},
                      account="paper", fetched_at=datetime.now(timezone.utc))
    assert p["baseline"] == {"value": 270.0, "label": "Session open"}


def test_empty_range_is_a_valid_payload_with_no_stats():
    p = build_payload(RANGES["1M"], [], {"null": 0, "pre_funding": 3},
                      account="paper", fetched_at=datetime.now(timezone.utc))
    assert p["ok"] and p["points"] == [] and p["last"] is None and p["baseline"] is None


class _Fetcher:
    """Serves Alpaca-shaped responses by timeframe and records every query."""

    def __init__(self, fail_intraday: bool = False):
        self.calls: list[dict] = []
        self.fail_intraday = fail_intraday

    def __call__(self, params):
        self.calls.append(dict(params))
        if params["timeframe"] == "1D":  # end-of-day: stamped 20:00 ET (01:00 UTC next day)
            return {"timestamp": [_utc(2026, 7, 9, 0), _utc(2026, 12, 16, 1), _utc(2026, 12, 17, 1)],
                    "equity": [0.0, 210_000.0, 211_486.29]}
        if self.fail_intraday:
            raise RuntimeError("HTTP 500")
        return {"timestamp": [_utc(2026, 12, 16, 14, 30), _utc(2026, 12, 16, 21, 0),
                              _utc(2026, 12, 17, 14, 30), _utc(2026, 12, 17, 21, 0)],
                "equity": [255_000.0, 259_968.12, 272_692.8, 289_931.87]}


def _history(fetcher, clock=None):
    tick = clock or [0.0]
    return AccountHistory(fetcher, account="paper",
                          now=lambda: datetime(2026, 12, 18, 4, 10, tzinfo=timezone.utc),
                          clock=lambda: tick[0])


def test_daily_ranges_report_the_gap_to_the_intraday_marks():
    fetcher = _Fetcher()
    p = _history(fetcher).history("1m")
    assert p["basis"] == "daily" and p["dropped"]["pre_funding"] == 1
    assert p["points"][-1] == [_utc(2026, 12, 16), 211_486.29]
    # Latest daily session is Dec 16; Dec 17's intraday marks have no end-of-day point yet.
    assert p["basis_gap"] == {"session": "2026-12-16", "daily": 211_486.29,
                              "intraday": 259_968.12, "diff": round(211_486.29 - 259_968.12, 2)}
    assert {c["timeframe"] for c in fetcher.calls} == {"1D", "15Min"}


def test_gap_failure_leaves_the_daily_series_intact():
    p = _history(_Fetcher(fail_intraday=True)).history("ALL")
    assert p["ok"] and p["basis_gap"] is None and len(p["points"]) == 2


def test_ytd_asks_from_new_york_jan_first_to_now():
    fetcher = _Fetcher()
    _history(fetcher).history("YTD")
    q = fetcher.calls[0]
    assert q["start"] == "2026-01-01T00:00:00-05:00" and q["end"] == "2026-12-18T04:10:00Z"
    assert "period" not in q and q["timeframe"] == "1D"


def test_responses_are_cached_per_range_until_the_ttl_passes():
    fetcher, clock = _Fetcher(), [0.0]
    h = _history(fetcher, clock)
    h.history("1D"); h.history("1D")
    assert len(fetcher.calls) == 1
    assert fetcher.calls[0] == {"timeframe": "5Min", "intraday_reporting": "market_hours", "period": "2D"}
    clock[0] = RANGES["1D"].ttl_seconds + 1
    h.history("1D")
    assert len(fetcher.calls) == 2


def test_unknown_range_is_refused():
    with pytest.raises(KeyError):
        _history(_Fetcher()).history("5Y")


@pytest.fixture
def hub_server():
    def serve(history):
        app = hub.HubDashboardApp(account_history=history)
        server = hub.make_server("127.0.0.1", 0, app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address[1]

    servers: list = []
    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def _get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    return resp.status, resp.read()


def test_hub_serves_history_errors_and_the_chart_assets(hub_server):
    port = hub_server(_history(_Fetcher()))
    status, body = _get(port, "/api/equity_history?range=1W")
    payload = json.loads(body)
    assert status == 200 and payload["range"] == "1W" and payload["basis"] == "intraday"
    status, body = _get(port, "/api/equity_history?range=bogus")
    assert status == 400 and json.loads(body)["ok"] is False

    status, body = _get(port, "/")
    page = body.decode()
    assert status == 200 and CHART_LIB_SCRIPT in page and "/static/equity_chart.js" in page
    status, body = _get(port, CHART_LIB_URL)
    assert status == 200 and body == CHART_LIB_FILE.read_bytes()
    status, body = _get(port, "/static/equity_chart.js")
    assert status == 200 and b"/api/equity_history" in body


def test_hub_reports_broker_failure_as_bad_gateway(hub_server):
    def broken(params):
        raise RuntimeError("HTTP 503 from broker")

    port = hub_server(AccountHistory(broken, account="paper"))
    status, body = _get(port, "/api/equity_history?range=1D")
    payload = json.loads(body)
    assert status == 502 and payload["ok"] is False and "HTTP 503" in payload["error"]


def test_hub_builds_no_broker_client_until_the_chart_asks():
    app = hub.HubDashboardApp()
    assert app._account_history is None
