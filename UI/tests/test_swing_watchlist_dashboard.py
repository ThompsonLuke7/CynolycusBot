import base64
import http.client
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from core.swing_watchlist import watch_items as W
from core.swing_watchlist.tests.synth import walk, with_pivot
from UI import swing_watchlist_dashboard as dash

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _write_bars(root, name, df):
    out = df.reset_index().rename(columns={"session": "timestamp"})
    out["timestamp"] = (pd.to_datetime(out["timestamp"]) + pd.Timedelta(hours=5)).dt.tz_localize("UTC")
    out.insert(0, "symbol", name)
    out.to_parquet(root / f"{name}.parquet", index=False)


@pytest.fixture()
def stack(tmp_path):
    bars = tmp_path / "bars"
    bars.mkdir()
    frames = {"SPY": walk(300, seed=1, price=500, volume=5e7), "QQQ": walk(300, seed=2, price=400, volume=3e7),
              "IWM": walk(300, seed=3, price=200, volume=2e7), "PIVT": with_pivot(walk(284, seed=99, price=80, volume=3e7))}
    for i in range(6):
        frames[f"N{i:02d}"] = walk(300, seed=10 + i, price=50 + i, volume=1e6 * (1 + i))
    for k, df in frames.items():
        _write_bars(bars, k, df)
    universe = pd.DataFrame({"ticker": list(frames), "asset_type": "stock", "theme_1": "semis_compute", "theme_2": None,
                             "theme_3": None, "is_eligible": True, "px": 50.0, "avg_dollar_volume_20d": 1e8})
    universe.to_csv(tmp_path / "universe.csv", index=False)
    last = frames["SPY"].index[-1]
    clock_now = datetime(last.year, last.month, last.day, 23, 0, tzinfo=timezone.utc)   # after that session
    app = dash.SwingWatchlistApp(bars_dir=bars, universe_csv=tmp_path / "universe.csv", collector_root=tmp_path / "none",
                                 store=W.WatchStore(tmp_path / "watch"), events_loader=lambda: None,
                                 scan_log_dir=tmp_path / "scans", clock=lambda: clock_now, modules=False,
                                 personal_bars=lambda ticker, now: None, sip_dirs=(), fund_table=None,
                                 news_path=tmp_path / "news.parquet", trading_universe=None, dealer_root=None,
                                 snapshot_root=tmp_path / "snaps", orders_loader=None)
    app.refresh()
    server = dash.make_server("127.0.0.1", 0, app, start=False)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], app, tmp_path
    server.shutdown()


def _call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    hdrs.update(headers or {})
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, raw


def test_page_uses_relative_urls_and_the_local_chart_library(stack):
    port, _, _ = stack
    status, html = _call(port, "GET", "/")
    text = html.decode()
    assert status == 200 and "Swing Watchlist" in text and "cyno-nav" in text
    assert 'src="static/lightweight-charts.js"' in text and "fetch(url" in text and "'api/scan'" in text
    assert _call(port, "GET", "/static/lightweight-charts.js")[0] == 200


def test_scan_lists_the_planted_pivot_and_logs_the_completed_session(stack):
    port, app, tmp = stack
    status, raw = _call(port, "GET", "/api/scan")
    d = json.loads(raw)
    assert status == 200 and d["live"] and d["basis"] == "completed"
    assert d["top"][0]["ticker"] == "PIVT" and d["top"][0]["themes"] == ["semis compute"]
    assert (tmp / "scans" / f"{d['as_of']}.parquet").exists()
    status, raw = _call(port, "GET", "/api/state")
    assert status == 200 and json.loads(raw)["state"] == "ready"


def test_replay_of_an_earlier_session_and_bad_dates(stack):
    port, app, _ = stack
    earlier = app.panel.frames["SPY"].index[-20].date().isoformat()
    status, raw = _call(port, "GET", f"/api/scan?as_of={earlier}")
    assert status == 200 and json.loads(raw)["as_of"] == earlier and not json.loads(raw)["live"]
    assert _call(port, "GET", "/api/scan?as_of=2099-01-02")[0] == 400
    assert _call(port, "GET", "/api/scan?as_of=2026-12-19")[0] == 400   # a Saturday


def test_chart_and_lookup(stack):
    port, app, _ = stack
    status, raw = _call(port, "GET", "/api/chart?ticker=PIVT")
    d = json.loads(raw)
    assert status == 200 and len(d["candles"]) == dash.CHART_SESSIONS and d["setups"]["pivot"]["state"] == "trigger"
    assert d["setups"]["pivot"]["plan"]["targets"]
    earlier = app.panel.frames["PIVT"].index[-5].date().isoformat()
    d = json.loads(_call(port, "GET", f"/api/chart?ticker=PIVT&as_of={earlier}&hindsight=1")[1])
    assert d["candles"][-1]["time"] == earlier and len(d["after"]) == 4
    d = json.loads(_call(port, "GET", "/api/lookup?ticker=pivt")[1])
    assert d["ticker"] == "PIVT" and d["pivot_state"] == "trigger"
    assert _call(port, "GET", "/api/lookup?ticker=ZZZZ")[0] == 404


def test_watch_notes_round_trip_with_an_image(stack):
    port, _, _ = stack
    img = {"type": "image/png", "data": base64.b64encode(PNG).decode()}
    status, raw = _call(port, "POST", "/api/watch", {"ticker": "PIVT", "note": "ER drop, look for a bottom", "images": [img]})
    d = json.loads(raw)
    assert status == 200
    item = d["items"][0]
    assert item["setup"] == "reversal" and item["eval"]["status"] == "ready" and item["created_price"] > 0
    status, data = _call(port, "GET", f"/api/image?name={item['images'][0]}")
    assert status == 200 and data == PNG
    status, raw = _call(port, "POST", "/api/watch/update", {"id": item["id"], "status": "done"})
    assert json.loads(raw)["items"][0]["eval"]["status"] == "closed"
    status, raw = _call(port, "POST", "/api/watch/delete", {"id": item["id"]})
    assert status == 200 and json.loads(raw)["items"] == []
    assert _call(port, "POST", "/api/watch", {"ticker": "bad ticker"})[0] == 400


def test_writes_need_json_and_a_loopback_host(stack):
    port, _, _ = stack
    status, _ = _call(port, "POST", "/api/watch", b"ticker=MU", {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 415
    assert _call(port, "GET", "/api/scan", headers={"Host": "evil.example"})[0] == 403
    assert _call(port, "POST", "/api/watch", {"ticker": "MU"}, {"Host": "evil.example"})[0] == 403
    assert _call(port, "GET", "/api/image?name=../../etc/passwd")[0] == 400


def test_watched_name_climbing_on_volume_and_news_raises_one_alert_and_moves_to_the_top(stack):
    from core.swing_watchlist import scan as S

    _, app0, tmp = stack
    last = app0.panel.frames["SPY"].index[-1].date()
    today = S.next_trading_day(last)
    now = datetime(today.year, today.month, today.day, 16, 0, tzinfo=timezone.utc)   # 11:00 ET
    rows = {}
    for t, df in app0.panel.frames.items():
        c, v = float(df["close"].iat[-1]), float(df["volume"].iloc[-20:].mean())
        rows[t] = {"open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": v * 0.5}
    c, v = float(app0.panel.frames["N00"]["close"].iat[-1]), float(app0.panel.frames["N00"]["volume"].iloc[-20:].mean())
    rows["N00"] = {"open": c, "high": c * 1.05, "low": c * 0.995, "close": c * 1.045, "volume": v * 2.0}   # 4x paced
    forming = S.Forming(day=today, bars=pd.DataFrame.from_dict(rows, orient="index").rename_axis("symbol"),
                        pace=0.5, at=now, complete=False)
    pub = pd.Timestamp(now) - pd.Timedelta(minutes=20)
    pd.DataFrame({"ticker": ["N00", "N00"], "timestamp": [pub, pub], "headline": ["N00 wins a contract", "N00 shares up 4%"],
                  "source": ["alpaca_news"] * 2, "catalyst_family": ["contract_partnership", "company_news"],
                  "catalyst_subtype": ["commercial_deal", "general_company_news"], "catalyst_score": [0.7, 0.2],
                  "information_direction": ["forward_looking", "price_recap"], "received_at": [pub, pub],
                  "scored_at": [pub, pub]}).to_parquet(tmp / "news.parquet", index=False)
    app = dash.SwingWatchlistApp(bars_dir=tmp / "bars", universe_csv=tmp / "universe.csv", collector_root=tmp / "none",
                                 store=W.WatchStore(tmp / "watch2"), events_loader=lambda: None, scan_log_dir=None,
                                 clock=lambda: now, modules=False, personal_bars=lambda ticker, now: None, sip_dirs=(),
                                 fund_table=None, news_path=tmp / "news.parquet", trading_universe=None)
    app.live_target = lambda _now: (today, forming)
    app.refresh()
    app.add_watch({"ticker": "N00", "note": "drifting lower all week; breakout watch on volume or news"})
    app.add_watch({"ticker": "N01", "note": "reversal watch"})
    app.refresh()
    app.refresh()                                   # a second poll must not log a second alert
    w = app.watch()
    first = w["items"][0]
    assert first["ticker"] == "N00" and first["moving"] and first["move"]["active"] and first["move"]["live"]
    assert first["move"]["fuel"] == "volume + news" and [n["headline"] for n in first["news"]] == ["N00 wins a contract"]
    assert first["alert_last_session"] == today.isoformat() and first["alert_count"] == 1
    assert not w["items"][1]["moving"] and w["live"]
    assert app.state()["n_moving"] == 1
    events = [json.loads(x) for x in (tmp / "watch2" / "events.jsonl").read_text().splitlines()]
    assert [e["ticker"] for e in events if e["event"] == "alert"] == ["N00"]
    # the watched name joins the ranked pool and is flagged as yours
    scan = app.scan()
    assert scan["counts"]["watched"] == 2 and scan["basis"] == "forming"


def test_dossier_and_board_are_ticker_first(stack):
    port, app, tmp = stack
    status, raw = _call(port, "GET", "/api/dossier?ticker=pivt")
    d = json.loads(raw)
    assert status == 200 and d["ticker"] == "PIVT" and d["setup"]["pivot_state"] == "trigger"
    assert set(d["ladder"]) == {"day", "swing"} and d["ladder"]["day"][0]["price"] >= d["ladder"]["day"][-1]["price"]
    assert {x["source"] for x in d["ladder"]["day"]} == {"daily"}   # no minute bars, no options snapshot here
    assert d["levels"]["day"]["pdh"] and d["atr"] > 0 and d["modules"] == [] and d["options"]["latest"] is None
    assert d["peers"]["n"] >= 5 and d["peers"]["themes"] == ["semis compute"] and "SPY" in d["peers"]["index"]
    assert any("minute bars" in n for n in d["notes"])
    assert _call(port, "GET", "/api/dossier?ticker=NOPE")[0] == 404
    assert json.loads(_call(port, "GET", "/api/board")[1])["rows"] == []
    _call(port, "POST", "/api/watch", {"ticker": "PIVT", "note": "bounce?", "setup": "reversal"})
    b = json.loads(_call(port, "GET", "/api/board")[1])
    row = b["rows"][0]
    assert row["ticker"] == "PIVT" and row["pivot_state"] == "trigger" and row["peers"]["n"] >= 5 and "peers" not in row["peers"]
    w = json.loads(_call(port, "GET", "/api/watch")[1])
    assert w["items"][0]["peers"]["n"] >= 5


def test_dossier_reads_module_records_and_bot_orders(tmp_path):
    from core.swing_watchlist.tests.test_dossier import _full, _orders, _run

    bars = tmp_path / "bars"
    bars.mkdir()
    frames = {"SPY": walk(300, seed=1, price=500, volume=5e7), "MU": walk(300, seed=5, price=600, volume=3e7)}
    for k, df in frames.items():
        _write_bars(bars, k, df)
    pd.DataFrame({"ticker": list(frames), "asset_type": "stock", "theme_1": "semis_compute", "theme_2": None,
                  "theme_3": None, "is_eligible": True, "px": 50.0, "avg_dollar_volume_20d": 1e8}).to_csv(tmp_path / "u.csv", index=False)
    last = frames["SPY"].index[-1]
    now = datetime(last.year, last.month, last.day, 23, 0, tzinfo=timezone.utc)
    run_at = datetime(last.year, last.month, last.day, 19, 37, tzinfo=timezone.utc)
    _run(tmp_path / "archive", "multi_ticker_swing_htf", run_at, _full(pick="MU"))
    orders = _orders()
    orders["recorded_at"] = orders["first_fill_at"] = run_at.isoformat()
    orders.loc[orders["side"] == "sell", "status"] = "unfilled"
    app = dash.SwingWatchlistApp(bars_dir=bars, universe_csv=tmp_path / "u.csv", collector_root=tmp_path / "none",
                                 store=W.WatchStore(tmp_path / "watch"), events_loader=lambda: None, scan_log_dir=None,
                                 clock=lambda: now, archive_root=tmp_path / "archive", personal_bars=lambda t, n: None,
                                 sip_dirs=(), fund_table=None, news_path=None, trading_universe=None, dealer_root=None,
                                 snapshot_root=tmp_path / "snaps", orders_loader=lambda: orders)
    app.refresh()
    d = app.dossier("MU")
    htf = next(m for m in d["modules"] if m["module"] == "multi_ticker_swing_htf")
    assert htf["selected"] and htf["rank"] == 1.0 and htf["picks_n"] == 1
    assert {h["symbol"] for h in d["holdings"]} == {"MU261218C00600000", "MU261120C00700000"}   # sells unfilled here
    assert any(a["label"] == "HTF swing" and a["status"] == "filled" for a in d["actions"])
    row = app.board()["rows"]
    assert row == []   # no watch notes
