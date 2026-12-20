from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from core.swing_watchlist import dossier as D

ET = ZoneInfo("America/New_York")


def _et(day: str, hm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}:00").replace(tzinfo=ET)


def _run(root, module, ts: datetime, rows: list[tuple], run="abcdef123456"):
    """rows: (ticker, score, rank, selected, gate)."""
    df = pd.DataFrame(rows, columns=["ticker", "score", "rank", "selected", "gate_reason"])
    df["decision_ts"] = pd.Timestamp(ts).tz_convert("UTC")
    df["side"] = "long"
    local = ts.astimezone(ET)   # partition_path names files by ET date and time
    d = root / module / local.strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{local.strftime('%H%M%S')}_{run}.parquet", index=False)


def _full(n=60, pick="AAA", gate="top_k"):
    rows = [(f"T{i:02d}", i / n, np.nan, False, gate) for i in range(n)]
    rows.append((pick, 0.99, 1.0, True, None))
    if pick != "MU":
        rows.append(("MU", 0.5, 7.0, False, "top_k"))
    return rows


def test_module_board_respects_the_cutoff_and_reads_the_newest_run_that_scored_the_name(tmp_path):
    _run(tmp_path, "meta_ranker", _et("2026-11-24", "16:30"), _full(pick="MU"))
    _run(tmp_path, "meta_ranker", _et("2026-11-25", "09:35"), _full(pick="AAA"))
    _run(tmp_path, "meta_ranker", _et("2026-11-25", "14:37"), [("MU", 0.9, 1.0, True, None)] + _full(pick="BBB")[:-1])
    _run(tmp_path, "multi_ticker_swing_30m", _et("2026-11-25", "10:08"), _full(pick="ZZZ"))
    _run(tmp_path, "multi_ticker_swing_30m", _et("2026-11-25", "10:11"), [("CLDX", 0.1, np.nan, False, "conviction")])
    _run(tmp_path, "multi_ticker_swing_30m", _et("2026-11-25", "10:15"), [("MU", 0.2, np.nan, False, "positive_ev")])
    idx = D.ArchiveIndex(tmp_path)

    board = {r["module"]: r for r in D.module_board(idx.frames(date(2026, 11, 25), _et("2026-11-25", "12:00"), "MU"), "MU")}
    meta = board["meta_ranker"]
    assert meta["run_at"].startswith("2026-11-25T09:35") and not meta["selected"] and meta["rank"] == 7.0
    assert meta["gate"] == "top_k" and "ranked below the picks" in meta["gate_text"]
    assert meta["picks_n"] == 1 and meta["last_pick_at"].startswith("2026-11-24T16:30")   # the 14:37 pick is after the cutoff
    assert 0 < meta["score_pct"] < 1 and not meta["partial"]
    swing = board["multi_ticker_swing_30m"]   # newest run that scored MU: a 1-name partial scan, so no percentile
    assert swing["run_at"].startswith("2026-11-25T10:15") and swing["partial"] and swing["score_pct"] is None
    assert swing["gate_text"] == D.GATE_TEXT["positive_ev"]
    assert board["momentum_expansion"]["status"] == "no run on record"
    assert "spy_day_trader" not in board

    later = {r["module"]: r for r in D.module_board(idx.frames(date(2026, 11, 25), _et("2026-11-25", "20:00"), "MU"), "MU")}
    assert later["meta_ranker"]["selected"] and later["meta_ranker"]["picks_n"] == 2 and later["meta_ranker"]["gate"] is None


def test_module_board_marks_a_name_no_run_scored(tmp_path):
    _run(tmp_path, "dealer_ranker", _et("2026-11-25", "15:33"), _full())
    idx = D.ArchiveIndex(tmp_path)
    board = {r["module"]: r for r in D.module_board(idx.frames(date(2026, 11, 25), _et("2026-11-25", "20:00"), "QQQ"), "QQQ")}
    assert board["dealer_ranker"]["scored"] is False and "not scored" in board["dealer_ranker"]["status"]


def _orders():
    rows = [
        # module, symbol, side, status, recorded, filled_qty, price, first_fill
        ("multi_ticker_swing_htf", "MU261218C00600000", "buy", "filled", "2026-11-25T19:37:16Z", 1, 59.4, "2026-11-25T19:42:52Z"),
        ("multi_ticker_swing_htf", "MU261218C00600000", "sell", "filled", "2026-12-01T14:37:05Z", 1, 109.45, "2026-12-01T14:37:05Z"),
        ("intraday_structure", "MU261106P00800000", "sell", "filled", "2026-11-05T14:34:00Z", 1, 47.85, "2026-11-05T14:34:00Z"),
        ("intraday_structure", "MU261120C00700000", "buy", "filled", "2026-11-19T15:00:00Z", 1, 3.0, "2026-11-19T15:00:01Z"),
        ("momentum_expansion", "MU", "buy", "rejected", "2026-11-25T14:32:00Z", 0, np.nan, None),
        ("meta_ranker", "NVDA", "buy", "filled", "2026-11-25T14:32:00Z", 5, 180.0, "2026-11-25T14:32:01Z"),
    ]
    df = pd.DataFrame(rows, columns=["module", "symbol", "side", "status", "recorded_at", "filled_qty", "avg_fill_price",
                                     "first_fill_at"])
    df["ticker"] = df["symbol"].str.extract(r"^([A-Z]+)")[0]
    df["route"] = np.where(df["symbol"].str.len() > 6, "option", "equity")
    df["reason"] = "entry"
    df["ordered_qty"] = 1
    df["reject_message"] = np.where(df["status"] == "rejected", "insufficient options buying power", None)
    return df


def test_order_actions_lists_orders_and_open_positions_as_of_the_cutoff():
    o = _orders()
    at_close = D.order_actions(o, "MU", _et("2026-11-25", "20:00"))
    assert [h["symbol"] for h in at_close["holdings"]] == ["MU261218C00600000"]   # expired call and net sale dropped
    assert at_close["holdings"][0]["avg_entry"] == pytest.approx(59.4)
    assert at_close["actions"][0]["status"] == "filled" and at_close["actions"][0]["label"] == "HTF swing"
    assert any(a["status"] == "rejected" and "buying power" in a["reject"] for a in at_close["actions"])
    assert all(a["symbol"] != "NVDA" for a in at_close["actions"])
    before_fill = D.order_actions(o, "MU", _et("2026-11-25", "14:40"))
    assert before_fill["holdings"] == []   # ordered 14:37, filled 14:42
    after_exit = D.order_actions(o, "MU", _et("2026-12-02", "12:00"))
    assert after_exit["holdings"] == []
    assert D.order_actions(None, "MU", _et("2026-12-02", "12:00")) == {"actions": [], "holdings": []}


def test_option_expiry_parses_occ_symbols_only():
    assert D.option_expiry("MU261218C00600000") == date(2026, 12, 18)
    assert D.option_expiry("MU") is None and D.option_expiry("BRK.B") is None


def _snapshot(root, day: str, captured: str, put=600.0, call=650.0, weekly_exp=("2026-11-25", "2026-11-27")):
    rows = []
    for scope, exps, call_w in (("daily_week", list(weekly_exp), call), ("through_month", ["2026-12-18"], 700.0),
                                ("two_months", ["2026-12-18", "2027-01-15"], 700.0)):
        rows.append({"captured_at": captured, "fetched_at": captured, "symbol": "MU", "scope": scope, "scope_label": scope,
                     "spot": 630.0, "expirations": str(exps).replace("'", '"'), "total_gex": -7.2e6,
                     "above_gamma_flip": False, "put_wall": put, "call_wall": call_w, "gamma_flip": 637.46, "magnet": 635.0,
                     "next_magnet_above": 650.0, "next_magnet_below": 600.0, "vega_wall": 640.0, "ceiling": call_w,
                     "floor": put})
    d = root / day.replace("-", "")
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(d / "dealer_level_summary.parquet", index=False)


def test_options_levels_use_the_snapshot_in_force_and_the_newest_one(tmp_path):
    _snapshot(tmp_path, "2026-11-24", "2026-11-24T16:51:00-05:00")
    _snapshot(tmp_path, "2026-11-25", "2026-11-25T16:45:00-05:00", call=630.0)
    reader = D.SnapshotReader(tmp_path)
    live = D.options_levels(reader, "MU", date(2026, 11, 25), _et("2026-11-25", "12:00"), dealer_root=tmp_path / "none")
    assert live["latest"]["snapshot_date"] == "2026-11-24" and live["session"] is None
    weekly = live["latest"]["scopes"][0]
    assert weekly["label"] == "Weekly" and weekly["call_wall"] == 650.0 and weekly["gamma"] == "short" and not weekly["expired"]
    after = D.options_levels(reader, "MU", date(2026, 11, 25), _et("2026-11-25", "20:00"), dealer_root=tmp_path / "none")
    assert after["latest"]["snapshot_date"] == "2026-11-25" and after["session"]["snapshot_date"] == "2026-11-24"
    monday = D.options_levels(reader, "MU", date(2026, 11, 30), _et("2026-11-30", "10:00"), dealer_root=tmp_path / "none")
    assert monday["latest"]["scopes"][0]["expired"] and not monday["latest"]["scopes"][1]["expired"]
    assert D.options_levels(reader, "ZZZ", date(2026, 11, 25), _et("2026-11-25", "20:00"), dealer_root=tmp_path)["latest"] is None


def test_live_index_levels_only_on_the_viewed_session(tmp_path):
    (tmp_path / "SPY").mkdir()
    (tmp_path / "SPY" / "live_gamma_levels.json").write_text(
        '{"timestamp": "2026-12-18T20:59:17+00:00", "spot": 727.18, "put_wall": 727.0, "call_wall": 728.0, "gamma_flip": 720.8}')
    assert D.live_index_levels("SPY", date(2026, 12, 18), _et("2026-12-18", "16:30"), tmp_path)["call_wall"] == 728.0
    assert D.live_index_levels("SPY", date(2026, 12, 18), _et("2026-12-18", "15:00"), tmp_path) is None   # not yet written
    assert D.live_index_levels("SPY", date(2026, 12, 21), _et("2026-12-21", "10:00"), tmp_path) is None   # stale
    assert D.live_index_levels("MU", date(2026, 12, 18), _et("2026-12-18", "16:30"), tmp_path) is None


def test_minute_levels_ignore_stray_premarket_prints():
    day = date(2026, 12, 18)
    idx = pd.date_range(_et("2026-12-18", "04:00"), _et("2026-12-18", "10:30"), freq="1min", inclusive="left")
    n = len(idx)
    close = np.full(n, 810.0)
    df = pd.DataFrame({"minute": idx.tz_convert("UTC"), "open": close, "high": close + 1, "low": close - 1, "close": close,
                       "volume": 100.0})
    stray = idx.get_loc(pd.Timestamp(_et("2026-12-18", "07:00")))
    df.loc[stray, "high"] = 859.81   # the prior close printed inside a 811-813 bar
    rth = idx >= pd.Timestamp(_et("2026-12-18", "09:30"))
    df.loc[rth, ["open", "close"]] = 800.0
    df.loc[rth, "high"], df.loc[rth, "low"] = 802.0, 795.0
    m = D.minute_levels(df, day)
    assert m["premarket_high"] == 810.0 and m["premarket_low"] == 810.0
    assert m["or_high"] == 802.0 and m["or_low"] == 795.0 and m["or_complete"]
    assert m["vwap"] == pytest.approx((802 + 795 + 800) / 3)
    assert D.minute_levels(None, day) is None


def test_level_ladder_merges_equal_prices_and_anchors_confluence():
    items = [{"key": "low_20d", "price": 585.25, "source": "daily"}, {"key": "low_60d", "price": 585.25, "source": "daily"},
             {"key": "put_wall", "price": 600.0, "source": "options"}, {"key": "pdl", "price": 601.0, "source": "daily"},
             {"key": "pdc", "price": 629.79, "source": "daily"}, {"key": "magnet", "price": 635.0, "source": "options"},
             {"key": "ema20", "price": None, "source": "daily"}]
    lad = D.level_ladder(items, price=601.25, atr=67.8)
    assert [x["price"] for x in lad] == [635.0, 629.79, 601.0, 600.0, 585.25]
    assert lad[-1]["name"] == "20-day low \u00b7 60-day low" and lad[-1]["keys"] == ["low_20d", "low_60d"]
    by = {x["price"]: x for x in lad}
    assert by[600.0]["with"] == ["Prior-day low"] and by[600.0]["near"]
    assert by[635.0]["with"] == ["Prior close"]   # 5.2 <= 0.1 * 67.8
    assert by[585.25]["with"] == []   # same source never counts as confluence
    assert by[635.0]["dist_atr"] == pytest.approx((635 - 601.25) / 67.8)


def test_price_levels_use_prior_sessions_for_extremes():
    from core.swing_watchlist.setups import compute_features
    from core.swing_watchlist.tests.synth import walk

    h = walk(300, seed=3, price=100, volume=1e6)
    h.iloc[-1, h.columns.get_loc("high")] = h["high"].max() + 50   # today's spike must not move the 20-day high
    lv = D.price_levels(h, compute_features(h))
    assert lv["day"]["pdh"] == pytest.approx(h["high"].iat[-2])
    assert lv["swing"]["high_20d"] == pytest.approx(h["high"].iloc[-21:-1].max())
    assert lv["swing"]["high_52w"] == pytest.approx(h["high"].iloc[-253:-1].max())
    assert lv["swing"]["swing_high"] is not None and lv["atr"] > 0


def test_peers_and_confirmation():
    uni = pd.DataFrame({"theme_1": ["semis_compute", "memory_storage", "semis_compute", "banks", "semis_compute"],
                        "theme_2": ["memory_storage", None, None, None, None], "theme_3": None,
                        "avg_dollar_volume_20d": [5e9, 1e9, 3e9, 9e9, 1e8]},
                       index=["MU", "SNDK", "AMD", "JPM", "TINY"])
    themes, peers = D.theme_peers(uni, "MU", candidates={"MU", "SNDK", "AMD", "JPM"})
    assert themes == ["semis_compute", "memory_storage"] and peers == ["AMD", "SNDK"]   # TINY not loaded, JPM off-theme
    states = {"AMD": D.bar_state(100, 110, 90, 108, 105), "SNDK": D.bar_state(50, 52, 40, 42, 51),
              "SPY": D.bar_state(700, 705, 690, 704, 703)}
    c = D.confirmation(states, peers)
    assert c["n"] == 2 and c["upper_half"] == 1 and c["up"] == 1 and set(c["index"]) == {"SPY"}
    assert c["median_off_low"] == pytest.approx(np.median([108 / 90 - 1, 42 / 40 - 1]))
