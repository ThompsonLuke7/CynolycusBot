import base64
import json
from datetime import date, datetime, timezone

import pytest

from core.swing_watchlist import watch_items as W

NOW = datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)   # Friday 12:00 ET
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _img(raw=PNG, kind="image/png"):
    return {"type": kind, "data": "data:%s;base64,%s" % (kind, base64.b64encode(raw).decode())}


def test_add_suggests_the_setup_from_the_note_and_sets_the_window(tmp_path):
    st = W.WatchStore(tmp_path)
    item = st.add(ticker="$mu", note="ER drop, look for bottoming/reversal over the next few sessions", now=NOW, price=600.0)
    assert item["ticker"] == "MU" and item["setup"] == "reversal" and item["status"] == "active"
    assert item["created_session"] == "2026-12-18"
    assert item["expires_session"] == W.add_sessions(date(2026, 12, 18), W.DEFAULT_SESSIONS).isoformat()
    assert st.items()[0]["id"] == item["id"]
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "created" and events[0]["ticker"] == "MU"


def test_weekend_notes_belong_to_the_last_session(tmp_path):
    sat = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)
    item = W.WatchStore(tmp_path).add(ticker="AAPL", now=sat, setup="breakout")
    assert item["created_session"] == "2026-12-18"


def test_level_direction_comes_from_the_price_when_not_given(tmp_path):
    st = W.WatchStore(tmp_path)
    assert st.add(ticker="AAA", setup="level", level=90, now=NOW, price=100.0)["level_dir"] == "below"
    assert st.add(ticker="BBB", setup="level", level=110, now=NOW, price=100.0)["level_dir"] == "above"
    with pytest.raises(ValueError, match="needs a level"):
        st.add(ticker="CCC", setup="level", now=NOW, price=100.0)
    with pytest.raises(ValueError, match="above or below"):
        st.add(ticker="DDD", setup="level", level=5, now=NOW, price=None)


@pytest.mark.parametrize("kwargs, msg", [
    ({"ticker": "bad ticker!"}, "invalid ticker"),
    ({"ticker": "AAA", "setup": "moonshot"}, "unknown setup"),
    ({"ticker": "AAA", "sessions": 0}, "1 to 60"),
    ({"ticker": "AAA", "note": "x" * 2001}, "longer than"),
    ({"ticker": "AAA", "images": [_img()] * 5}, "at most 4"),
    ({"ticker": "AAA", "images": [_img(b"GIF89a....", "image/png")]}, "does not match"),
    ({"ticker": "AAA", "images": [_img(PNG, "image/gif")]}, "PNG, JPEG or WebP"),
    ({"ticker": "AAA", "images": [{"type": "image/png", "data": "!!!"}]}, "base64"),
])
def test_add_validates_input(tmp_path, kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        W.WatchStore(tmp_path).add(now=NOW, **kwargs)
    assert W.WatchStore(tmp_path).items() == []


def test_images_are_stored_served_by_safe_name_and_deleted_with_the_note(tmp_path):
    st = W.WatchStore(tmp_path)
    item = st.add(ticker="MU", now=NOW, images=[_img()])
    name = item["images"][0]
    assert st.image_path(name).read_bytes() == PNG
    with pytest.raises(ValueError):
        st.image_path("../items.json")
    st.delete(item["id"], now=NOW)
    assert st.items() == [] and not (tmp_path / "images" / name).exists()


def test_update_extends_closes_and_reopens(tmp_path):
    st = W.WatchStore(tmp_path)
    item = st.add(ticker="MU", now=NOW)
    out = st.update(item["id"], now=NOW, extend=10)
    assert out["expires_session"] == W.add_sessions(date.fromisoformat(item["expires_session"]), 10).isoformat()
    out = st.update(item["id"], now=NOW, status="done")
    assert out["status"] == "done" and out["closed_at"]
    out = st.update(item["id"], now=NOW, extend=5)   # extending a closed note reopens it
    assert out["status"] == "active" and out["closed_at"] is None
    with pytest.raises(KeyError):
        st.update("0" * 12, now=NOW, status="done")
    with pytest.raises(ValueError):
        st.update(item["id"], now=NOW, status="maybe")


def test_ready_is_recorded_once_per_session(tmp_path):
    st = W.WatchStore(tmp_path)
    item = st.add(ticker="MU", now=NOW)
    assert st.mark_ready(item["id"], date(2026, 12, 18), NOW, provisional=True, detail="x") is True
    assert st.mark_ready(item["id"], date(2026, 12, 18), NOW, provisional=False, detail="x") is False
    assert st.mark_ready(item["id"], date(2026, 12, 21), NOW, provisional=False, detail="x") is True
    saved = st.items()[0]
    assert saved["ready_first_session"] == "2026-12-18" and saved["ready_last_session"] == "2026-12-21"


def _item(**kw):
    base = {"id": "a" * 12, "ticker": "MU", "setup": "reversal", "status": "active", "level": None,
            "level_dir": None, "expires_session": "2027-01-15"}
    return {**base, **kw}


def _ev(**kw):
    base = {"pivot_state": "", "cont_state": "", "cont_kind": None, "close": 100.0, "low": 98.0, "atr": 2.0,
            "pivot_plan": {"entry": 100.0}, "cont_plan": None}
    return {**base, **kw}


def test_evaluate_matches_the_awaited_setup_only():
    d = date(2026, 12, 18)
    assert W.evaluate(_item(), _ev(pivot_state="trigger"), d)["status"] == "ready"
    assert W.evaluate(_item(), _ev(pivot_state="trigger"), d)["plan"] == {"entry": 100.0}
    assert W.evaluate(_item(), _ev(pivot_state="setup"), d)["status"] == "setting_up"
    assert W.evaluate(_item(), _ev(cont_state="trigger", cont_kind="breakout"), d)["status"] == "waiting"
    assert W.evaluate(_item(setup="breakout"), _ev(cont_state="confirmed", cont_kind="breakout"), d)["status"] == "ready"
    assert W.evaluate(_item(setup="any"), _ev(cont_state="trigger", cont_kind="pullback"), d)["status"] == "ready"
    assert W.evaluate(_item(status="done"), _ev(pivot_state="trigger"), d)["status"] == "closed"
    assert W.evaluate(_item(), None, d)["status"] == "no_data"


def test_evaluate_levels_use_an_atr_band():
    d = date(2026, 12, 18)
    below = _item(setup="level", level=97.9, level_dir="below")
    assert W.evaluate(below, _ev(low=98.0), d)["status"] == "ready"         # within 0.1 ATR counts as a touch
    assert W.evaluate(below, _ev(low=99.0, close=99.5), d)["status"] == "setting_up"
    assert W.evaluate(below, _ev(low=101.0, close=104.0), d)["status"] == "waiting"
    above = _item(setup="level", level=100.1, level_dir="above")
    assert W.evaluate(above, _ev(close=100.0), d)["status"] == "ready"
    assert W.evaluate(above, _ev(close=99.0), d)["status"] == "setting_up"


def test_expired_notes_stay_ready_on_the_day_they_fire_but_otherwise_expire():
    item = _item(expires_session="2026-12-17")
    assert W.evaluate(item, _ev(), date(2026, 12, 18))["status"] == "expired"
    assert W.evaluate(item, _ev(pivot_state="trigger"), date(2026, 12, 18))["status"] == "ready"


def test_suggest_setup():
    assert W.suggest_setup("breaking out of a flag") == "breakout"
    assert W.suggest_setup("pullback to the 50 day") == "pullback"
    assert W.suggest_setup("just a name") is None


# ---------------------------------------------------------------- move alerts
def _bar(**kw):
    """A watched name's live bar: prior close 100, ATR 4, trading at 103 near the day's high on 2x volume."""
    base = {"close": 103.0, "prev_close": 100.0, "atr": 4.0, "low": 99.5, "high": 103.4, "open": 100.2, "clv": 0.9,
            "rvol": 2.0, "prior5_pct": -0.06, "live_bar": True}
    return {**base, **kw}


TODAY = date(2026, 12, 18)


def test_move_alert_needs_a_climb_and_fuel():
    item = _item(setup="breakout")
    mv = W.move_check(item, _bar(), [], TODAY)
    assert mv["active"] and mv["fuel"] == "volume" and mv["up_atr"] == pytest.approx(0.75)
    assert "+3.0%" in mv["why"] and "\u22126.0% over the prior 5 sessions" in mv["why"]
    news = [{"headline": "wins a contract", "time": "2026-12-18 10:42", "catalyst": True}]
    chatter = [{"headline": "could be building a more profitable business", "catalyst": False}]
    assert W.move_check(item, _bar(rvol=1.1), news, TODAY)["fuel"] == "news"          # a catalyst alone is enough
    assert not W.move_check(item, _bar(rvol=1.1), chatter, TODAY)["active"]           # general news is not fuel
    er = {"date": "2026-12-18", "timing": "BMO", "known": "2026-12-18 07:00"}
    mv = W.move_check(item, _bar(rvol=1.1), [], TODAY, er)
    assert mv["active"] and mv["fuel"] == "earnings" and "earnings out 12-18 07:00 ET" in mv["why"]
    assert not W.move_check(item, _bar(rvol=1.1), [], TODAY)["active"]                # climbing, no fuel
    assert not W.move_check(item, _bar(rvol=None), [], TODAY)["active"]               # volume not readable yet
    assert not W.move_check(item, _bar(clv=0.3), news, TODAY)["active"]               # spiked and faded
    assert not W.move_check(item, _bar(close=101.0, high=101.2, low=99.9, clv=0.85), news, TODAY)["active"]  # +0.25 ATR


def test_move_alert_counts_a_rebound_off_the_low_below_the_prior_close():
    # opened down, fell to 95, back to 99.8 (1.2 ATR off the low, above the open) on volume
    mv = W.move_check(_item(setup="reversal"), _bar(close=99.8, low=95.0, high=100.0, open=96.0, clv=0.96), [], TODAY)
    assert mv["active"] and "off today's low" in mv["why"]


def test_move_alert_does_not_apply_to_dip_levels_closed_or_expired_notes():
    assert W.move_check(_item(setup="level", level=90.0, level_dir="below"), _bar(), [], TODAY) is None
    assert W.move_check(_item(setup="level", level=110.0, level_dir="above"), _bar(), [], TODAY)["active"]
    assert W.move_check(_item(status="dismissed"), _bar(), [], TODAY) is None
    assert W.move_check(_item(expires_session="2026-12-10"), _bar(), [], TODAY) is None
    assert W.move_check(_item(), None, [], TODAY) is None


def test_alert_is_recorded_once_per_session(tmp_path):
    st = W.WatchStore(tmp_path)
    item = st.add(ticker="MU", note="breakout watch", now=NOW, price=100.0)
    mv = W.move_check(st.items()[0], _bar(), [{"headline": "h1", "catalyst": True}], TODAY)
    assert st.mark_alert(item["id"], TODAY, NOW, provisional=True, move=mv)
    assert not st.mark_alert(item["id"], TODAY, NOW, provisional=True, move=mv)
    saved = st.items()[0]
    assert saved["alert_last_session"] == "2026-12-18" and saved["alert_count"] == 1 and saved["alert_price"] == 103.0
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    alerts = [e for e in events if e["event"] == "alert"]
    assert len(alerts) == 1 and alerts[0]["version"] == W.MOVE_VERSION and alerts[0]["news"] == ["h1"]
    assert st.mark_alert(item["id"], date(2026, 12, 21), NOW, provisional=False, move=mv)
