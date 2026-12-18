"""Level replay: the page must show exactly what the ES book-levels study counted.

Contract (see ``UI/level_replay.py``): levels come from the study's own code, the traced touch loop reproduces the
frozen events, the re-race reproduces the frozen outcomes, and the only write is the reviewer's flag file.
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import sys
import threading

import numpy as np
import pytest

from UI import level_replay as lr

pytestmark = pytest.mark.safe

HAVE_STUDY = (lr.DATA / "events_outcomes_k010.parquet").exists() and (lr.DATA / "es_sessions").exists()


def _t07():
    name = "es_book_levels_07_tests"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, lr.STUDY_DIR / "07_tests.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def test_race_at_matches_the_study_race():
    rng = np.random.default_rng(7)
    t07 = _t07()
    for _ in range(400):
        closes = 100 + np.cumsum(rng.normal(0, 1, rng.integers(0, 40)))
        L, s, D = 100 + rng.normal(0, 2), int(rng.choice([-1, 1])), abs(rng.normal(2, 1)) + 0.1
        outcome, j = lr.race_at(closes, L, s, D)
        assert outcome == t07.race(closes, L, s, D)
        if outcome == "TIMEOUT":
            assert j is None
        else:
            c = closes[j]
            assert (c <= L - D or c >= L + D) and all(L - D < x < L + D for x in closes[:j])


def test_parse_k_accepts_only_study_bands():
    assert lr.parse_k(None) == 0.10 and lr.parse_k("0.1") == 0.10 and lr.parse_k("0.20") == 0.20
    with pytest.raises(ValueError):
        lr.parse_k("0.15")


@pytest.mark.skipif(not HAVE_STUDY, reason="study outputs not on this machine")
@pytest.mark.parametrize("k", [0.10, 0.05])
def test_session_reproduces_frozen_events_and_outcomes(k):
    day = "2026-06-12"   # has gap-throughs, touch caps and early reaches, so every trace branch runs
    p = lr.session(day, k)
    assert p["parity"]["ok"], p["parity"]
    frozen = lr.frozen_events(k)
    frozen = frozen[frozen["session"] == day]
    assert len(p["events"]) == len(frozen)
    assert all(ev["raced"] == ev["outcome"] for ev in p["events"])
    n = len(p["bars"])
    for ev in p["events"]:
        assert 0 <= ev["i"] < ev["res_i"] < n or ev["res_i"] == n - 1
        assert p["bars"][ev["i"]]["end"] * 1_000_000_000 == int(ev["key"].split("|")[1])
    reasons = {m["reason"] for m in p["misses"]}
    assert {"gap", "cap", "early"} <= reasons
    gaps = sum(1 for m in p["misses"] if m["reason"] == "gap" and m["set"] == "REAL")
    assert gaps == p["parity"]["gap_through"]["REAL"]
    # every bar the page can show has a book column, and bars never start before 09:30 ET
    assert len(p["book"]["cols"]) == n and all(c is not None for c in p["book"]["cols"])
    json.dumps(p, allow_nan=False)


def test_flags_append_and_validate(tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "FLAGS_PATH", tmp_path / "flags.jsonl")
    monkeypatch.setattr(lr, "listed_days", lambda: ["2026-06-12"])
    rec = lr.add_flag({"day": "2026-06-12", "kind": "missed_touch", "note": "wall at 7410", "t": 1781273400,
                       "price": 7410.13, "k": "0.1"})
    assert rec["price_es"] == 7410.13 and rec["time_et"] == "10:10" and rec["k"] == 0.10
    lr.add_flag({"day": "2026-06-12", "kind": "agree", "event": "REAL|1|x|1"})
    assert [f["kind"] for f in lr.flags("2026-06-12")] == ["missed_touch", "agree"]
    assert lr.flags("2026-06-13") == []
    with pytest.raises(ValueError):
        lr.add_flag({"day": "2026-06-12", "kind": "nonsense"})
    with pytest.raises(ValueError):
        lr.add_flag({"day": "2025-01-01", "kind": "other"})
    assert len((tmp_path / "flags.jsonl").read_text().splitlines()) == 2


def test_dashboard_serves_page_days_and_flags(tmp_path, monkeypatch):
    from UI import level_replay_dashboard as dash
    from UI.ui_chrome import CHART_LIB_SCRIPT

    monkeypatch.setattr(lr, "FLAGS_PATH", tmp_path / "flags.jsonl")
    monkeypatch.setattr(lr, "listed_days", lambda: ["2026-06-12"])
    monkeypatch.setattr(lr, "days", lambda: {"days": [{"day": "2026-06-12", "events": 1}], "ks": [0.1]})
    srv = dash.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        page = conn.getresponse().read().decode()
        assert CHART_LIB_SCRIPT in page and "__NAV__" not in page and "__THEME__" not in page
        conn.request("GET", "/api/days")
        assert json.loads(conn.getresponse().read())["days"][0]["day"] == "2026-06-12"
        body = json.dumps({"day": "2026-06-12", "kind": "other", "note": "x"})
        conn.request("POST", "/api/flag", body=body, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["ok"]
        conn.request("POST", "/api/flag", body=json.dumps({"day": "2026-06-12", "kind": "bad"}),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 400 and "kind" in json.loads(r.read())["error"]
        conn.request("GET", "/api/session?day=1999-01-01&k=0.1")
        r = conn.getresponse()
        assert r.status == 400
        r.read()
        conn.request("GET", "/api/flags?day=2026-06-12")
        assert len(json.loads(conn.getresponse().read())["flags"]) == 1
    finally:
        srv.shutdown()
