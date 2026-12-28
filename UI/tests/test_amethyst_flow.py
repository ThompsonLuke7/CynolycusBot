from __future__ import annotations

from datetime import date, datetime, time, timezone

import pandas as pd
import pytest

from UI.amethyst_dashboard import AmethystDashboardApp, _PAGE
from UI.amethyst_flow import OptionTapeStore, occ_symbol

pytestmark = pytest.mark.safe

NOW = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)  # 10:00 ET, feed complete to 09:44
CALL = occ_symbol("QQQ", date(2026, 12, 4), "C", 655.0)
PUT = occ_symbol("QQQ", date(2026, 12, 4), "P", 655.0)


REGULAR = ([{"t": "2026-12-04T14:31:00.5Z", "p": 1.0, "s": 1, "c": "I"} for _ in range(98)]
           + [{"t": "2026-12-04T14:32:00Z", "p": 5.0, "s": 500, "c": "f"},
              {"t": "2026-12-04T14:33:00Z", "p": 5.0, "s": 500, "c": "A"}])  # the last is a cancel message


class FakeClient:
    """Answers each time window with the prints inside it: calls on the first page, puts on a second."""

    def __init__(self, calls=None, puts=None):
        self.calls = []
        self.trades = {CALL: REGULAR if calls is None else calls,
                       PUT: [{"t": "2026-12-04T14:40:00Z", "p": 2.0, "s": 50, "c": "S"}] if puts is None else puts}

    def get_option_trades(self, **params):
        self.calls.append(params)
        start, end = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        inside = {name: [t for t in trades if start <= pd.Timestamp(t["t"]) <= end] for name, trades in self.trades.items()}
        if params["page_token"] is None:
            return {"trades": {CALL: inside[CALL]}, "next_page_token": "more" if inside[PUT] else None}
        return {"trades": {PUT: inside[PUT]}}


def _query(store, **kwargs):
    return store.query(symbol="QQQ", expiry=date(2026, 12, 4), spot=655.2, strikes=[655.0], **kwargs)


def _load(store, **kwargs):
    """Query until the backfill from 07:30 ET is done (a few pages per query)."""
    for _ in range(20):
        out = _query(store, **kwargs)
        if not out["backfilling"]:
            return out
    raise AssertionError("tape never caught up")


def test_tape_commits_whole_windows_ranks_premium_and_drops_cancels():
    client = FakeClient()
    store = OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=None)

    out = _load(store, sort="premium")

    assert out["error"] is None and out["backfilling"] is False
    assert client.calls[0]["start"] == "2026-12-04T12:30:00Z"  # 07:30 ET, the early-morning option session
    assert out["tape_from"] == "2026-12-04T12:30:00+00:00"
    assert out["complete_through"] == "2026-12-04T14:44:00+00:00"
    assert out["cancel_messages"] == 1
    assert out["summary"]["trades"] == 100
    assert out["summary"]["call_contracts"] == 598 and out["summary"]["put_contracts"] == 50
    assert [(r["type"], r["size"], r["tier"]) for r in out["rows"][:2]] == [("C", 500, "1"), ("P", 50, "5")]
    assert out["rows"][0]["condition"] == "Multi-leg"
    assert _query(store, advance=False, tier="1")["matched"] == 1
    assert _query(store, advance=False, include_multi=False)["summary"]["call_contracts"] == 98
    assert _query(store, advance=False, minutes=5)["summary"]["trades"] == 1


def test_next_pull_starts_just_after_the_covered_window():
    client = FakeClient()
    clock = [NOW]
    store = OptionTapeStore(lambda: client, clock=lambda: clock[0], cache_root=None)
    _load(store)
    clock[0] = NOW.replace(minute=5)

    _query(store)

    assert client.calls[-1]["start"] == "2026-12-04T14:44:00.000000001Z"


def test_tape_reports_a_failed_pull():
    class Broken:
        def get_option_trades(self, **params):
            raise RuntimeError("429 too many requests")

    out = _query(OptionTapeStore(lambda: Broken(), clock=lambda: NOW, cache_root=None))

    assert "429" in out["error"] and out["rows"] == [] and out["complete_through"] is None


def test_recent_volume_is_the_change_since_an_earlier_load(tmp_path, monkeypatch):
    volume = [100.0]

    def grid(symbol, scope, window_pct):
        return {"levels": {"spot": 100.0}, "expirations": ["2026-12-04"], "fetched_at": "2026-12-04T15:00:00+00:00",
                "rows": [{"strike": 100.0, "net_gex": 1.0, "call_volume": volume[0], "put_volume": 0.0, "tags": []}]}

    tick = [1000.0]
    monkeypatch.setattr("UI.amethyst_dashboard.monotonic", lambda: tick[0])
    app = AmethystDashboardApp(bars_root=tmp_path, grid_loader=grid)
    assert "recent_volume" not in app.view(symbol="QQQ")["rows"][0]
    tick[0], volume[0] = 1120.0, 175.0

    assert app.view(symbol="QQQ")["rows"][0]["recent_volume"] == 75.0
    assert "id=tapeToggle" in _PAGE


def test_saved_windows_reload_without_downloading(tmp_path):
    client = FakeClient()
    first = _load(OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path), sort="premium")
    calls = len(client.calls)

    again = OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path)
    second = _query(again, sort="premium")

    assert len(client.calls) == calls  # nothing new to fetch: the saved window covers through 09:44
    assert second["complete_through"] == first["complete_through"]
    assert second["summary"] == first["summary"] and second["rows"] == first["rows"]
    assert len(list(tmp_path.rglob("part_*.parquet"))) == 9  # eight empty quarter hours from 07:30, then 09:30-09:44


def test_early_morning_prints_load_and_are_labelled_extended_hours():
    early = [{"t": "2026-12-04T12:31:00Z", "p": 3.0, "s": 2, "c": "v"}]  # 07:31 ET
    client = FakeClient(calls=early + REGULAR)

    out = _load(OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=None))

    assert out["summary"]["trades"] == 101
    first = min(out["rows"], key=lambda r: r["timestamp"])
    assert (first["timestamp"], first["condition"]) == ("2026-12-04T12:31:00+00:00", "Extended hours")


def test_a_cache_begun_at_0930_keeps_its_start_and_is_not_fetched_again(tmp_path, monkeypatch):
    """Caches written before the 07:30 open start at 09:30; filling their head would duplicate windows."""
    client = FakeClient()
    monkeypatch.setattr("UI.amethyst_flow.TAPE_OPEN", time(9, 30))
    old = _load(OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path), sort="premium")
    monkeypatch.undo()
    calls = len(client.calls)

    again = _load(OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path), sort="premium")

    assert len(client.calls) == calls
    assert again["tape_from"] == "2026-12-04T14:30:00+00:00"
    assert again["summary"] == old["summary"] and again["complete_through"] == old["complete_through"]
