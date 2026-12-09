from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from UI.amethyst_dashboard import AmethystDashboardApp, _PAGE
from UI.amethyst_flow import OptionTapeStore, occ_symbol

pytestmark = pytest.mark.safe

NOW = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)  # 10:00 ET, feed complete to 09:44
CALL = occ_symbol("QQQ", date(2026, 12, 4), "C", 655.0)
PUT = occ_symbol("QQQ", date(2026, 12, 4), "P", 655.0)


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_option_trades(self, **params):
        self.calls.append(params)
        if params["page_token"] is None:
            calls = [{"t": "2026-12-04T14:31:00.5Z", "p": 1.0, "s": 1, "c": "I"} for _ in range(98)]
            calls.append({"t": "2026-12-04T14:32:00Z", "p": 5.0, "s": 500, "c": "f"})
            calls.append({"t": "2026-12-04T14:33:00Z", "p": 5.0, "s": 500, "c": "A"})  # cancel message
            return {"trades": {CALL: calls}, "next_page_token": "more"}
        return {"trades": {PUT: [{"t": "2026-12-04T14:40:00Z", "p": 2.0, "s": 50, "c": "S"}]}}


def _query(store, **kwargs):
    return store.query(symbol="QQQ", expiry=date(2026, 12, 4), spot=655.2, strikes=[655.0], **kwargs)


def test_tape_commits_whole_windows_ranks_premium_and_drops_cancels():
    client = FakeClient()
    store = OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=None)

    out = _query(store, sort="premium")

    assert out["error"] is None and out["backfilling"] is False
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
    _query(store)
    clock[0] = NOW.replace(minute=5)

    _query(store)

    assert client.calls[2]["start"] == "2026-12-04T14:44:00.000000001Z"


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
    first = _query(OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path), sort="premium")
    calls = len(client.calls)

    again = OptionTapeStore(lambda: client, clock=lambda: NOW, cache_root=tmp_path)
    second = _query(again, sort="premium")

    assert len(client.calls) == calls  # nothing new to fetch: the saved window covers through 09:44
    assert second["complete_through"] == first["complete_through"]
    assert second["summary"] == first["summary"] and second["rows"] == first["rows"]
    assert len(list(tmp_path.rglob("part_*.parquet"))) == 1
