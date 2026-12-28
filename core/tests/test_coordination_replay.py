from dataclasses import replace
from datetime import date
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from core.decision_state_archive import write_immutable
from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
from core.broker_fill_reconciliation import decision_scope
from core.live_4h_exec import filter_option_entries_by_buying_power
from core.live_signal_audit import append_jsonl
from core.paper_capacity_probe import record_risk
from scripts.decision_state import watch_events
from scripts.decision_state.capacity_replay import capture_batch, compare
from scripts.decision_state.swing_watch import qualifying_updates, transition
from scripts.decision_state.watch_events import Event, recheck, timestamp

DAY = date(2026, 11, 27)  # 13:00 ET close
ANCHOR = timestamp("2026-11-27T13:00-05:00")
CUTOFF = timestamp("2026-11-27T13:05-05:00")
PRIOR = {"model": "m", "last": timestamp("2026-11-25T16:25-05:00"), "through": DAY}
EVENT = Event(
    "flow1", 0, "fixture", "flow", "NVDA", None, (), None,
    timestamp("2026-11-27T10:12-05:00"), timestamp("2026-11-27T10:12-05:00"),
    timestamp("2026-11-27T10:12-05:00"), timestamp("2026-11-27T10:13-05:00"),
    timestamp("2026-11-27T11:12-05:00"), "raw-hash",
)


def check(events, *, prior=PRIOR, cutoff=CUTOFF, bar_end=ANCHOR):
    return recheck(events, prior=prior, security="NVDA", module="HTF", model_hash="m",
                   run_id="run1", cutoff=cutoff, bar_end=bar_end)


def test_selection_clears_watch_after_evidence_is_measured():
    selected = SimpleNamespace(selected=True, model_hash="m", pct=.98)
    now = CUTOFF.tz_convert("America/New_York")
    facts = [{"key": "news", "ready": ANCHOR, "kind": "story"}]
    assert len(qualifying_updates(PRIOR, facts, now)) == 1
    assert transition(PRIOR, selected, facts, now) == (None, "selected", [])


def test_event_dedupe_restart_expiry_and_model_version(tmp_path):
    assert check([EVENT]) is None  # the 60-minute flow watch expires before the anchor
    active = replace(EVENT, expires=CUTOFF + pd.Timedelta(minutes=5))
    first = check([active, active])
    assert first is not None and len(first["evidence"]) == 1
    frozen = tmp_path / "output.parquet"
    write_immutable(pd.DataFrame([{"proposal_id": first["proposal_id"]}]), frozen)
    assert first == check([active])
    with pytest.raises(FileExistsError):
        write_immutable(pd.DataFrame([{"proposal_id": first["proposal_id"]}]), frozen)
    assert pd.read_parquet(frozen).proposal_id.tolist() == [first["proposal_id"]]
    assert check([active], prior={**PRIOR, "model": "older"}) is None
    assert check([active], prior={**PRIOR, "last": CUTOFF}) is None
    assert check([]) is None
    with pytest.raises(ValueError, match="in-session|completed"):
        check([active], bar_end=ANCHOR + pd.Timedelta(minutes=1))
    with pytest.raises(ValueError, match="external facts"):
        replace(active, kind="review")


def test_late_revisions_and_dated_membership():
    active = replace(EVENT, expires=CUTOFF + pd.Timedelta(minutes=5))
    second = replace(active, revision=1, visible=CUTOFF + pd.Timedelta(seconds=10))
    assert check([second, active]) == check([active])
    assert check([second]) is None
    assert check([active, replace(active, revision=1, input_hash="updated")])["evidence"][0][2] == 1
    with pytest.raises(ValueError, match="conflicting"):
        check([active, replace(active, input_hash="different")])
    with pytest.raises(ValueError, match="membership"):
        replace(active, security=None, group="compute", members=("NVDA",), membership_at=CUTOFF)
    other = replace(active, security=None, group="compute", members=("MU",), membership_at=active.scored)
    assert check([other]) is None


def test_published_news_observer_stamps_after_read_and_restores(tmp_path, monkeypatch):
    ledger = tmp_path / "source.parquet"
    root = tmp_path / "events"
    now = pd.Timestamp.now(tz="UTC")
    pd.DataFrame([dict(
        ticker="NVDA", headline="Nvidia announces new contract", record_id="news1",
        source="fixture", catalyst_family="contracts", content_hash="source-hash",
        timestamp=now - pd.Timedelta(minutes=8), received_at=now - pd.Timedelta(minutes=7),
        scored_at=now - pd.Timedelta(minutes=6), information_direction="forward_looking",
    )]).to_parquet(ledger)
    def failure(*_):
        raise OSError("disk unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(watch_events, "write_immutable", failure)
        with pytest.raises(OSError):
            watch_events.observe_news(ledger, root)
    assert not list(root.glob("*.parquet"))
    assert watch_events.observe_news(ledger, root) == 1
    assert watch_events.observe_news(ledger, root) == 0
    observed, = watch_events.load_events(root)
    assert observed.visible >= now > observed.scored


def test_capacity_priority_displaces_entry_only_after_baseline_parity():
    observation = {"source_id": "fixture", "observed_at": CUTOFF}
    fields = ("account", "portfolio", "open_orders", "ownership", "risk")
    plans = [
        dict(id="first", decision_id="d1", route="equity", security="A", cost=600,
             priority=2, available_at=CUTOFF, eligible=True),
        dict(id="second", decision_id="d2", route="option", security="B", cost=450,
             priority=1, available_at=CUTOFF, eligible=True),
    ]
    args = dict(cutoff=CUTOFF, observation_started=CUTOFF,
                observations=dict.fromkeys(fields, observation), plans=plans,
                stock_power=700, option_power=500, positions=[], ownership={},
                open_orders=[{"id": "working", "security": "C", "reserved": 100}],
                risk_limits={"max_positions": 1}, slots=1)
    assert compare(capture_batch(**args), ["first"]) == {
        "status": "matched", "baseline": ["first"], "priority": ["second"],
        "displaced": ["first"], "added": ["second"],
    }
    assert compare(capture_batch(**args), ["second"])["status"] == "baseline_mismatch"
    with pytest.raises(ValueError, match="amount must be known"):
        capture_batch(**{**args, "option_power": None})
    with pytest.raises(ValueError, match="capacity observation"):
        capture_batch(**{**args, "observation_started": CUTOFF + pd.Timedelta(seconds=1)})
    plans[1] = {**plans[1], "available_at": CUTOFF + pd.Timedelta(seconds=1)}
    with pytest.raises(ValueError, match="late plan"):
        capture_batch(**args)


def test_plan_audit_captures_existing_paper_reads_without_new_requests(tmp_path):
    client = object.__new__(AlpacaOptionsClient)
    client._trading_base = "https://paper-api.alpaca.markets"
    client.owner = None
    calls = []
    def request(method, url, **kwargs):
        calls.append(method)
        if url.endswith("/account"):
            return {"buying_power": "700", "options_buying_power": "500", "private": "omit"}
        if url.endswith("/positions"):
            return [{"symbol": "XYZ", "qty": "10"}]
        if method == "GET":
            return []
        return {"id": "order-1"}
    client._request = request
    path = tmp_path / "audit.jsonl"
    payload = {"event": "order_plan", "submit": True,
               "planned": [{"symbol": "NVDA", "qty": 2, "side": "buy", "route": "equity"}],
               "order_audits": {"NVDA": {"reference_price": 125}}}
    with decision_scope("decision-1", module="meta_ranker"):
        client.get_account()
        client.get_positions()
        client.get_orders(status="open")
        record_risk(managed={"XYZ": {}}, target_notional=250)
        client.submit_order(symbol="NVDA", qty=2, side="buy")
        append_jsonl(path, payload)
    assert calls == ["GET", "GET", "GET", "POST"]
    record = json.loads(path.read_text())
    probe = record["paper_capacity_observation"]
    assert probe["decision_id"] == "decision-1"
    assert probe["reads"][0]["values"]["options_buying_power"] == 500.0
    assert "private" not in probe["reads"][0]["values"]
    assert probe["module_ownership"] == ["XYZ"]
    assert probe["proposed_entries"][0]["estimated_plan_cost"] == 250
    assert probe["reads"][0]["observed_at"] < probe["requests"][0]["observed_at"] < record["recorded_at"]
    assert probe["reservations_observed"] is False

    with decision_scope("decision-2", module="meta_ranker"):
        kept, skipped = filter_option_entries_by_buying_power(
            client, [("first", "buy", 1, "entry", "option"), ("second", "buy", 1, "entry", "option")],
            {"first": 3.00, "second": 2.50})
        append_jsonl(path, payload)
    assert len(kept) == 1 and skipped == ["second"]
    probe = json.loads(path.read_text().splitlines()[-1])["paper_capacity_observation"]
    first, second = probe["local_option_budget"]
    assert (first["remaining_before"], first["passes"], second["remaining_before"], second["passes"]) == (
        500, True, 200, False)
