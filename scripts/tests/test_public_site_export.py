import json
from datetime import date, datetime, timezone

import pytest

from scripts.public_site import broker_pnl as bp
from scripts.public_site import export as ex

SESSIONS = ["2026-07-08", "2026-07-09", "2026-07-10", "2026-07-13"]
CALL = "ABC260710C00050000"


def _fill(n, side, qty, price, symbol=CALL, day="2026-07-09", order_id=None):
    return {"id": f"{n:04d}", "activity_type": "FILL", "transaction_time": f"{day}T15:00:{n:02d}Z", "side": side,
            "qty": str(qty), "price": str(price), "symbol": symbol, "order_id": order_id or f"o{n}"}


def _event(n, kind, qty, symbol=CALL, day="2026-07-10", **extra):
    return {"id": f"{n:04d}", "activity_type": kind, "date": day, "qty": qty and str(qty), "symbol": symbol,
            "net_amount": "0", **extra}


def _modules(sales, reasons=None):
    return {m["key"]: m for m in ex.module_sections(sales, 100_000.0, SESSIONS, reasons or {})}


def test_partial_fills_are_one_sale_with_allowlisted_fields():
    sales, held = bp.replay([_fill(1, "buy", 4, 5), _fill(2, "sell", 1, 6, order_id="x"),
                             _fill(3, "sell", 1, 8, order_id="x")], {"o1": "momentum_expansion"})
    assert held == {CALL: 2.0}
    m = _modules(sales, {"x": "horizon"})["momentum_expansion"]
    assert m["series"] == [["2026-07-08", 0.0], ["2026-07-09", 0.4], ["2026-07-10", 0.4], ["2026-07-13", 0.4]]
    trade, = m["trades"]
    assert trade == {"closed": "2026-07-09", "opened": "2026-07-09", "ticker": "ABC", "type": "Call",
                     "return": 40.0, "impact": 0.4, "exit": "Time limit"}


def test_expired_option_loses_its_whole_cost():
    sales, held = bp.replay([_fill(1, "buy", 2, 5), _event(2, "OPEXP", -2)], {"o1": "meta_ranker"})
    trade, = _modules(sales)["meta_ranker"]["trades"]
    assert not held and (trade["return"], trade["impact"], trade["exit"]) == (-100.0, -1.0, "Expired")


def test_exercise_passes_cost_and_owner_to_the_shares():
    acts = [_fill(1, "buy", 1, 5), _event(2, "OPTRD", 100, "ABC", price="50", net_amount="-5000"),
            _event(3, "OPEXC", -1), _fill(4, "sell", 100, 57, "ABC", "2026-07-13")]
    sale, = bp.replay(acts, {"o1": "dealer_ranker"})[0]
    assert (sale.module, sale.cost, sale.pnl) == ("dealer_ranker", 5500.0, 200.0)
    assert bp.cash_balance(acts) == pytest.approx(200.0)


def test_sale_without_an_owner_is_split_by_holding():
    acts = [_fill(1, "buy", 3, 10, "ABC"), _fill(2, "buy", 1, 10, "ABC"), _fill(3, "sell", 4, 9, "ABC")]
    sales, _ = bp.replay(acts, {"o1": "meta_ranker", "o2": "dealer_ranker"})
    assert {s.module: s.pnl for s in sales} == {"meta_ranker": -3.0, "dealer_ranker": -1.0}
    assert [s.module for s in bp.replay(acts, {})[0]] == [None]


def test_merger_and_split():
    acts = [_fill(1, "buy", 10, 10, "ABC"), _event(2, "SPLIT", -10, "ABC"), _event(3, "SPLIT", 1, "ABC"),
            _event(4, "MA", None, "ABC", "2026-07-13", net_amount="120"), _event(5, "MA", -1, "ABC", "2026-07-13")]
    sale, = bp.replay(acts, {"o1": "meta_ranker"})[0]
    assert sale.pnl == pytest.approx(20.0) and ex._why(sale, {}) == "Merger"


def test_unhandled_activity_and_overselling_stop():
    with pytest.raises(ValueError, match="not handled"):
        bp.replay([_event(1, "NEW", 1)], {})
    with pytest.raises(ValueError, match="only 0.0 held"):
        bp.replay([_fill(1, "sell", 1, 5)], {})


def test_sale_after_the_last_session_waits_and_overnight_event_moves_forward():
    sale = lambda d: bp.Sale(date.fromisoformat(d), None, "ABC", "meta_ranker", "o", 1, 100, 100)
    assert _modules([sale("2026-07-14")])["meta_ranker"]["closed"] == 0
    assert _modules([sale("2026-07-11")])["meta_ranker"]["series"][-2:] == [["2026-07-10", 0.0], ["2026-07-13", 0.1]]


def test_unlisted_module_is_refused():
    with pytest.raises(ValueError, match="unlisted module"):
        _modules([bp.Sale(date(2026, 7, 9), None, "ABC", "secret_sleeve", "o", 1, 1, 1)])


def test_cash_mismatch_stops_the_export():
    class Client:
        _trading_base = ""
        def get_account_activities(self, **_): return [_fill(1, "buy", 1, 5)]
        def _request(self, *_): return {"cash": "1000"}
    with pytest.raises(ValueError, match="miss its cash"):
        ex.broker_sales(Client())


def test_owner_sources_in_order(tmp_path):
    reg = tmp_path / "broker_reconciliation" / "paper" / "order_registry.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"order_id": "a", "module": "spy_day_trader"}) + "\n")
    (tmp_path / "meta_ranker").mkdir()
    (tmp_path / "meta_ranker" / "closed_trades.jsonl").write_text(
        json.dumps({"order_id": "b", "entry_order_id": "a"}) + "\n")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"orders": {"b": ["x", "log"], "c": ["dealer_ranker", "plan"]}}))
    assert bp.order_owners(tmp_path, old) == {"a": "spy_daytrader", "b": "meta_ranker", "c": "dealer_ranker"}


def test_spy_must_cover_the_same_sessions():
    bars = [{"t": f"{s}T04:00:00Z", "c": 100 + i} for i, s in enumerate(SESSIONS)]
    assert ex.spy_series(bars, SESSIONS)[-1] == ["2026-07-13", 3.0]
    with pytest.raises(ValueError, match="SPY lacks"):
        ex.spy_series(bars[:-1], SESSIONS)
    with pytest.raises(ValueError, match="account lacks"):
        ex.spy_series(bars, [SESSIONS[0], *SESSIONS[2:]])


def test_account_is_percent_only():
    ts = [int(datetime(2026, 7, d, 20, tzinfo=timezone.utc).timestamp()) for d in (8, 9)]
    section, start = ex.account_section([(ts[0], 200_000.0), (ts[1], 150_000.0)])
    assert start == 200_000.0
    assert section == {"series": [["2026-07-08", 0.0], ["2026-07-09", -25.0]]}


def test_sources_drop_private_groups_and_fix_links():
    text = ("# Research Sources\n\nintro\n\n## 2026-01-01 — Old\n\n[w](./a.md) [p](https://x.org/y)\n\n"
            "## 2026-02-01 — Personal day-trade review\n\nhidden\n\n## 2026-03-01 — New\n\n[u](./untracked.md)\n")
    out = ex.public_sources(text, {"research/a.md"})
    assert out.index("New") < out.index("Old") and "hidden" not in out and "intro" not in out
    assert f"[w]({ex.GITHUB_BLOB}research/a.md)" in out and "[p](https://x.org/y)" in out
    assert "untracked" not in out


def test_guard_pattern():
    assert ex.FORBIDDEN_TEXT.search("see /home/someone/x") and ex.FORBIDDEN_TEXT.search("me@gmail.com")
    assert not ex.FORBIDDEN_TEXT.search("https://www.businesswire.com/news/home/20160608/en")


def test_publish_pushes_only_data_and_waits_for_the_page(tmp_path):
    origin, site = tmp_path / "origin.git", tmp_path / "site"
    ex.subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    ex.subprocess.run(["git", "clone", "-q", str(origin), str(site)], check=True, capture_output=True)
    ex._git(site, "config", "user.name", "t")
    ex._git(site, "config", "user.email", "t@example.com")
    ex._git(site, "checkout", "-q", "-B", "main")

    def commit(name):
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(name)
        ex._git(site, "add", name)
        ex._git(site, "commit", "-q", "-m", name)

    commit("README.md")
    ex._git(site, "push", "-q", "-u", "origin", "main")
    with pytest.raises(SystemExit, match="has not been pushed"):
        ex.check_site(site)
    commit(ex.PAGE)
    ex._git(site, "push", "-q")
    ex.check_site(site)

    for name in ex.OUTPUTS:
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text("data")
    (site / "draft.md").write_text("unfinished")
    (site / "README.md").write_text("unfinished edit")
    assert ex.publish(site, "2026-07-13") is True
    assert set(ex._git(site, "show", "--name-only", "--format=", "origin/main").split()) == set(ex.OUTPUTS)
    assert ex.publish(site, "2026-07-13") is False

    commit("post.md")
    with pytest.raises(SystemExit, match="post.md"):
        ex.check_site(site)
