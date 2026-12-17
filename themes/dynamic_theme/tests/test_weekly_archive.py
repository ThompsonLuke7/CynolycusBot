from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from themes.dynamic_theme.viz import weekly_archive as wa

pytestmark = pytest.mark.safe

# Synthetic weekday calendar through Mon 2026-12-14; bars end on Fri 12-11, the
# last session completed by a Monday-morning build.
SESSIONS = pd.DatetimeIndex(pd.bdate_range("2026-10-01", "2026-12-14"))
BARS = SESSIONS[SESSIONS <= pd.Timestamp("2026-12-11")]


def _payload(generated_at: str, nodes: list[dict], as_of: str | None = None) -> dict:
    return {"generated_at": generated_at, "as_of": as_of, "n_themes": len(nodes), "n_links": 0,
            "n_tickers": 0, "nodes": nodes, "links": [], "ticker_index": {}}


def _node(theme: str, tickers: list[str], parent: str = "tech", status: str = "established") -> dict:
    return {"id": theme, "label": theme, "parent": parent, "status": status,
            "members": [{"ticker": t, "score": 0.9} for t in tickers]}


def _frame(closes: list[float], start_open: float | None = None) -> pd.DataFrame:
    idx = BARS[-len(closes):]
    close = pd.Series(closes, index=idx, dtype=float)
    open_ = close.shift(1).fillna(close.iloc[0])
    if start_open is not None:
        open_.iloc[-1] = start_open
    return pd.DataFrame({"open": open_, "close": close, "volume": 1_000_000.0})


def _flat_then(last_six: list[float], n: int = 40) -> list[float]:
    return [last_six[0]] * (n - 6) + last_six


def test_last_completed_session_respects_the_close() -> None:
    monday_morning = pd.Timestamp("2026-12-14 06:55")
    assert wa.last_completed_session(monday_morning, SESSIONS) == pd.Timestamp("2026-12-11")
    assert wa.last_completed_session(pd.Timestamp("2026-12-10 16:30"), SESSIONS) == pd.Timestamp("2026-12-10")
    assert wa.last_completed_session(pd.Timestamp("2026-12-10 16:00"), SESSIONS) == pd.Timestamp("2026-12-09")
    saturday = pd.Timestamp("2026-12-12 02:00")
    assert wa.last_completed_session(saturday, SESSIONS) == pd.Timestamp("2026-12-11")


def test_map_cutoff_uses_the_theme_publication_time_for_a_later_rebuild() -> None:
    rebuilt = _payload("2026-12-15T23:50:00", [], as_of="2026-12-14")
    rebuilt["data_available_at"] = "2026-12-14T11:37:02.995380+00:00"
    assert wa.map_cutoff(rebuilt) == pd.Timestamp("2026-12-14 06:37:02.995380", tz=wa.ET)
    # Monday pre-open run: the map belongs to the week that ended Friday
    assert wa.last_completed_session(wa.map_cutoff(rebuilt), SESSIONS) == pd.Timestamp("2026-12-11")
    same_day = _payload("2026-12-14T06:55:06", [], as_of="2026-12-14")
    same_day["data_available_at"] = "2026-12-14T12:00:00+00:00"
    assert wa.map_cutoff(same_day) == pd.Timestamp("2026-12-14 06:55:06", tz=wa.ET)
    legacy = _payload("2026-11-19T00:14:22", [])
    assert wa.map_cutoff(legacy) == pd.Timestamp("2026-11-19 00:14:22", tz=wa.ET)


def test_week_key_is_iso_week_of_the_last_session() -> None:
    assert wa.week_key(pd.Timestamp("2026-12-11")) == "2026-W50"
    assert wa.week_key(pd.Timestamp("2027-01-01")) == "2026-W53"


def test_window_returns_drop_a_split_inside_the_window() -> None:
    frames = {
        "AAA": _frame(_flat_then([100, 101, 102, 103, 104, 110])),
        # >4:1 forward split on the last day: open 25 vs prior close 104, normal volume
        "SPL": _frame(_flat_then([100, 101, 102, 103, 104, 25]), start_open=25),
    }
    start_ref, end = BARS[-6], BARS[-1]
    rets, dropped = wa.window_returns(frames, {"AAA", "SPL", "MISSING"}, start_ref, end)
    assert rets == {"AAA": pytest.approx(0.10)}
    assert dropped == 1


def _inputs(news_rows: list[dict] | None) -> wa.WeekInputs:
    up = _flat_then([100, 101, 102, 103, 104, 116])     # +16%
    down = _flat_then([100, 99, 98, 97, 96, 85])        # -15%
    flat = _flat_then([100, 100, 100, 100, 100, 100.5])  # +0.5%
    zero = _flat_then([100] * 6)                        # 0%
    frames = {"SPY": _frame(flat), "QQQ": _frame(flat)}
    for i in range(6):
        frames[f"U{i}"] = _frame(up)
        frames[f"D{i}"] = _frame(down)
        frames[f"F{i}"] = _frame(flat)
        frames[f"G{i}"] = _frame(zero)
    news = None
    if news_rows is not None:
        news = pd.DataFrame(news_rows)
        news["ts"] = pd.to_datetime(news["ts"], utc=True, format="ISO8601")
        news["av"] = pd.to_datetime(news["av"], utc=True, format="ISO8601")
        news["catalyst_family"] = "company_news"
        news["url"] = "https://example.invalid/a"
    return wa.WeekInputs(sessions=SESSIONS, frames=frames, news=news)


def _background_news(window: int = 250, baseline: int = 1000) -> list[dict]:
    """Market-wide headlines on names outside every theme: `window` in the week
    of 12-07 and `baseline` spread over the 28 days before it."""
    rows = [{"ticker": f"X{i % 50}", "headline": f"market {i}", "ts": "2026-12-08T15:00Z",
             "av": "2026-12-08T16:00Z"} for i in range(window)]
    days = pd.date_range("2026-11-07T15:00Z", periods=28, freq="D")
    rows += [{"ticker": f"X{i % 50}", "headline": f"older {i}", "ts": days[i % 28].isoformat(),
              "av": days[i % 28].isoformat()} for i in range(baseline)]
    return rows


NODES = [
    _node("rally", [f"U{i}" for i in range(6)], parent="tech"),
    _node("crash", [f"D{i}" for i in range(6)], parent="energy"),
    _node("calm", [f"F{i}" for i in range(6)], parent="tech"),
    _node("quiet", [f"G{i}" for i in range(6)], parent="energy"),
    _node("tiny", ["U0", "U1"], parent="tech"),
    _node("emerging::new_thing", ["F0"], parent="emerging_market_theme", status="provisional"),
]


def test_summary_ranks_moves_and_picks_the_newsworthy_move() -> None:
    # By move alone 'rally' (+16%) edges 'crash' (-15%); 12 fresh headlines
    # against a silent month make 'crash' the story.
    rows = _background_news() + [{"ticker": f"D{i % 6}", "headline": f"crash story {i}",
                                  "ts": "2026-12-09T15:00Z", "av": "2026-12-09T16:00Z"} for i in range(12)]
    rows.append({"ticker": "U0", "headline": "rally story", "ts": "2026-12-09T15:00Z", "av": "2026-12-09T16:00Z"})
    # stored after the cutoff: must not count
    rows += [{"ticker": "U1", "headline": f"late {i}", "ts": "2026-12-10T15:00Z",
              "av": "2026-12-20T00:00Z"} for i in range(30)]
    payload = _payload("2026-12-14T06:55:06", NODES, as_of="2026-12-14")
    week = wa.summarize_week(payload, None, _inputs(rows))

    assert week["key"] == "2026-W50"
    assert (week["window_start"], week["window_end"]) == ("2026-12-07", "2026-12-11")
    assert [s["id"] for s in week["leaders"]] == ["rally", "calm", "quiet"]
    assert [s["id"] for s in week["laggards"]] == ["crash", "quiet", "calm"]
    assert week["laggards"][0]["move"] == pytest.approx(-0.15)
    assert week["themes_ranked"] == 4          # 'tiny' (2 names) and the provisional theme are not ranked
    assert week["dominant"]["id"] == "crash"
    assert week["dominant"]["headlines"] == 12
    rally = next(s for s in week["leaders"] if s["id"] == "rally")
    assert rally["headlines"] == 1             # the 30 late-stored rows are invisible at the cutoff
    assert week["dominant"]["headlines_list"][0]["headline"].startswith("crash story")
    assert week["market"]["SPY"] == pytest.approx(0.005)
    assert week["families"]["best"]["id"] == "tech"
    assert week["families"]["worst"]["id"] == "energy"
    assert "Dominant story: Crash fell -15.0% (median of 6 names, 0% up)" in week["summary"]
    assert week["summary"].startswith("Mixed week: SPY +0.5%, QQQ +0.5%, 50% of themes rose.")
    assert week["changes"]["n_emerging"] == 1
    moves = week["theme_moves"]
    assert moves["crash"] == [pytest.approx(-0.15), 0.0, 6]
    assert moves["tiny"][2] == 2                 # unranked themes still get a colour
    assert moves["emerging::new_thing"][2] == 1  # provisional themes too


def test_attention_is_not_used_while_news_coverage_ramps_up() -> None:
    # the baseline month has a tenth of the window's market-wide rate
    rows = _background_news(window=250, baseline=100) + [
        {"ticker": f"D{i % 6}", "headline": f"crash story {i}", "ts": "2026-12-09T15:00Z",
         "av": "2026-12-09T16:00Z"} for i in range(12)]
    week = wa.summarize_week(_payload("2026-12-14T06:55:06", NODES), None, _inputs(rows))
    assert week["news_coverage"]["window"] == 262
    assert week["dominant"]["id"] == "rally"      # moves alone
    assert "attention" not in week["dominant"]
    assert week["attention"] == []
    assert week["dominant"]["headlines_list"] == []  # rally names had no headlines
    assert any("not comparable" in note for note in week["notes"])
    assert "news flow" not in week["summary"]


def test_summary_without_news_says_so_and_still_ranks() -> None:
    inputs = _inputs(None)
    inputs.news_error = "news unavailable: FileNotFoundError: gone"
    week = wa.summarize_week(_payload("2026-12-14T06:55:06", NODES), None, inputs)
    assert week["dominant"]["id"] == "rally"
    assert week["attention"] == []
    assert inputs.news_error in week["notes"]


def test_changes_compare_established_themes_with_the_previous_week() -> None:
    prev = _payload("2026-12-06T07:30:00", [_node("calm", ["F0"]), _node("gone", ["F1"])])
    prev["week"] = {"key": "2026-W49"}
    week = wa.summarize_week(_payload("2026-12-14T06:55:06", NODES), prev, _inputs(None))
    ch = week["changes"]
    assert ch["vs"] == "2026-W49"
    assert ch["dropped"] == ["gone"]
    assert ch["new"] == ["crash", "quiet", "rally", "tiny"]
    assert ch["emerging"] == ["emerging::new_thing"]


def test_archive_round_trip_and_manifest(tmp_path: Path) -> None:
    for key, gen in (("2026-W49", "2026-12-06T07:30:00"), ("2026-W50", "2026-12-14T06:55:06")):
        payload = _payload(gen, NODES)
        payload["week"] = {"key": key, "label": key, "window_end": "2026-12-11", "summary": f"s {key}",
                           "dominant": {"label": "Crash", "move": -0.2}}
        wa.write_week(tmp_path, payload)
    (tmp_path / ".2026-W51.json.tmp").write_text("partial")
    assert wa.list_weeks(tmp_path) == ["2026-W49", "2026-W50"]
    assert wa.previous_week(tmp_path, "2026-W50")["week"]["key"] == "2026-W49"
    assert wa.previous_week(tmp_path, "2026-W49") is None
    manifest = wa.rebuild_manifest(tmp_path)
    assert [w["key"] for w in manifest["weeks"]] == ["2026-W50", "2026-W49"]
    assert json.loads((tmp_path / "index.json").read_text())["weeks"][0]["summary"] == "s 2026-W50"


def test_attach_week_records_a_failure_instead_of_raising(tmp_path: Path) -> None:
    inputs = wa.WeekInputs(sessions=pd.DatetimeIndex([]))
    out = wa.attach_week(_payload("2026-12-14T06:55:06", NODES), tmp_path, inputs)
    assert out["week"] is None and "ValueError" in out["week_error"]
    assert wa.archive_current(out, tmp_path) is None
    assert not (tmp_path / "index.json").exists()


def test_published_payloads_reads_both_page_paths_in_order(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.invalid")
    for i, path in enumerate(("theme-explorer/index.html", "docs/index.html", "docs/index.html")):
        page = tmp_path / path
        page.parent.mkdir(exist_ok=True)
        body = json.dumps(_payload(f"2026-12-0{i + 1}T22:00:00", []), separators=(",", ":"))
        page.write_text(f"<script>\nconst DATA = {body};\nconst X = 1;\n</script>")
        git("add", path)
        git("commit", "-m", f"v{i}")
    got = wa.published_payloads(tmp_path)
    assert [p["generated_at"] for p in got] == ["2026-12-01T22:00:00", "2026-12-02T22:00:00",
                                                "2026-12-03T22:00:00"]


def test_zscores_handle_constant_input() -> None:
    assert wa._zscores([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert np.allclose(wa._zscores([0.0, 2.0]), [-1.0, 1.0])


def test_attention_shrinks_small_counts_toward_one() -> None:
    start = pd.Timestamp("2026-12-04T21:00Z")
    end = start + pd.Timedelta(days=7)
    rows = pd.DataFrame({"ticker": ["A"] * 3, "headline": ["a", "b", "c"],
                         "ts": [start + pd.Timedelta(days=1)] * 3})
    few = wa._attention(rows, {"A"}, start, end)
    assert few["headlines"] == 3 and few["attention"] == pytest.approx(1.6, abs=0.01)
    busy = pd.DataFrame({"ticker": "A", "headline": [f"n{i}" for i in range(50)] + [f"o{i}" for i in range(40)],
                         "ts": [start + pd.Timedelta(days=1)] * 50 + [start - pd.Timedelta(days=3)] * 40})
    assert wa._attention(busy, {"A"}, start, end)["attention"] == pytest.approx(3.67, abs=0.01)


@pytest.mark.parametrize(("spy", "share", "mood"), [
    (-0.03, 0.10, "Broad selloff"), (-0.003, 0.12, "Weak breadth"),
    (0.02, 0.80, "Broad rally"), (0.0, 0.80, "Strong breadth"), (0.01, 0.50, "Mixed week"),
])
def test_mood_needs_the_index_to_agree(spy: float, share: float, mood: str) -> None:
    assert wa.compose_summary(None, {"SPY": spy}, share, None, None).startswith(mood + ":")
