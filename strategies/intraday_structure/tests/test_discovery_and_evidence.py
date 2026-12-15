from __future__ import annotations

import json
import queue
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from strategies.intraday_structure.candidate_sources import (
    CatalystCandidateFeed,
    OpeningMomentumCandidateFeed,
)
from strategies.intraday_structure.config import (
    CatalystDiscoveryPolicy,
    CandidateCapacityPolicy,
    EvidencePolicy,
    IntradayStructureConfig,
    OpeningDiscoveryPolicy,
)
from strategies.intraday_structure.engine import IntradayStructureEngine
from strategies.intraday_structure.evidence import (
    CandidateOutcomeTracker,
    DecisionEventLedger,
    render_decision_summary,
    summarize_decision_events,
)
from strategies.intraday_structure.models import Bar, Candidate, Direction
from strategies.intraday_structure.runner import IntradayStructureRunner


OPEN = datetime(2026, 8, 27, 13, 30, tzinfo=timezone.utc)
PRIOR_SESSION = date(2026, 8, 26)


def _universe(path, rows) -> None:
    """Write the universe, plus a 1d bar cache whose last bar is the prior session.

    Opening discovery takes its prior close and ADV from the bar cache; the
    universe's own px/ADV columns are kept in these rows only because the
    catalyst feed still reads the ADV.
    """
    pd.DataFrame(rows).to_csv(path, index=False)
    bars = path.parent / "bars_1d"
    bars.mkdir(exist_ok=True)
    for row in rows:
        _daily_bars(bars, row["ticker"], close=row["px"], adv=row["avg_dollar_volume_20d"])


def _daily_bars(root, ticker, *, close, adv, last_day=PRIOR_SESSION, days=25) -> None:
    stamps = pd.bdate_range(end=pd.Timestamp(last_day), periods=days).tz_localize("America/New_York")
    pd.DataFrame({
        "timestamp": stamps.tz_convert("UTC"), "open": close, "high": close, "low": close,
        "close": float(close), "volume": float(adv) / float(close),
    }).to_parquet(root / f"{ticker}.parquet", index=False)


def _bars_dir(universe) -> str:
    return str(universe.parent / "bars_1d")


def test_opening_feed_promotes_a_gap_volume_leader_with_separate_clocks(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [
        {"ticker": "CRM", "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 10_000_000},
        {"ticker": "SPY", "is_eligible": True, "px": 500.0, "avg_dollar_volume_20d": 1_000_000_000},
    ])
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=1.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    observed = OPEN + timedelta(minutes=15)  # delayed feed: do not hide this clock
    got = feed.observe(Bar("CRM", OPEN, 105.0, 106.0, 104.8, 105.5, 20_000), observed_at=observed)
    assert len(got) == 1
    candidate = got[0]
    assert candidate.sources == ("opening_momentum",)
    assert candidate.direction == Direction.LONG
    assert candidate.timestamp == OPEN
    assert candidate.available_at == observed
    assert candidate.metadata["discovery_trigger"] == "gap_volume_leader"
    assert candidate.metadata["market_data_lag_seconds"] == 900.0
    assert feed.observe(Bar("CRM", OPEN + timedelta(minutes=1), 105.5, 107, 105, 106.5, 20_000)) == []


def test_opening_feed_promotes_a_non_gap_acceleration_leader(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [
        {"ticker": "PTEN", "is_eligible": True, "px": 10.0, "avg_dollar_volume_20d": 5_000_000},
    ])
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=0.5,
        min_session_range_pct=0.005, min_relative_strength_pct=0.001, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    closes = [9.98, 10.01, 10.04, 10.10]
    got = []
    for index, close in enumerate(closes):
        got.extend(feed.observe(Bar(
            "PTEN", OPEN + timedelta(minutes=index),
            9.98 if index == 0 else closes[index - 1], close + 0.02,
            min(9.96, close - 0.02), close, 100_000,
        ), observed_at=OPEN + timedelta(minutes=index, seconds=5)))
    assert len(got) == 1
    assert got[0].metadata["discovery_trigger"] == "rth_acceleration_leader"


def test_promoted_candidate_can_be_warmed_with_only_pre_signal_bars(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [
        {"ticker": "CRM", "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 10_000_000},
    ])
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=0.5, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    for minute in range(19):
        assert feed.observe(Bar(
            "CRM", OPEN + timedelta(minutes=minute), 100, 100.1, 99.9, 100, 5_000,
        ), observed_at=OPEN + timedelta(minutes=minute, seconds=5)) == []
    signal_bar = Bar("CRM", OPEN + timedelta(minutes=19), 105, 106, 104.8, 105.5, 50_000)
    candidate = feed.observe(signal_bar, observed_at=OPEN + timedelta(minutes=19, seconds=5))[0]
    warmup = feed.history("CRM", before=candidate.timestamp)
    assert len(warmup) == 19
    assert all(bar.timestamp < candidate.timestamp for bar in warmup)

    engine = IntradayStructureEngine(replace(
        IntradayStructureConfig(), min_average_dollar_volume=0,
    ))
    assert engine.seed_history(warmup) == 19
    assert engine.register_candidate(candidate)
    engine.on_bar(signal_bar)
    assert len(engine.histories["CRM"]) == 20


def test_opening_gap_is_measured_from_the_prior_session_close_not_the_universe_px(tmp_path) -> None:
    """2026-11-23: px 742.60 vs a real 608.45 close made QQQ's +7% gap read as -11.7%."""
    universe = tmp_path / "universe.csv"
    _universe(universe, [{"ticker": "QQQ", "is_eligible": True, "px": 608.45, "avg_dollar_volume_20d": 3e10}])
    pd.DataFrame([{"ticker": "QQQ", "is_eligible": True, "px": 742.60, "avg_dollar_volume_20d": 1.0}]).to_csv(
        universe, index=False)  # the stale, undated universe column
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=0.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    got = feed.observe(Bar("QQQ", OPEN, 651.0, 652.0, 650.0, 651.5, 5_000_000), observed_at=OPEN)
    assert got and got[0].direction == Direction.LONG
    assert got[0].metadata["prior_close"] == 608.45
    assert got[0].metadata["prior_close_date"] == "2026-08-26"
    assert abs(got[0].metadata["gap_pct"] - (651.0 / 608.45 - 1)) < 1e-9


def test_a_name_whose_daily_cache_is_behind_is_skipped_not_mismeasured(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [
        {"ticker": "CRM", "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 10_000_000},
        {"ticker": "LAG", "is_eligible": True, "px": 50.0, "avg_dollar_volume_20d": 90_000_000},
    ])
    _daily_bars(universe.parent / "bars_1d", "LAG", close=50.0, adv=90_000_000, last_day=date(2026, 8, 25))
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=1.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    assert feed.observe(Bar("LAG", OPEN, 55.0, 56.0, 54.8, 55.5, 2_000_000), observed_at=OPEN) == []
    assert feed.baseline_skips == {"stale_daily_bars": 1}
    assert "LAG" in feed.symbols(), "a stale cache must not shrink the stream subscription"
    # The catch-up lands mid-morning: the retry picks it up without a restart.
    _daily_bars(universe.parent / "bars_1d", "LAG", close=50.0, adv=90_000_000)
    feed._next_baseline_retry = 0.0
    got = feed.observe(Bar("LAG", OPEN + timedelta(minutes=1), 55.0, 56.0, 54.8, 55.5, 2_000_000), observed_at=OPEN)
    assert got and got[0].metadata["prior_close"] == 50.0


def _stream_daily(ratio, *, calls=None, fail=False):
    """Fake stream-feed daily bars: each name trades ``ratio`` of its SIP-cache volume."""
    def fetch(symbols, start, end, feed):
        if calls is not None:
            calls.append((tuple(symbols), start, end, feed))
        if fail:
            raise ConnectionError("alpaca down")
        stamps = pd.bdate_range(end=pd.Timestamp(end) - pd.Timedelta(days=1), periods=25)
        rows = []
        for symbol in symbols:
            for stamp in stamps:
                rows.append({"symbol": symbol, "timestamp": stamp.tz_localize("America/New_York"),
                             "close": 100.0, "volume": ratio[symbol] / 100.0})
        # A bar dated on the session itself must never enter the average.
        rows.append({"symbol": symbols[0], "timestamp": pd.Timestamp(end).tz_localize("America/New_York"),
                     "close": 100.0, "volume": 1e12})
        return pd.DataFrame(rows)
    return fetch


def test_iex_stream_volume_is_paced_against_iex_adv_not_the_sip_cache(tmp_path) -> None:
    """2026-11-25..12-09: IEX stream volume / SIP ADV read every pace at 0.02-0.07."""
    universe = tmp_path / "universe.csv"
    _universe(universe, [{"ticker": "CRM", "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 10_000_000}])
    bar = Bar("CRM", OPEN, 105.0, 106.0, 104.8, 105.5, 600)  # 3% of the SIP-sized test bar above
    sip_mode = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=1.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip",
    ))
    assert sip_mode.observe(bar, observed_at=OPEN) == [], "the mixed-feed ratio this fix removes"
    iex = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=1.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="iex", stream_adv_cache_dir=str(tmp_path / "adv"),
    ), adv_fetcher=_stream_daily({"CRM": 300_000}))
    got = iex.observe(bar, observed_at=OPEN)
    assert len(got) == 1
    assert abs(got[0].metadata["pace_average_dollar_volume"] - 300_000) < 1e-6
    assert got[0].metadata["volume_pace_feed"] == "iex"
    # The engine's liquidity floor still sees the consolidated ADV, not the IEX slice.
    assert got[0].average_dollar_volume == 10_000_000


def test_missing_stream_adv_leaves_discovery_idle_then_recovers(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [{"ticker": "CRM", "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 10_000_000}])
    policy = OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=1.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="iex", stream_adv_cache_dir=str(tmp_path / "adv"),
    )
    feed = OpeningMomentumCandidateFeed(policy, adv_fetcher=_stream_daily({}, fail=True))
    bar = Bar("CRM", OPEN, 105.0, 106.0, 104.8, 105.5, 600)
    assert feed.observe(bar, observed_at=OPEN) == []
    assert feed.baseline_skips.get("stream_feed_adv_unavailable") == 1
    assert feed.symbols() == ["CRM"], "the subscription must survive an ADV outage"
    assert feed._next_baseline_retry is not None
    feed._adv_fetcher = _stream_daily({"CRM": 300_000})
    feed._next_baseline_retry = 0.0
    assert feed.observe(Bar("CRM", OPEN + timedelta(minutes=1), 105.0, 106.0, 104.8, 105.5, 1_200),
                        observed_at=OPEN)


def test_stream_feed_adv_uses_prior_sessions_only_and_caches(tmp_path) -> None:
    from strategies.intraday_structure.candidate_sources import load_stream_feed_adv

    calls = []
    fetch = _stream_daily({"AAA": 1_000_000, "BBB": 2_000_000}, calls=calls)
    session = date(2026, 8, 27)
    adv, error = load_stream_feed_adv(["AAA", "BBB", "GONE"], session_date=session, feed="iex", window=20,
                                      cache_dir=tmp_path, fetch=lambda s, a, b, f: fetch(
                                          [x for x in s if x != "GONE"], a, b, f))
    assert error is None
    assert adv == {"AAA": 1_000_000.0, "BBB": 2_000_000.0}  # the session-dated 1e12 bar is excluded
    assert calls[0][2] == session and calls[0][3] == "iex"
    # Second load: a file read, and the no-history name is not refetched every retry.
    adv2, _ = load_stream_feed_adv(["AAA", "GONE"], session_date=session, feed="iex", window=20,
                                   cache_dir=tmp_path, fetch=_stream_daily({}, fail=True))
    assert adv2 == {"AAA": 1_000_000.0}
    assert len(calls) == 1


def test_opening_policy_rejects_an_unknown_stream_feed() -> None:
    import pytest

    with pytest.raises(ValueError, match="stream_feed"):
        OpeningDiscoveryPolicy(stream_feed="delayed_sip")


def test_catalyst_feed_requires_material_relevant_non_recap_news(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    _universe(universe, [
        {"ticker": ticker, "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 20_000_000}
        for ticker in ("CRWD", "NOW", "HUT")
    ])
    ledger = tmp_path / "catalysts.parquet"
    scored = OPEN + timedelta(minutes=1)
    pd.DataFrame([
        {
            "record_id": "good", "content_hash": "good", "ticker": "CRWD",
            "timestamp": OPEN, "scored_at": scored,
            "headline": "CRWD Q2 Earnings Beat Estimates on ARR Strength",
            "source": "test", "catalyst_family": "company_news",
            "catalyst_subtype": "general_company_news", "catalyst_score": 0.80,
            "information_direction": "other",
        },
        {
            "record_id": "ambiguous", "content_hash": "ambiguous", "ticker": "NOW",
            "timestamp": OPEN, "scored_at": scored,
            "headline": "Here Is My Top Space Stock to Buy Right Now",
            "source": "test", "catalyst_family": "company_news",
            "catalyst_subtype": "general_company_news", "catalyst_score": 0.82,
            "information_direction": "other",
        },
        {
            "record_id": "recap", "content_hash": "recap", "ticker": "HUT",
            "timestamp": OPEN, "scored_at": scored,
            "headline": "Hut 8 Shares Gap Up - Time to Buy?",
            "source": "test", "catalyst_family": "company_news",
            "catalyst_subtype": "general_company_news", "catalyst_score": 0.75,
            "information_direction": "price_recap",
        },
    ]).to_parquet(ledger, index=False)
    feed = CatalystCandidateFeed(
        CatalystDiscoveryPolicy(
            ledger_path=str(ledger), universe_path=str(universe), refresh_seconds=0,
        ),
        allowed_symbols={"CRWD", "NOW", "HUT"},
    )
    got = feed.poll(now=scored + timedelta(minutes=1))
    assert [candidate.ticker for candidate in got] == ["CRWD"]
    assert got[0].available_at == scored
    rejected = {row["ticker"]: row["reason"] for row in feed.last_decisions if row["event_type"] == "catalyst_rejected"}
    # Rejected either by the common-word name rule (with the company-name files present)
    # or, without them, by the feed's explicit-subject check for ambiguous tickers.
    assert rejected["NOW"] in {"ticker_relevance:ticker_word_without_company_name",
                               "ambiguous_ticker_subject_not_explicit"}
    assert rejected["HUT"] == "backward_looking_price_recap"


def test_capacity_reserves_opening_and_catalyst_candidates() -> None:
    events = []
    capacity = CandidateCapacityPolicy(opening_reserve=1, catalyst_reserve=1)
    config = replace(
        IntradayStructureConfig(), candidate_limit=3, min_average_dollar_volume=0,
        candidate_capacity=capacity,
    )
    engine = IntradayStructureEngine(config, candidate_event_sink=events.append)
    for index in range(3):
        engine.register_candidate(Candidate(
            f"BASE{index}", OPEN + timedelta(seconds=index), Direction.LONG,
            ("high_liquidity_universe",), score=0.99 - index * 0.01,
        ))
    assert engine.register_candidate(Candidate(
        "OPEN", OPEN + timedelta(minutes=1), Direction.LONG,
        ("opening_momentum",), score=0.60,
    ))
    assert engine.register_candidate(Candidate(
        "NEWS", OPEN + timedelta(minutes=2), Direction.LONG,
        ("validated_catalyst",), score=0.62,
    ))
    retained = {candidate.ticker for candidate in engine.candidates.values()}
    assert {"OPEN", "NEWS"}.issubset(retained)
    assert len(retained) == 3
    assert any(row["event_type"] == "candidate_evicted" for row in events)


def test_opening_reserve_keeps_the_newest_emissions_not_the_morning_scores() -> None:
    """A 24 h TTL let high-score 09:31 gap names hold every reserved slot all day."""
    capacity = CandidateCapacityPolicy(opening_reserve=1, catalyst_reserve=0)
    config = replace(IntradayStructureConfig(), candidate_limit=2, min_average_dollar_volume=0,
                     candidate_capacity=capacity)
    engine = IntradayStructureEngine(config)
    engine.register_candidate(Candidate("GAP1", OPEN, Direction.LONG, ("opening_momentum",), score=0.95))
    engine.register_candidate(Candidate("GAP2", OPEN, Direction.LONG, ("opening_momentum",), score=0.90))
    engine.register_candidate(Candidate("LATE", OPEN + timedelta(hours=4), Direction.LONG,
                                        ("opening_momentum",), score=0.55))
    retained = {candidate.ticker for candidate in engine.candidates.values()}
    assert retained == {"GAP1", "LATE"}, "score-ranked reserve kept GAP1+GAP2 and evicted LATE"


def _flat_universe(tmp_path, tickers):
    universe = tmp_path / "universe.csv"
    _universe(universe, [{"ticker": t, "is_eligible": True, "px": 100.0, "avg_dollar_volume_20d": 1_000_000}
                         for t in tickers])
    return universe


def test_window_budgets_leave_room_after_the_opening(tmp_path) -> None:
    """2026-12-08: the 60-name cap was full by ~09:33, so APP's 09:50 move had no room."""
    tickers = ["A1", "A2", "A3", "LATE1", "LATE2"]
    universe = _flat_universe(tmp_path, tickers)
    feed = OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(
        universe_path=str(universe), top_n=10, min_volume_pace=0.0, daily_bars_dir=_bars_dir(universe),
        stream_feed="sip", scan_end_hour_et=15, max_candidates_per_session=10,
        opening_budget=2, window_budget=1,
    ))
    gap = lambda t, minutes: Bar(t, OPEN + timedelta(minutes=minutes), 105.0, 106.0, 104.8, 105.5, 50_000)
    opening = [c.ticker for t in ("A1", "A2", "A3") for c in feed.observe(gap(t, 1), observed_at=OPEN)]
    assert opening == ["A1", "A2"], "the opening budget stops the third gap name"
    late = feed.observe(gap("LATE1", 25), observed_at=OPEN)  # 09:55 -> the 09:45 window
    assert [c.ticker for c in late] == ["LATE1"] and late[0].metadata["budget_window"] == "09:45"
    assert feed.observe(gap("LATE2", 26), observed_at=OPEN) == [], "one per window"
    assert feed.observe(gap("LATE2", 46), observed_at=OPEN)  # 10:16 -> the 10:15 window


def _reclaim_feed(tmp_path, **overrides):
    universe = _flat_universe(tmp_path, ["FLSH"])
    policy = dict(universe_path=str(universe), top_n=10, min_volume_pace=0.0, daily_bars_dir=_bars_dir(universe),
                  stream_feed="sip", scan_end_hour_et=15, reclaim_enabled=True,
                  min_gap_pct=0.50, min_rth_return_pct=0.50)  # isolate the reclaim trigger
    policy.update(overrides)
    return OpeningMomentumCandidateFeed(OpeningDiscoveryPolicy(**policy))


def _path_bars(closes, start_minute=0, rng=0.10):
    out = []
    for i, close in enumerate(closes):
        prev = closes[i - 1] if i else close
        out.append(Bar("FLSH", OPEN + timedelta(minutes=start_minute + i), prev,
                       max(prev, close) + rng / 2, min(prev, close) - rng / 2, close, 10_000))
    return out


def test_flush_then_reclaim_promotes_a_long_once_on_the_crossing_bar(tmp_path) -> None:
    feed = _reclaim_feed(tmp_path)
    flat = [100.0] * 20                                        # 09:30-09:49, 1m range ~0.10
    flush = [99.6, 99.2, 98.8, 98.6, 98.7]                     # -1.5 from the 100.05 high (~15 ranges, 1.5%)
    climb = [99.0, 99.3, 99.6, 99.85, 100.05, 100.2]           # first close back within 0.25 range of 100.05
    got = []
    for bar in _path_bars(flat + flush + climb):
        got.extend((bar.timestamp, c) for c in feed.observe(bar, observed_at=bar.timestamp))
    assert len(got) == 1
    when, candidate = got[0]
    assert candidate.direction == Direction.LONG
    assert candidate.metadata["discovery_trigger"] == "flush_reclaim"
    assert when == OPEN + timedelta(minutes=29), "the 100.05 close: within the band of the flush-start high"
    assert candidate.metadata["reclaim_depth_pct"] > 0.008


def test_pop_then_fail_promotes_a_short(tmp_path) -> None:
    feed = _reclaim_feed(tmp_path)
    path = [100.0] * 20 + [100.4, 100.8, 101.2, 101.4, 101.3] + [101.0, 100.6, 100.2, 99.9]
    got = [c for bar in _path_bars(path) for c in feed.observe(bar, observed_at=bar.timestamp)]
    assert [c.metadata["discovery_trigger"] for c in got] == ["pop_failure"]
    assert got[0].direction == Direction.SHORT


def test_a_steady_selloff_or_a_shallow_dip_is_not_a_reclaim(tmp_path) -> None:
    feed = _reclaim_feed(tmp_path)
    selloff = [100.0] * 20 + [100.0 - 0.15 * i for i in range(1, 25)]   # never comes back
    assert not [c for bar in _path_bars(selloff) for c in feed.observe(bar, observed_at=bar.timestamp)]
    feed = _reclaim_feed(tmp_path)
    shallow = [100.0] * 20 + [99.9, 99.8, 99.9, 100.0, 100.1]           # 0.25%: below min_flush_pct
    assert not [c for bar in _path_bars(shallow) for c in feed.observe(bar, observed_at=bar.timestamp)]
    feed = _reclaim_feed(tmp_path, reclaim_enabled=False)
    flush = [100.0] * 20 + [99.6, 99.2, 98.8, 98.6, 98.7, 99.0, 99.3, 99.6, 99.85, 100.05]
    assert not [c for bar in _path_bars(flush) for c in feed.observe(bar, observed_at=bar.timestamp)]


def test_candidate_batch_can_persist_once_instead_of_once_per_symbol() -> None:
    saves = []
    store = type("Store", (), {
        "save": lambda self, state: saves.append(len(state["candidates"])),
        "load": lambda self: None,
    })()
    engine = IntradayStructureEngine(
        replace(IntradayStructureConfig(), candidate_limit=10), state_store=store,
    )
    for index in range(3):
        assert engine.register_candidate(Candidate(
            f"BATCH{index}", OPEN, Direction.LONG, ("high_liquidity_universe",), score=0.5,
        ), persist=False)
    assert saves == []
    engine.persist()
    assert saves == [3]


def test_candidate_outcomes_use_next_bar_and_emit_fixed_horizon_mfe_mae(tmp_path) -> None:
    path = tmp_path / "events.jsonl"
    ledger = DecisionEventLedger(path)
    tracker = CandidateOutcomeTracker(ledger, horizons_minutes=(5,))
    candidate = Candidate(
        "CRM", OPEN, Direction.LONG, ("opening_momentum",), score=0.8,
        available_at=OPEN + timedelta(seconds=15),
    )
    tracker.track(candidate)
    tracker.on_bar(Bar("CRM", OPEN, 99, 150, 1, 120, 1_000))  # signal bar must be ignored
    for minute in range(1, 7):
        tracker.on_bar(Bar(
            "CRM", OPEN + timedelta(minutes=minute), 100, 101 + minute,
            99 - minute / 10, 100 + minute / 2, 1_000,
        ))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    payload = rows[0]["payload"]
    assert payload["entry_time"] == (OPEN + timedelta(minutes=1)).isoformat()
    assert payload["entry_price"] == 100
    assert payload["horizon_minutes"] == 5
    assert payload["mfe_return"] > 0
    assert payload["mae_return"] < 0
    assert payload["model_event_time_only"] is True
    assert payload["candidate_availability_lag_seconds"] == 15.0


def test_runner_wires_the_funnel_and_finalizes_archive_manifest(tmp_path) -> None:
    config = replace(
        IntradayStructureConfig(enabled=True, min_average_dollar_volume=0),
        opening_discovery=OpeningDiscoveryPolicy(enabled=False),
        catalyst_discovery=CatalystDiscoveryPolicy(enabled=False),
        evidence=EvidencePolicy(
            enabled=True, event_path=str(tmp_path / "decision_events.jsonl"),
            outcome_horizons_minutes=(5,),
        ),
        state_path=str(tmp_path / "state.json"),
        transition_log_path=str(tmp_path / "transitions.jsonl"),
        signal_path=str(tmp_path / "signals.json"),
        ledger_path=str(tmp_path / "closed.jsonl"),
        abstention_path=str(tmp_path / "abstentions.jsonl"),
        bar_archive_root=str(tmp_path / "archive"),
    )
    runner = IntradayStructureRunner(config, queue.Queue())
    assert runner._register(Candidate("CRM", OPEN, Direction.LONG, ("opening_momentum",), score=0.8))
    events = [json.loads(line) for line in (tmp_path / "decision_events.jsonl").read_text().splitlines()]
    assert events[-1]["event_type"] == "candidate_registered"

    payload = {
        "symbol": "CRM", "timestamp": OPEN.isoformat(),
        "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1_000,
    }
    runner._record_archive(payload)
    next_day = dict(payload, timestamp=(OPEN + timedelta(days=1)).isoformat())
    runner._record_archive(next_day)
    manifest = tmp_path / "archive" / "manifest_20260827.json"
    assert manifest.exists()
    manifest_row = json.loads(manifest.read_text())
    assert manifest_row["bar_count"] == 1
    assert manifest_row["engine_version"] == config.version


def test_funnel_report_groups_candidate_outcomes_without_calling_them_fills() -> None:
    rows = [
        {
            "event_type": "candidate_registered",
            "payload": {"candidate": {"sources": ["opening_momentum"]}},
        },
        {
            "event_type": "setup_transition",
            "payload": {"to_state": "CONFIRMED"},
        },
        {
            "event_type": "candidate_fixed_horizon_outcome",
            "payload": {
                "candidate_sources": ["opening_momentum"], "horizon_minutes": 15,
                "signed_return": 0.02, "mfe_return": 0.03, "mae_return": -0.01,
            },
        },
    ]
    summary = summarize_decision_events(rows)
    assert summary["funnel"]["candidate_registered"] == 1
    assert summary["funnel"]["setup_confirmed"] == 1
    assert summary["fixed_horizon_outcomes"][0]["mean_signed_return"] == 0.02
    assert summary["fixed_horizon_outcomes"][0]["underpowered"] is True
    assert "not broker fills" in render_decision_summary(summary)


import pytest  # noqa: E402


@pytest.mark.parametrize("headline,material", [
    ("IBM stock climbs as analysts raise targets ahead of Quantum Day - StreetInsider", True),  # refused 12-08
    ("Wells Fargo Upgrades Nike to Overweight", True),
    ("UBS Group Issues Pessimistic Forecast for NIKE (NYSE:NKE) Stock Price - MarketBeat", True),
    ("Lululemon Reports Q3 Results, Cuts Annual Guidance", True),
    ("Oklo Stock Gets First Space Battery Supply Deals - Simply Wall St", True),
    ("Alphabet's AI Spending Question Looms Over Q2 Earnings - MarketBeat", False),  # old gate: "Earnings ... MarketBeat"
    ("Super Micro Computer Stock Is Gaining Tuesday: What's Going On?", False),
    ("What Could Lift Vistra Stock Now? - Trefis", False),
])
def test_material_gate_reads_inflected_analyst_and_guidance_phrasing(headline, material):
    from strategies.intraday_structure.candidate_sources import _MATERIAL_CATALYST

    assert bool(_MATERIAL_CATALYST.search(headline)) is material
