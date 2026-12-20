from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core.swing_watchlist import scan as S
from core.swing_watchlist.tests.synth import bar_after, walk, with_pivot
from scripts.stream_recorder.minute_bars import BARS_FILE


def _panel(extra: dict | None = None) -> S.BarPanel:
    frames = {"SPY": walk(300, seed=1, price=500, volume=5e7), "QQQ": walk(300, seed=2, price=400, volume=3e7),
              "IWM": walk(300, seed=3, price=200, volume=2e7)}
    for i in range(12):
        frames[f"N{i:02d}"] = walk(300, seed=10 + i, price=50 + i, volume=1e6 * (1 + i))
    pivot = with_pivot(walk(284, seed=99, price=80, volume=3e7))   # most traded name, same last session
    frames["PIVT"] = pivot
    frames.update(extra or {})
    return S.BarPanel(frames, sip_dirs=())   # hermetic: no research files


def _as_of(panel):
    return panel.frames["PIVT"].index[-1].date()


def test_scan_ranks_the_planted_pivot_first_with_a_plan():
    panel = _panel()
    out = S.scan_session(panel, _as_of(panel), pool_n=10)
    top = out["top"][0]
    assert top["ticker"] == "PIVT" and top["family"] == "pivot" and top["state"] == "trigger"
    assert top["adv_rank"] == 1 and top["spotlight"] == 1.0
    assert top["plan"]["stop"] < top["close"] < top["plan"]["targets"][0]["price"]
    assert out["counts"]["pool"] == 10 and out["basis"] == "completed"
    assert set(out["market"]) >= {"SPY", "QQQ", "IWM", "label", "breadth50"}
    assert out["rules"]["version"] == "swing-watch@1"


def test_pool_is_ranked_on_prior_volume_not_the_scanned_day():
    panel = _panel()
    as_of = _as_of(panel)
    out = S.scan_session(panel, as_of, pool_n=3)
    # PIVT's reversal-day volume is 3x; the pool rank uses the 20 sessions before it, and it still leads
    assert out["counts"]["pool"] == 3
    assert {c["ticker"] for c in out["top"]} <= {"PIVT", "N11", "N10"}


def test_a_split_like_gap_inside_the_lookback_skips_the_name():
    split = with_pivot(walk(284, seed=98, price=80, volume=3e7))
    split.iloc[-30:, :4] /= 10.0  # an unadjusted 10:1 forward split 30 sessions ago
    split.iloc[-30:, 4] *= 10.0
    panel = _panel({"SPLT": split})
    out = S.scan_session(panel, _as_of(panel), pool_n=20)
    assert out["counts"]["corporate_action"] == 1
    assert "SPLT" not in {c["ticker"] for c in out["top"] + out["setting_up"]}
    assert panel.corporate_action("SPLT", _as_of(panel)) is not None


def test_replay_uses_only_bars_up_to_the_session():
    panel = _panel()
    as_of = _as_of(panel)
    panel.add("PIVT", bar_after(panel.frames["PIVT"], 1.04))  # a later bar exists
    out = S.scan_session(panel, as_of, pool_n=10)
    assert out["top"][0]["ticker"] == "PIVT" and out["top"][0]["state"] == "trigger"


def test_history_appends_the_forming_bar_with_its_pace():
    panel = _panel()
    last = panel.frames["SPY"].index[-1].date()
    today = S.next_trading_day(last)
    bars = pd.DataFrame({"open": [500.0], "high": [505.0], "low": [499.0], "close": [503.0], "volume": [1e7]},
                        index=pd.Index(["SPY"], name="symbol"))
    fm = S.Forming(day=today, bars=bars, pace=0.4, at=datetime(2026, 1, 1), complete=False)
    h = S.history(panel, "SPY", today, fm)
    assert h.index[-1].date() == today and h["vol_pace"].iat[-1] == 0.4 and h["vol_pace"].iat[-2] == 1.0
    assert S.history(panel, "N00", today, fm) is None   # no forming bar for that name -> no row for today


def _write_day(root, day: date, symbols=("AAA", "BBB"), minutes=390, start="09:30"):
    d = root / day.isoformat()
    d.mkdir(parents=True)
    t0 = pd.Timestamp(f"{day} {start}", tz="America/New_York")
    rows = []
    for s in symbols:
        for i in range(minutes):
            vol = 3000 if i < 30 or i >= 360 else 1000   # heavy open and close
            rows.append({"symbol": s, "minute": (t0 + pd.Timedelta(minutes=i)).tz_convert("UTC"),
                         "open": 10 + i * 0.01, "high": 10.05 + i * 0.01, "low": 9.95 + i * 0.01,
                         "close": 10 + i * 0.01, "volume": vol, "trades": 5, "bid": 0.0, "ask": 0.0, "complete": True})
    # a pre-market minute that must be ignored
    rows.append({"symbol": symbols[0], "minute": (t0 - pd.Timedelta(minutes=30)).tz_convert("UTC"), "open": 1.0,
                 "high": 99.0, "low": 0.5, "close": 1.0, "volume": 10**9, "trades": 1, "bid": 0.0, "ask": 0.0, "complete": True})
    pd.DataFrame(rows).to_parquet(d / BARS_FILE, index=False)


def test_volume_curve_and_forming_bar_from_the_collector(tmp_path):
    for day in (date(2026, 12, 14), date(2026, 12, 15)):
        _write_day(tmp_path, day)
    curve = S.volume_curve(tmp_path, date(2026, 12, 16))
    assert curve.shape == (390,) and curve[-1] == pytest.approx(1.0)
    assert curve[29] > 30 / 390   # the open is heavier than an even spread
    _write_day(tmp_path, date(2026, 12, 16), minutes=120)
    now = datetime(2026, 12, 16, 16, 45, tzinfo=timezone.utc)   # 11:45 ET
    fm = S.build_forming(date(2026, 12, 16), now, tmp_path, curve)
    assert not fm.complete and fm.at.strftime("%H:%M") == "11:29"
    assert fm.pace == pytest.approx(curve[119])
    row = fm.bars.loc["AAA"]
    assert row["open"] == 10.0 and row["high"] == pytest.approx(10.05 + 1.19) and row["volume"] == 30 * 3000 + 90 * 1000


def test_earnings_context_separates_known_reports_from_upcoming_ones():
    ev = pd.DataFrame({
        "ticker": ["AAA", "AAA"], "report_date": ["2026-11-19", "2026-12-21"],
        "report_ts": ["2026-11-19 21:05:00+00:00", "2026-12-21 21:05:00+00:00"],
        "timing": ["amc", "amc"], "available_date": ["2026-11-20", "2026-12-22"],
        "observed_at": ["2026-11-01 00:00:00+00:00", "2026-12-17 00:00:00+00:00"], "surprise_pct": [5.0, 0.0]})
    cutoff = datetime(2026, 12, 18, 20, 0, tzinfo=S.ET)
    out = S.earnings_context(ev, ["AAA"], date(2026, 12, 18), cutoff)["AAA"]
    assert out["last"]["date"] == "2026-11-19" and out["next"]["date"] == "2026-12-21"
    assert out["next"]["sessions"] == 2 and out["next"]["seen_later"] is False
    early = S.earnings_context(ev, ["AAA"], date(2026, 11, 18), datetime(2026, 11, 18, 20, 0, tzinfo=S.ET))["AAA"]
    assert "last" not in early and early["next"]["date"] == "2026-11-19"


def test_scan_log_is_written_once_and_only_for_completed_bars(tmp_path):
    panel = _panel()
    out = S.scan_session(panel, _as_of(panel), pool_n=10)
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    path = S.write_scan_log(out, now, tmp_path)
    assert path is not None and S.write_scan_log(out, now, tmp_path) is None
    log = pd.read_parquet(path)
    assert set(log["list"]) >= {"top"} and log.loc[log["list"] == "top", "ticker"].iat[0] == "PIVT"
    assert S.write_scan_log({**out, "basis": "forming", "as_of": "2030-01-02"}, now, tmp_path) is None


def test_evaluate_ticker_reports_states_without_pool_rules():
    panel = _panel()
    ev = S.evaluate_ticker(panel, "PIVT", _as_of(panel))
    assert ev["pivot_state"] == "trigger" and ev["pivot_plan"]["entry"] == ev["close"]
    assert ev["pivot_trigger_date"] == _as_of(panel).isoformat()
    assert S.evaluate_ticker(panel, "NOPE", _as_of(panel)) is None


def test_rvol_baseline_across_the_feed_switch_is_flagged():
    idx = pd.DatetimeIndex(pd.bdate_range("2026-05-01", "2026-07-15"))
    f = {"_index": idx}
    A = S.columns(f)
    pos = int(np.searchsorted(idx, pd.Timestamp("2026-06-10")))
    assert S._rvol_reliable(A, pos) is False
    assert S._rvol_reliable(A, len(idx) - 1) is True


# ---------------------------------------------------------------- one-feed liquidity
def _sip_file(root, ticker, df, scale=1.0):
    """Write ``df`` as a research SIP daily file (timestamps at 04:00 UTC = ET midnight)."""
    root.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"symbol": ticker, "timestamp": (df.index + pd.Timedelta(hours=4)).tz_localize("UTC"),
                        "close": df["close"].to_numpy(), "volume": df["volume"].to_numpy() * scale})
    out.to_parquet(root / f"{ticker}.parquet", index=False)


def test_splice_uses_sip_before_the_switch_only_when_both_feeds_agree_after_it():
    cache = walk(300, seed=5)                       # 2025-06 .. 2026-08, straddles FEED_SWITCH
    pre = cache.index < pd.Timestamp(S.FEED_SWITCH)
    iex = cache.copy()
    iex.loc[pre, "volume"] /= 30.0                  # the cache's IEX era
    s, status = S.spliced_dollar_volume(iex, cache)
    assert status == "spliced"
    assert np.allclose(s.to_numpy(), (cache["close"] * cache["volume"]).to_numpy())
    s, status = S.spliced_dollar_volume(iex, cache.assign(volume=cache["volume"] * 7))   # a different security
    assert status.startswith("overlap_mismatch") and s.isna().all()      # neither feed trusted: unrankable
    s, status = S.spliced_dollar_volume(iex, cache[cache.index < pd.Timestamp("2026-06-10")])
    assert status == "overlap_short" and s[pre].isna().all()
    assert S.spliced_dollar_volume(iex, None)[1] == "no_sip_history"


def test_adv_is_the_prior_twenty_sessions_and_reads_sip_only_for_pre_switch_windows(tmp_path):
    cache = walk(300, seed=6)
    pre = cache.index < pd.Timestamp(S.FEED_SWITCH)
    iex = cache.copy()
    iex.loc[pre, "volume"] /= 30.0
    _sip_file(tmp_path / "sip", "AAA", cache)
    panel = S.BarPanel({"AAA": iex}, sip_dirs=(tmp_path / "sip",))
    dv = cache["close"] * cache["volume"]
    late = cache.index[-1].date()
    assert panel.adv("AAA", late) == pytest.approx(dv.iloc[-21:-1].mean())
    assert panel.splice_status["AAA"] == "spliced"     # checked once per name, even for post-switch windows
    early = cache.index[100].date()
    assert panel.adv("AAA", early) == pytest.approx(dv.iloc[80:100].mean())   # SIP-sized, not IEX-sized
    assert panel.splice_status["AAA"] == "spliced"
    assert S.BarPanel({"AAA": iex}, sip_dirs=()).adv("AAA", early) is None    # no SIP history: cannot rank


def test_pct_within_matches_rank_on_the_reference_and_places_outsiders_on_its_scale():
    ref = pd.Series([5.0, 1.0, 3.0, 3.0, 9.0])
    assert np.allclose(S.pct_within(ref, ref).to_numpy(), ref.rank(pct=True).to_numpy())
    out = S.pct_within(pd.Series([0.0, 4.0, 100.0, np.nan]), ref)
    assert out.iloc[0] == pytest.approx(0.1) and 0.4 < out.iloc[1] < 0.8 and out.iloc[2] == 1.0 and np.isnan(out.iloc[3])


def test_pool_is_the_top_n_stocks_plus_watched_names_without_reordering_the_liquid_ones():
    panel = _panel({"ETF1": walk(300, seed=60, price=300, volume=9e7)})   # the most traded symbol, a fund
    as_of = _as_of(panel)
    base = S.scan_session(panel, as_of, pool_n=5, funds={"ETF1"})
    assert base["counts"]["fund"] == 1 and base["counts"]["liquid"] == 5 and base["counts"]["outside_top"] == 8
    liquid = {c["ticker"] for c in base["top"] + base["setting_up"]}
    assert "ETF1" not in liquid
    mine = S.scan_session(panel, as_of, pool_n=5, funds={"ETF1"}, include=["N00", "ETF1", "SPY", "GONE"])
    assert mine["counts"]["pool"] == 7 and mine["counts"]["watched"] == 2          # N00 + ETF1; SPY is a benchmark
    assert mine["watched_skipped"] == {"GONE": "no daily bars loaded"}
    by_t = {c["ticker"]: c for c in mine["top"] + mine["setting_up"]}
    for t, c in {c["ticker"]: c for c in base["top"]}.items():   # liquid names score the same with or without notes
        assert by_t[t]["score"] == pytest.approx(c["score"]) and by_t[t]["adv_rank"] == c["adv_rank"]
    assert mine["market"]["breadth50"] == base["market"]["breadth50"]                 # breadth = liquid stocks only


def test_watched_name_card_is_flagged_and_has_no_liquidity_rank():
    panel = _panel({"MINE": with_pivot(walk(284, seed=61, price=20, volume=1e4))})    # tiny volume, outside the top
    out = S.scan_session(panel, _as_of(panel), pool_n=5, include=["MINE"])
    card = next(c for c in out["top"] + out["pivot"] if c["ticker"] == "MINE")
    assert card["watched"] and not card["liquid"] and card["adv_rank"] is None and card["family"] == "pivot"
    frame = S.scan_log_frame(out, datetime(2026, 8, 10, 22, tzinfo=timezone.utc))
    row = frame[(frame["ticker"] == "MINE") & (frame["list"] == "top")].iloc[0]
    assert bool(row["watched"]) and not bool(row["liquid"]) and row["pool_n"] == 5


def test_news_since_keeps_fresh_known_headlines_and_drops_recaps_and_duplicates():
    t0 = pd.Timestamp("2026-12-17 21:00", tz="UTC")     # prior close
    rows = [
        ("MU", t0 + pd.Timedelta(hours=12), "MU wins a big contract", "other", t0 + pd.Timedelta(hours=12, minutes=1)),
        ("MU", t0 + pd.Timedelta(hours=12, minutes=5), "MU wins a big  contract", "other", t0 + pd.Timedelta(hours=12, minutes=6)),
        ("MU", t0 + pd.Timedelta(hours=13), "MU stock hits all-time high", "price_recap", t0 + pd.Timedelta(hours=13)),
        ("MU", t0 - pd.Timedelta(hours=30), "old story re-surfaced", "other", t0 + pd.Timedelta(hours=12)),
        ("MU", t0 + pd.Timedelta(hours=14), "arrives after the cutoff", "other", t0 + pd.Timedelta(hours=16)),
        ("AMD", t0 + pd.Timedelta(hours=12), "AMD news", "other", t0 + pd.Timedelta(hours=12)),
    ]
    rows += [("MU", t0 + pd.Timedelta(hours=11), "MU upgraded to buy at Firm X - Outlet A", "other", t0 + pd.Timedelta(hours=11)),
             ("MU", t0 + pd.Timedelta(hours=11, minutes=2), "MU upgraded to buy at Firm X - Outlet B", "other", t0 + pd.Timedelta(hours=11, minutes=3))]
    news = pd.DataFrame(rows, columns=["ticker", "timestamp", "headline", "information_direction", "available"])
    news = news.assign(source=["alpaca_news"] * 6 + ["google_news_rss"] * 2, catalyst_family="company_news",
                       catalyst_subtype=["general_company_news"] * 6 + ["analyst_rating_target"] * 2, catalyst_score=0.5)
    out = S.news_since(news, ["MU"], t0.to_pydatetime(), (t0 + pd.Timedelta(hours=15)).to_pydatetime())
    assert list(out) == ["MU"]
    assert [(n["headline"], n["catalyst"]) for n in out["MU"]] == [
        ("MU upgraded to buy at Firm X - Outlet B", True), ("MU wins a big  contract", False)]   # catalysts first
    assert S.news_window_start(date(2026, 12, 18)) == datetime(2026, 12, 17, 21, 0, tzinfo=timezone.utc)
    assert S.news_since(None, ["MU"], t0, t0) == {}


def test_earnings_since_uses_when_the_report_became_public():
    ev = pd.DataFrame({"ticker": ["AAA", "BBB"], "report_date": ["2026-12-18", "2026-12-18"],
                       "report_ts": ["2026-12-18 12:00:00+00:00", "2026-12-18 21:05:00+00:00"],
                       "timing": ["BMO", "AMC"], "available_date": ["2026-12-18", "2026-12-21"],
                       "observed_at": ["2026-12-10 00:00:00+00:00"] * 2, "surprise_pct": [12.0, None]})
    start = S.news_window_start(date(2026, 12, 18))
    noon = datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)
    out = S.earnings_since(ev, ["AAA", "BBB"], start, noon)
    assert list(out) == ["AAA"] and out["AAA"]["timing"] == "BMO"      # BBB reports after the close: not yet
    assert S.earnings_since(None, ["AAA"], start, noon) == {}
