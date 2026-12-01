"""group-state@1: causal components, split guard, pre-registered labels, basket rule, append-only log."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signals.group_state import state as S
from signals.group_state.baskets import build_ai_trade_v1


def _bars(prices: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"open": prices, "high": prices * 1.01, "low": prices * 0.99, "close": prices,
                         "volume": 1e6}, index=dates)


def _panel(n_names=30, n_days=260, drift=0.0, seed=0, bench_mu=0.0004, bench_sd=0.01, sd=0.015):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    bench = pd.Series(rng.normal(bench_mu, bench_sd, n_days), index=dates)
    bars = {}
    for i in range(n_names):
        r = 1.5 * bench.to_numpy() + rng.normal(drift, sd, n_days)
        bars[f"T{i:02d}"] = _bars(100 * np.cumprod(1 + r), dates)
    return S.build_panel(bars), bench, dates


def test_components_are_causal():
    panel, bench, dates = _panel()
    members = [f"T{i:02d}" for i in range(30)]
    full = S.group_components(panel, members, bench)
    t = dates[200]
    cut = {k: v.loc[:t] for k, v in panel.items()}
    part = S.group_components(cut, members, bench.loc[:t])
    cols = S.COMPONENTS + ["n_flags"]
    pd.testing.assert_series_equal(full.loc[t, cols].astype(float), part.loc[t, cols].astype(float), check_names=False)
    assert full.loc[t, "state"] == part.loc[t, "state"]


def test_split_day_is_not_a_return_and_the_level_stays_continuous():
    dates = pd.bdate_range("2025-01-02", periods=5)
    b = _bars(np.array([100.0, 101.0, 50.6, 51.0, 51.5]), dates)        # 2:1 split on day 3
    r = S.guarded_returns(b)
    assert np.isnan(r.iloc[2]) and abs(r.iloc[3] - (51.0 / 50.6 - 1)) < 1e-12
    p = S.build_panel({"X": b})
    assert p["lvl"]["X"].iloc[2] == pytest.approx(p["lvl"]["X"].iloc[1])


def test_falling_group_with_weak_breadth_is_breakdown_and_rising_is_strong():
    weak, bench, dates = _panel(drift=-0.004, seed=1)
    # lower highs and breadth are absolute (pre-registered), so "strong" needs a rising market too
    strong, sbench, _ = _panel(drift=+0.004, seed=1, bench_mu=0.002, bench_sd=0.004, sd=0.006)
    members = [f"T{i:02d}" for i in range(30)]
    w = S.group_components(weak, members, bench).iloc[-1]
    s = S.group_components(strong, members, sbench).iloc[-1]
    assert w["F_trend"] and w["F_breadth"] and w["state"] in {"BREAKDOWN", "WEAKENING"}
    assert s["state"] == "STRONG" and s["n_flags"] == 0


def test_capture_asymmetry_measures_falling_more_than_rising():
    dates = pd.bdate_range("2025-01-02", periods=80)
    b = pd.Series(np.where(np.arange(80) % 2 == 0, 0.01, -0.01), index=dates)
    g = np.where(b > 0, 1.0 * b, 2.0 * b)                                 # 1x up days, 2x down days
    bars = {f"T{i}": _bars(100 * np.cumprod(1 + g), dates) for i in range(25)}
    c = S.group_components(S.build_panel(bars), list(bars), b).iloc[-1]
    assert c["up_capture20"] == pytest.approx(1.0) and c["down_capture20"] == pytest.approx(2.0)
    assert c["F_capture"]


def test_too_few_members_is_unknown():
    panel, bench, _ = _panel(n_names=10)
    c = S.group_components(panel, [f"T{i:02d}" for i in range(10)], bench, min_members=20).iloc[-1]
    assert c["state"] == "UNKNOWN"


def test_ai_trade_basket_rule(tmp_path):
    mp, dp = tmp_path / "map.csv", tmp_path / "def.csv"
    pd.DataFrame({
        "ticker": ["NVDA", "NBIS", "AMZN", "JPM", "VRT", "CEG", "DUK", "SPY", "PLTR"],
        "asset_type": ["stock"] * 7 + ["etf", "stock"],
        "theme_1": ["semis_compute", "cloud_neocloud", "mega_cap_platforms", "mega_cap_platforms", "datacenter_infra",
                    "nuclear_uranium", "power_grid_electrification", "semis_compute", "ai_apps_agents"],
        "theme_2": [None, None, "cloud_neocloud", None, "power_grid_electrification", "power_grid_electrification",
                    None, None, None],
        "theme_3": [None] * 9}).to_csv(mp, index=False)
    themes = ["semis_compute", "cloud_neocloud", "datacenter_infra", "mega_cap_platforms", "nuclear_uranium",
              "power_grid_electrification", "ai_apps_agents"]
    groups = ["Semiconductors", "AI Infrastructure", "AI Infrastructure", "Internet", "Nuclear", "Power", "Software"]
    pd.DataFrame({"theme": themes, "industry_group": groups}).to_csv(dp, index=False)
    import signals.group_state.baskets as B
    orig = B.REPO
    B.REPO = tmp_path
    try:
        b = build_ai_trade_v1(mp, dp)
    finally:
        B.REPO = orig
    assert b["subgroups"]["hyperscalers"] == ["AMZN"]           # JPM is mega-cap but not AI
    assert b["subgroups"]["neocloud"] == ["NBIS"]               # AMZN is a hyperscaler, not a neocloud
    assert set(b["core"]) == {"NVDA", "NBIS", "AMZN", "VRT"}    # SPY is an ETF
    assert b["adjacent"]["ai_power"] == ["CEG"]                 # DUK is a regulated utility


def test_append_never_rewrites(tmp_path):
    from signals.group_state.shadow_log import _append

    path = tmp_path / "log.parquet"
    first = pd.DataFrame({"session": ["2026-11-25"], "group": ["ai_core"], "state": ["BREAKDOWN"]})
    assert _append(path, first, ["session", "group"]) == 1
    again = pd.DataFrame({"session": ["2026-11-25", "2026-11-27"], "group": ["ai_core", "ai_core"],
                          "state": ["NORMAL", "WEAKENING"]})
    assert _append(path, again, ["session", "group"]) == 1
    out = pd.read_parquet(path)
    assert out.set_index("session").loc["2026-11-25", "state"] == "BREAKDOWN" and len(out) == 2


def test_news_respects_the_availability_cutoff(tmp_path):
    from signals.group_state.context import news_context

    rec, emb = tmp_path / "rec.parquet", tmp_path / "emb.parquet"
    pd.DataFrame({"record_id": ["a", "b", "c"], "ticker": ["NBIS"] * 3,
                  "headline": ["Debt panic spreads", "Nebius stock down 5.8% on Oct 12", "Late story"],
                  "published_at": pd.to_datetime(["2026-10-13 12:00", "2026-10-13 13:00", "2026-10-13 14:00"], utc=True),
                  "timestamp": pd.NaT, "available_at": pd.to_datetime(["2026-10-13 20:00", "2026-10-13 20:00",
                                                                       "2026-10-15 20:00"], utc=True)}).to_parquet(rec)
    pd.DataFrame({"record_id": ["a", "b", "c"], "finbert_positive_score": [0.01, 0.01, 0.9],
                  "finbert_negative_score": [0.97, 0.97, 0.05], "finbert_available": True}).to_parquet(emb)
    out = news_context(["NBIS"], published_from=pd.Timestamp("2026-10-13", tz="UTC"),
                       cutoff=pd.Timestamp("2026-10-14 13:30", tz="UTC"), records_path=rec, embeddings_path=emb)
    assert out["news_n"] == 2                                   # the late story was not yet available
    assert out["news_scored_ex_recap"] == 1                     # the "stock down 5.8%" recap is excluded


def test_stock_components_equal_one_member_groups():
    panel, bench, dates = _panel(n_names=4, seed=3)
    sc = S.stock_components(panel, bench)
    for t in ["T00", "T03"]:
        g = S.group_components(panel, [t], bench, min_members=1)
        for c in S.COMPONENTS:
            pd.testing.assert_series_equal(sc[c][t], g[c], check_names=False)
        codes = g["state"].map(S.STATE_CODES)
        assert (sc["state_code"][t] == codes).all()


def test_stock_components_ignore_sessions_before_a_listing():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2025-01-02", periods=200)
    bench = pd.Series(rng.normal(0.0004, 0.01, 200), index=dates)
    old = _bars(100 * np.cumprod(1 + rng.normal(0, 0.015, 200)), dates)
    new = _bars(10 * np.cumprod(1 + rng.normal(0, 0.03, 60)), dates[140:])     # listed on session 140
    sc = S.stock_components(S.build_panel({"OLD": old, "NEW": new}), bench)
    for c in ("rel_vs_sma50", "rel_slope20", "capture_asym20", "rel_ret_60"):
        assert sc[c]["NEW"].loc[:dates[140 + 15]].isna().all(), c          # no fake flat pre-listing history
    assert sc["rel_slope20"]["NEW"].loc[dates[161]:].notna().all()
    assert sc["rel_vs_sma50"]["NEW"].loc[dates[191]:].notna().all()
    assert sc["rel_vs_sma50"]["OLD"].loc[dates[60]:].notna().all()


def test_pca_baskets_recover_a_planted_factor():
    from signals.group_state.mechanical import pca_baskets

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=120)
    spy = pd.Series(rng.normal(0, 0.01, 120), index=dates)
    factor = rng.normal(0, 0.02, 120)
    cols = {}
    for i in range(80):
        load = 1.0 if i < 30 else 0.0
        cols[f"N{i:02d}"] = spy.to_numpy() + load * factor + rng.normal(0, 0.01, 120)
    b = pca_baskets(pd.DataFrame(cols, index=dates), spy, k=2, n=30)
    planted = {f"N{i:02d}" for i in range(30)}
    assert max(len(planted & set(b["pc1+"])), len(planted & set(b["pc1-"]))) >= 28


def test_correlation_sectors_use_only_prior_sessions_and_flag_confidence():
    from signals.group_state.mechanical import correlation_sectors

    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2025-01-02", periods=200)
    etf = pd.DataFrame({"XLK": rng.normal(0, 0.01, 200), "XLE": rng.normal(0, 0.01, 200)}, index=dates)
    tech = etf["XLK"] + rng.normal(0, 0.003, 200)
    mixed = 0.5 * etf["XLK"] + 0.5 * etf["XLE"] + rng.normal(0, 0.003, 200)
    ret = pd.DataFrame({"TECH": tech, "MIX": mixed})
    m = dates[150]
    out = correlation_sectors(ret, etf, m)
    assert out.loc["TECH", "sector_etf"] == "XLK" and out.loc["TECH", "confident"]
    assert not out.loc["MIX", "confident"]
    ret2 = ret.copy(); ret2.loc[m:, "TECH"] = etf.loc[m:, "XLE"]          # the future must not matter
    assert correlation_sectors(ret2, etf, m).loc["TECH", "sector_etf"] == "XLK"


def test_shadow_never_logs_an_unfinished_session(tmp_path, monkeypatch):
    """A run during market hours must stop at the last completed session (partial-bar bug, 11-30)."""
    import datetime as dt

    from signals.group_state import shadow_log as L

    now = dt.datetime(2026, 11, 30, 15, 50, tzinfo=dt.timezone.utc)          # 10:50 ET, market open
    assert str(L.expected_session(now)) == "2026-11-27"
    later = dt.datetime(2026, 11, 30, 22, 0, tzinfo=dt.timezone.utc)         # 17:00 ET
    assert str(L.expected_session(later)) == "2026-11-30"


def test_liquid_stocks_skip_a_name_whose_bars_stopped():
    from signals.group_state.shadow_log import liquid_stocks

    dates = pd.bdate_range("2026-06-01", "2026-11-30")
    live = _bars(np.full(len(dates), 50.0), dates)
    dead = _bars(np.full(len(dates), 50.0), dates)[: -60]          # cache stopped ~3 months ago
    out = liquid_stocks({"LIVE": live, "DEAD": dead}, {"LIVE", "DEAD"}, pd.Timestamp("2026-12-01"))
    assert out == ["LIVE"]
