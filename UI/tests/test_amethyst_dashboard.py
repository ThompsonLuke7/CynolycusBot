from __future__ import annotations

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from UI import dealer_positioning_dashboard as dealer_dashboard
from UI.amethyst_dashboard import AmethystDashboardApp, _PAGE, _daily_price_levels, _json_safe
from UI.dealer_positioning_dashboard import _select_expirations_for_scope
from UI.ui_chrome import CHART_LIB_SCRIPT

pytestmark = pytest.mark.safe


def test_amethyst_view_joins_local_daily_bars_with_fake_dealer_grid(tmp_path):
    bars_dir = tmp_path / "bars"
    bars_dir.mkdir()
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01", periods=3, tz="UTC"),
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.5, 10.5, 11.5],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000, 1200, 1400],
        }
    ).to_parquet(bars_dir / "BOX.parquet", index=False)

    def fake_grid(symbol, expiration_scope, window_pct):
        assert symbol == "BOX"
        assert expiration_scope == "daily_week"
        assert window_pct == 0.08
        return {
            "expiration_scope": expiration_scope,
            "expirations": ["2026-07-10"],
            "levels": {
                "spot": 12.5,
                "call_wall": 14.0,
                "put_wall": 11.0,
                "nearest_magnet": 13.0,
            },
            "rows": [
                {
                    "strike": 13.0,
                    "net_gex": 250000.0,
                    "total_abs_gex": 300000.0,
                    "total_vex": 12000.0,
                    "call_oi": 100,
                    "put_oi": 50,
                    "tags": ["magnet"],
                    "zone": "magnet",
                }
            ],
        }

    app = AmethystDashboardApp(bars_root=bars_dir, grid_loader=fake_grid)
    payload = app.view(symbol="box", days=30, expiration_scope="daily_week", window_pct=0.08)

    assert payload["symbol"] == "BOX"
    assert payload["expiration_scope"] == "daily_week"
    assert len(payload["bars"]) == 3
    assert payload["levels"]["nearest_magnet"] == 13.0
    assert payload["rows"][0]["zone"] == "magnet"
    json.dumps(_json_safe(payload), allow_nan=False)


def test_amethyst_view_keeps_bars_when_grid_lookup_fails(tmp_path):
    bars_dir = tmp_path / "bars"
    bars_dir.mkdir()
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01", periods=1, tz="UTC"),
            "open": [10.0],
            "high": [11.0],
            "low": [9.5],
            "close": [10.5],
            "volume": [1000],
        }
    ).to_parquet(bars_dir / "SPY.parquet", index=False)

    app = AmethystDashboardApp(
        bars_root=bars_dir,
        grid_loader=lambda symbol, dtes, window_pct: (_ for _ in ()).throw(RuntimeError("chain unavailable")),
    )

    payload = app.view(symbol="SPY")

    assert len(payload["bars"]) == 1
    assert payload["rows"] == []
    assert payload["grid"]["error"] == "chain unavailable"


def test_amethyst_intraday_loader_requests_iex_1m_and_keeps_regular_session_bars(tmp_path):
    app = AmethystDashboardApp(bars_root=tmp_path, grid_loader=lambda *_: {})

    class FakeMarketClient:
        request = None

        def get_stock_bars(self, **kwargs):
            self.request = kwargs
            return {"bars": {"QQQ": [
                {"t": "2026-12-02T14:29:00Z", "o": 9, "h": 10, "l": 8, "c": 9, "v": 10},
                {"t": "2026-12-02T14:30:00Z", "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 20},
                {"t": "2026-12-02T21:00:00Z", "o": 10.5, "h": 11, "l": 10, "c": 10.8, "v": 30},
                {"t": "2026-12-02T21:01:00Z", "o": 11, "h": 12, "l": 10, "c": 11, "v": 40},
            ]}}

    client = FakeMarketClient()
    app._market_client = client
    bars = app._load_intraday_bars("QQQ", now=datetime(2026, 12, 2, 21, 2, tzinfo=timezone.utc))

    assert client.request["timeframe"] == "1Min"
    assert client.request["feed"] == "iex"
    assert client.request["adjustment"] == "raw"
    # 16:00 ET (21:00Z) is the first after-hours minute; extended hours come from SIP, not this loader.
    assert [bar["timestamp"] for bar in bars] == ["2026-12-02T14:30:00+00:00"]


def test_amethyst_forming_quote_candle_tracks_sampled_midpoint_extremes():
    app = AmethystDashboardApp(grid_loader=lambda *_: {})
    entry = {}
    first = app._update_forming_quote_bar(entry, {
        "timestamp": "2026-12-02T14:30:10+00:00", "price": 670.0,
    })
    second = app._update_forming_quote_bar(entry, {
        "timestamp": "2026-12-02T14:30:40+00:00", "price": 670.5,
    })
    third = app._update_forming_quote_bar(entry, {
        "timestamp": "2026-12-02T14:30:55+00:00", "price": 669.8,
    })

    assert first["open"] == 670.0
    assert second["high"] == 670.5
    assert third["low"] == 669.8
    assert third["close"] == 669.8
    assert third["volume"] is None
    assert third["forming"] is True


def test_amethyst_page_has_wired_modes_and_no_dead_nav_labels():
    assert "data-mode=gex" in _PAGE
    assert "data-mode=vex" in _PAGE
    assert "data-mode=matrix" in _PAGE
    assert "data-scope=daily_week" in _PAGE
    assert "data-scope=through_month" in _PAGE
    assert "data-scope=two_months" in _PAGE
    assert "data-scope=next_expiration" not in _PAGE
    assert "data-scope=three_months" not in _PAGE
    assert "Next Weekly" not in _PAGE
    assert "3 Exp" not in _PAGE
    assert "id=dtes" not in _PAGE
    assert "value=.50" in _PAGE
    assert "Read Only" not in _PAGE
    assert "Dealer levels" not in _PAGE
    assert "resetView" in _PAGE
    # Chart: vendored Lightweight Charts (wheel/drag zoom and the crosshair come from the library),
    # same-price levels merged into one labelled line, levels kept in the autoscaled range.
    assert CHART_LIB_SCRIPT in _PAGE and "LightweightCharts" in _PAGE
    assert "id=insight" in _PAGE
    assert "function syncLevels" in _PAGE and "join(' · ')" in _PAGE
    assert "autoscaleInfoProvider" in _PAGE
    assert "heatMetric" in _PAGE
    assert "heatStyle" in _PAGE
    assert "subscribeCrosshairMove" in _PAGE
    assert "function levelPrice" in _PAGE
    assert "Number(levels[s[0]])" not in _PAGE
    assert "background-color:rgba" in _PAGE
    assert "linear-gradient(90deg,rgba('+color+'" not in _PAGE
    assert "title=" in _PAGE
    assert "Spyglass" not in _PAGE
    assert "Watchlists" not in _PAGE


def test_expiration_scope_selection_handles_weeklies_dailies_and_monthlies():
    expirations = [
        "2026-07-06",
        "2026-07-07",
        "2026-07-10",
        "2026-07-17",
        "2026-07-24",
        "2026-07-31",
        "2026-08-07",
        "2026-08-14",
        "2026-08-21",
        "2026-09-18",
    ]
    ref_date = pd.Timestamp("2026-07-03").date()

    assert _select_expirations_for_scope(expirations, "next_expiration", ref_date=ref_date) == ("2026-07-06",)
    assert _select_expirations_for_scope(expirations, "daily_week", ref_date=ref_date) == (
        "2026-07-06",
        "2026-07-07",
        "2026-07-10",
    )
    assert _select_expirations_for_scope(expirations, "through_month", ref_date=ref_date) == (
        "2026-07-06",
        "2026-07-07",
        "2026-07-10",
        "2026-07-17",
    )
    assert _select_expirations_for_scope(expirations, "two_months", ref_date=ref_date) == (
        "2026-07-06",
        "2026-07-07",
        "2026-07-10",
        "2026-07-17",
        "2026-07-24",
        "2026-07-31",
        "2026-08-07",
        "2026-08-14",
        "2026-08-21",
    )


def test_expiration_scope_selection_matches_nbis_weekly_monthly_shape():
    expirations = ["2026-07-10", "2026-07-17", "2026-07-24", "2026-07-31", "2026-08-07", "2026-08-21", "2026-09-18"]
    ref_date = pd.Timestamp("2026-07-03").date()

    assert _select_expirations_for_scope(expirations, "next_expiration", ref_date=ref_date) == ("2026-07-10",)
    assert _select_expirations_for_scope(expirations, "daily_week", ref_date=ref_date) == ("2026-07-10",)
    assert _select_expirations_for_scope(expirations, "through_month", ref_date=ref_date) == (
        "2026-07-10",
        "2026-07-17",
    )
    assert _select_expirations_for_scope(expirations, "two_months", ref_date=ref_date) == (
        "2026-07-10",
        "2026-07-17",
        "2026-07-24",
        "2026-07-31",
        "2026-08-07",
        "2026-08-21",
    )


@pytest.mark.parametrize(
    "ref, last",
    [
        ("2026-12-04", "2026-12-04"),  # ordinary Friday: that day's expiry only
        ("2026-12-14", "2026-12-18"),  # monthly week ends on the monthly Friday
        ("2026-12-18", "2026-12-18"),
        ("2026-12-19", "2026-12-24"),  # weekend -> next week, holiday Friday
    ],
)
def test_through_week_stops_at_the_end_of_the_current_week(ref, last):
    expirations = ["2026-12-04", "2026-12-14", "2026-12-18", "2026-12-21", "2026-12-24", "2026-12-31", "2027-01-08"]

    selected = _select_expirations_for_scope(expirations, "daily_week", ref_date=pd.Timestamp(ref).date())

    assert selected[0] >= ref
    assert selected[-1] == last


def test_through_month_accepts_a_holiday_shifted_monthly():
    # Juneteenth 2027 observed on Friday 06-18, so the monthly expires Thursday 06-17.
    expirations = ["2027-06-11", "2027-06-17", "2027-06-25", "2027-07-16"]

    selected = _select_expirations_for_scope(expirations, "through_month", ref_date=pd.Timestamp("2027-06-07").date())

    assert selected == ("2027-06-11", "2027-06-17")


def test_custom_dte_queries_and_aggregates_only_the_selected_expirations(tmp_path, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 11, 15, tzinfo=timezone.utc).astimezone(tz)

    requested = []

    class ChainClient:
        def __init__(self, config):
            pass

        def get_option_chain(self, symbol, ref_date, *, from_date, to_date):
            requested.append((from_date, to_date))
            return {"underlyingPrice": 100.0, "options": [
                {"expirationDate": expiry, "putCall": "CALL", "strikePrice": strike, "openInterest": 100, "gamma": 0.05}
                for expiry, strike in [("2027-01-10", 101), ("2027-01-11", 102), ("2027-02-19", 103),
                                       ("2027-03-10", 104), ("2027-03-11", 105)]
            ]}

    monkeypatch.setattr(dealer_dashboard, "datetime", FixedClock)
    monkeypatch.setattr("strategies.dealer_positioning.schwab_adapter.SchwabDealerDataClient", ChainClient)
    dealer = dealer_dashboard.DealerDashboardApp()
    app = AmethystDashboardApp(bars_root=tmp_path, grid_loader=lambda symbol, scope, window: dealer.chain_grid(
        symbol=symbol, expiration_scope=scope, strike_window_pct=window,
    ))
    app._tape = SimpleNamespace(query=lambda **kwargs: kwargs)

    view = app.view(symbol="SPY", expiration_scope="custom:031:089")
    assert view["expiration_scope"] == "custom:31:89"
    assert view["grid"]["expirations"] == ["2027-01-11", "2027-02-19", "2027-03-10"]
    assert [row["strike"] for row in view["rows"]] == [102, 103, 104]
    assert app.flow({"symbol": "SPY", "scope": "custom:31:89"})["expiry"] == date(2027, 1, 11)
    empty = app.view(symbol="SPY", expiration_scope="custom:91:120")
    assert empty["rows"] == []
    assert empty["error"] == "No listed expirations in 91–120 calendar DTE"
    app.view(symbol="SPY", expiration_scope="custom:31:89")
    assert requested == [(date(2027, 1, 11), date(2027, 3, 10)), (date(2027, 3, 12), date(2027, 4, 10))]


@pytest.mark.parametrize("scope", ["custom", "custom:89:31", "custom:-1:89", "custom:31.5:89"])
def test_custom_dte_rejects_invalid_bounds(tmp_path, scope):
    app = AmethystDashboardApp(bars_root=tmp_path, grid_loader=lambda *_: pytest.fail("unexpected chain request"))
    with pytest.raises(ValueError, match="calendar DTE"):
        app.view(symbol="SPY", expiration_scope=scope)


def test_daily_price_levels_use_completed_sessions_and_confirm_swings():
    bars = [{"timestamp": stamp.isoformat(), "high": 101, "low": 99, "close": 100}
            for stamp in pd.bdate_range(end="2026-11-27", periods=61, tz="UTC")]
    bars[1]["high"], bars[2]["low"] = 130, 70
    bars[-15]["high"], bars[-14]["low"] = 110, 90
    bars[-10]["high"], bars[-9]["low"] = 104, 96
    bars[-3]["high"], bars[-1]["high"] = 107, 200

    def levels(hour):
        # November 27 is a half-day with a 13:00 ET close.
        return {level["label"]: level["price"] for level in _daily_price_levels(
            bars, 100, now=datetime(2026, 11, 27, hour, tzinfo=timezone.utc),
        )}

    assert levels(17) == {"20D High": 110, "20D Low": 90, "60D High": 130, "60D Low": 70,
                          "Support 1": 96, "Resistance 1": 104}
    assert levels(18)["20D High"] == 200


def test_page_refreshes_the_chain_and_offers_a_volume_view():
    assert "setInterval(refreshChain,CHAIN_REFRESH_MS)" in _PAGE
    assert "data-mode=volume" in _PAGE
    assert "Levels as of " in _PAGE


def test_page_exposes_daily_level_guide_and_gex_column_help():
    assert "id=levelGuide name=chart-tools hidden" in _PAGE
    assert "<summary class=mini>Level guide</summary>" in _PAGE
    assert "<dt>Support and Resistance</dt>" in _PAGE
    assert "<dt>Gross GEX ↑ / ↓</dt>" in _PAGE
    assert "guide.hidden=TF!=='1d'" in _PAGE
    assert "MATRIX_HEADER_HELP[key]" in _PAGE


def test_levels_menu_exposes_categories_and_individual_level_selection():
    assert "id=levelMenu name=chart-tools" in _PAGE
    for kind in ("floor", "ceiling", "magnet", "flip", "vega", "volume", "dailyGex", "dailyRange",
                 "support", "resistance", "session", "round"):
        assert f"data-level-kind={kind}" in _PAGE
    assert "<summary>Individual levels</summary>" in _PAGE
    assert "id=showLevels" in _PAGE and "id=hideLevels" in _PAGE
    assert "groupLevels(levels)" in _PAGE
    assert "Potential upswing toward" not in _PAGE


def test_amethyst_shows_repriced_zero_gamma_as_the_flip(tmp_path):
    def grid(symbol, scope, window_pct):
        return {
            "levels": {"gamma_flip": 110.0},
            "zero_gamma": 101.2,
            "rows": [{"strike": 101.0, "tags": []}, {"strike": 110.0, "tags": ["gamma flip"]}],
        }

    payload = AmethystDashboardApp(bars_root=tmp_path, grid_loader=grid).view(symbol="SPY")

    assert payload["levels"]["gamma_flip"] == 101.2
    assert [row["tags"] for row in payload["rows"]] == [["gamma flip"], []]


def test_amethyst_ranks_magnets_by_strength_and_marks_busiest_strikes(tmp_path):
    def row(strike, net_gex, volume, tags=(), *, gross_gex=None):
        return {"strike": strike, "net_gex": net_gex, "call_volume": volume, "put_volume": 0.0,
                "call_oi": 100.0, "put_oi": 0.0, "tags": list(tags),
                "total_abs_gex": abs(net_gex) if gross_gex is None else gross_gex}

    def grid(symbol, scope, window_pct):
        return {
            "levels": {"spot": 100.4, "next_magnet_above": 102.0, "call_wall": 125.0},
            "rows": [
                row(80.0, -900.0, 9000.0),  # bigger than anything, but outside the 3% band
                row(99.0, -40.0, 500.0),
                row(101.0, -10.0, 800.0),
                row(102.0, -9.0, 100.0, ["magnet above"]),  # under 25% of the largest
                row(103.0, 20.0, 300.0),
                row(115.0, 0.0, 0.0, gross_gex=700.0),
                row(120.0, -30.0, 0.0),
                row(125.0, 1500.0, 0.0),
                row(130.0, 2.0, 0.0),
                *[row(strike, 0.0, 0.0) for strike in (97.5, 98.0, 98.5, 99.5, 100.0, 100.5)],
            ],
            "volume_gex_by_strike": {101.0: 5.0},
        }

    payload = AmethystDashboardApp(bars_root=tmp_path, grid_loader=grid).view(symbol="SPY")
    levels = payload["levels"]

    assert [(m["strike"], m["strength"]) for m in levels["magnets"]] == [(99.0, 1.0), (103.0, 0.5), (101.0, 0.25)]
    assert [h["strike"] for h in levels["volume_hotspots"]] == [101.0, 99.0, 103.0]
    assert levels["next_magnet_above"] == 101.0 and levels["next_magnet_below"] == 99.0
    assert levels["daily_gex_above"] == [115.0, 120.0, 102.0]
    assert levels["daily_gex_below"] == [80.0]
    by_strike = {r["strike"]: r for r in payload["rows"]}
    assert by_strike[102.0]["tags"] == []
    assert by_strike[101.0]["tags"] == ["magnet 25%", "volume #1"]
    assert by_strike[101.0]["volume_oi_ratio"] == 8.0
    assert by_strike[101.0]["volume_gex"] == 5.0


def test_extended_context_builds_premarket_and_prior_day_levels(tmp_path):
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")

    def bar(day, hh, mm, o, h, l, c):
        t = datetime(2026, 12, day, hh, mm, tzinfo=et).astimezone(timezone.utc)
        return {"t": t.isoformat().replace("+00:00", "Z"), "o": o, "h": h, "l": l, "c": c, "v": 100}

    rows = [
        bar(3, 9, 30, 100, 101, 99, 100), bar(3, 15, 59, 100, 104, 98, 103),  # prior session: H 104, L 98, C 103
        bar(3, 16, 30, 103, 105, 102, 104),                                     # after hours (not prior-day range)
        bar(4, 4, 0, 104, 106, 103, 105), bar(4, 8, 45, 105, 107, 95, 96),      # premarket: H 107, L 95
        bar(4, 9, 30, 96, 97, 94, 95),                                          # regular: not an extended bar
    ]

    def daily(day, h, l, c):
        return {"t": f"2026-{day}T05:00:00Z", "o": c, "h": h, "l": l, "c": c, "v": 1}

    # 15 prior sessions with a constant 2.0 true range, then 12-03 (official close 103.2) and a partial 12-04.
    days = [daily(f"11-{d:02d}", 101.0, 99.0, 100.0) for d in range(9, 27)][:15]
    days += [daily("12-03", 104.0, 98.0, 103.2), daily("12-04", 107.0, 94.0, 95.0)]

    class Client:
        def get_stock_bars(self, **kwargs):
            assert kwargs["feed"] == "sip"
            return {"bars": {"SPY": days if kwargs["timeframe"] == "1Day" else rows}}

    app = AmethystDashboardApp(bars_root=tmp_path)
    app._market_client = Client()
    early = app._load_extended_context("SPY", now=datetime(2026, 12, 4, 9, 40, tzinfo=et))
    late = app._load_extended_context("SPY", now=datetime(2026, 12, 4, 11, 0, tzinfo=et))

    lv = late["levels"]
    assert (lv["session"], lv["prior_session"]) == ("2026-12-04", "2026-12-03")
    assert (lv["premarket_high"], lv["premarket_low"], lv["premarket_complete"]) == (107, 95, True)
    assert (lv["prior_high"], lv["prior_low"], lv["prior_close"]) == (104, 98, 103.2)  # official daily close
    assert (lv["opening_range_high"], lv["opening_range_low"], lv["opening_range_complete"]) == (97, 94, True)
    assert lv["session_open"] == 96
    # True ranges: 13 x 2.0, then 12-03 vs prior close 100: max(104,100)-min(98,100) = 6 -> (13*2 + 6) / 14
    assert lv["atr14"] == pytest.approx((13 * 2.0 + 6.0) / 14)
    assert early["levels"]["opening_range_complete"] is False  # 09:40: the range is still forming
    assert early["levels"]["premarket_complete"] is False  # 09:30 is not yet 16 minutes old
    assert [b["session"] for b in late["bars"]] == ["post", "pre", "pre"]
    assert "function markConfluence" in _PAGE and "data-level-kind=round>" in _PAGE
    assert "etSeconds(Date.parse(t))" in _PAGE  # intraday axis in New York wall-clock time
    assert "intraday.extended_bars=prior.extended_bars" in _PAGE  # quote-only refreshes keep the candles
    assert "data-indicator=dayLines checked" in _PAGE and "syncDayLines(bars)" in _PAGE and "onRegular(" in _PAGE
