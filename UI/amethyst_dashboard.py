"""Amethyst options-location dashboard.

Read-only visual surface for daily and intraday price bars plus dealer-positioning levels.

Endpoints:
  GET /             -> Amethyst dashboard
  GET /api/state    -> lightweight status
  GET /api/view     -> bars + dealer levels for a symbol
  GET /api/intraday -> recent 1-minute bars + current sampled quote candle
"""
from __future__ import annotations

import json
import logging
import math
import threading
from collections import deque
from datetime import date, datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

from core.calendar.us_market_calendar import session_close_time
from UI.amethyst_flow import OptionTapeStore
from UI.amethyst_live_flow import LiveOptionFlow
from UI.amethyst_daily_flow import DailyFlowView
from UI.dealer_positioning_dashboard import DealerDashboardApp, _clean_expiration_scope
from UI.ui_chrome import CHART_LIB_SCRIPT, CHART_LIB_URL, NAV_HTML, THEME_LINK, serve_chart_lib, serve_theme_css

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[1]
BARS_1D = REPO / "Data" / "shared" / "bars" / "1d"
ET = ZoneInfo("America/New_York")
INTRADAY_HISTORY_TTL = 60.0
LIVE_QUOTE_TTL = 5.0
LIVE_QUOTE_MAX_AGE_SECONDS = 90.0
# Extended hours come from Alpaca's consolidated (SIP) feed, free once 15 minutes old. IEX, used for the
# regular-session candles, barely trades outside 09:30-16:00 (SPY: 227 extended bars in 20 sessions, none
# before 08:05, checked 2026-12-06), so it cannot draw premarket candles or a premarket high/low.
EXTENDED_DELAY = timedelta(minutes=16)
EXTENDED_LOOKBACK = timedelta(days=7)  # <= 5 sessions x 960 minutes stays under one 10,000-bar page
PRE_OPEN, RTH_OPEN, RTH_CLOSE, POST_CLOSE = 240, 570, 960, 1200  # minutes after midnight ET
OPENING_RANGE_END = 600  # 09:30-10:00, the Intraday Structure LevelPolicy default (30 minutes)
ATR_DAYS = 14
# Magnet and volume ranking look only this far either side of spot, so the result
# does not change with the strike-window setting (as long as the window covers it).
RANK_BAND_PCT = 0.03
RANK_BAND_MIN_STRIKES = 10  # widens the band on cheap names with sparse strikes
MAGNET_MIN_STRENGTH = 0.25
MAX_MAGNETS = 6
MAX_VOLUME_HOTSPOTS = 3
RECENT_VOLUME_SECONDS = 600.0  # "recent volume" compares against the oldest refresh this far back

GridLoader = Callable[[str, str, float], dict[str, Any]]


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, datetime):
        return obj.astimezone(timezone.utc).isoformat()
    if hasattr(obj, "item"):
        try:
            return _json_safe(obj.item())
        except Exception:
            pass
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass
    return str(obj)


def _clean_symbol(symbol: str) -> str:
    clean = "".join(ch for ch in str(symbol or "").upper().strip() if ch.isalnum() or ch in {".", "-"})
    if not clean:
        raise ValueError("symbol is required")
    return clean


def _clean_scope(scope: str | None) -> str:
    try:
        return _clean_expiration_scope(scope) or "daily_week"
    except ValueError:
        if str(scope).strip().lower().split(":")[0] == "custom":
            raise
        return "daily_week"


def _daily_price_levels(bars: list[dict[str, Any]], spot: float | None, *, now: datetime) -> list[dict[str, Any]]:
    """Trailing ranges and confirmed swings from completed daily sessions."""
    local = now.astimezone(ET)
    # Daily candles use the UTC calendar date as their session label, as in the chart.
    cutoff = local.date().isoformat()
    include_today = local.time() >= session_close_time(local.date())
    recent = [
        bar for bar in bars
        if bar["timestamp"][:10] < cutoff or (include_today and bar["timestamp"][:10] == cutoff)
    ][-60:]
    if not recent:
        return []
    anchor = spot if spot and math.isfinite(spot) and spot > 0 else recent[-1]["close"]
    levels = []
    swings = set()
    for lookback in (20, 60):
        if len(recent) >= lookback:
            window = recent[-lookback:]
            levels.extend([
                {"label": f"{lookback}D High", "price": max(bar["high"] for bar in window), "kind": "dailyRange"},
                {"label": f"{lookback}D Low", "price": min(bar["low"] for bar in window), "kind": "dailyRange"},
            ])
    # A swing needs two completed sessions on either side. Keep the first bar of a tied pivot.
    for i in range(2, len(recent) - 2):
        before, current, after = recent[i - 2 : i], recent[i], recent[i + 1 : i + 3]
        for field, extreme in (("high", max), ("low", min)):
            price = current[field]
            left = extreme(bar[field] for bar in before)
            right = extreme(bar[field] for bar in after)
            if price != left and price == extreme(price, left, right):
                swings.add(price)

    for kind, candidates in (
        ("support", sorted((p for p in swings if p < anchor), reverse=True)),
        ("resistance", sorted(p for p in swings if p > anchor)),
    ):
        rank = 0
        for price in candidates:
            if any(abs(price - level["price"]) <= 0.0025 * anchor for level in levels):
                continue
            rank += 1
            levels.append({"label": f"{kind.title()} {rank}", "price": price, "kind": kind})
            if rank == 3:
                break
    return levels


def _use_zero_gamma(grid: dict[str, Any]) -> dict[str, Any]:
    """Show the repriced zero-gamma price as the page's gamma flip, tag included."""
    flip = grid.get("zero_gamma")
    rows = [dict(row) for row in grid.get("rows") or []]
    for row in rows:
        row["tags"] = [tag for tag in row.get("tags") or [] if tag != "gamma flip"]
    if flip is not None and rows:
        nearest = min(rows, key=lambda row: abs(float(row["strike"]) - float(flip)))
        nearest["tags"].append("gamma flip")
    return {**grid, "rows": rows, "levels": {**(grid.get("levels") or {}), "gamma_flip": flip}}


def _rank_levels(grid: dict[str, Any]) -> dict[str, Any]:
    """Replace quantile magnets with strength-ranked ones and mark today's busiest strikes.

    Strength is size relative to the largest strike within ``RANK_BAND_PCT`` of spot:
    abs net GEX (open interest) for magnets, contracts traded today for hotspots.
    Display only; live modules keep ``compute_gamma_levels``.
    """
    levels = dict(grid.get("levels") or {})
    rows = [dict(row) for row in grid.get("rows") or []]
    spot = float(levels.get("spot") or 0.0)
    if spot <= 0.0 or not rows or "net_gex" not in rows[0]:
        return grid
    volume_gex = {float(k): float(v) for k, v in (grid.get("volume_gex_by_strike") or {}).items()}
    for row in rows:
        row["total_volume"] = float(row.get("call_volume") or 0.0) + float(row.get("put_volume") or 0.0)
        open_interest = float(row.get("call_oi") or 0.0) + float(row.get("put_oi") or 0.0)
        row["volume_oi_ratio"] = row["total_volume"] / open_interest if open_interest > 0.0 else None
        row["volume_gex"] = volume_gex.get(float(row["strike"]))
        row["tags"] = [tag for tag in row.get("tags") or [] if not tag.startswith("magnet")]
    distances = sorted(abs(float(row["strike"]) - spot) for row in rows)
    half_width = max(spot * RANK_BAND_PCT, distances[min(RANK_BAND_MIN_STRIKES, len(distances)) - 1])
    band = [row for row in rows if abs(float(row["strike"]) - spot) <= half_width]

    def ranked(size: Callable[[dict[str, Any]], float], limit: int, floor: float) -> list[tuple[dict, float]]:
        top = max((size(row) for row in band), default=0.0)
        if top <= 0.0:
            return []
        ordered = sorted(band, key=size, reverse=True)[:limit]
        return [(row, size(row) / top) for row in ordered if size(row) > 0.0 and size(row) / top >= floor]

    magnets = []
    for row, strength in ranked(lambda r: abs(float(r.get("net_gex") or 0.0)), MAX_MAGNETS, MAGNET_MIN_STRENGTH):
        magnets.append({"strike": float(row["strike"]), "strength": strength, "net_gex": row.get("net_gex")})
        row["magnet_strength"] = strength
        row["tags"].append(f"magnet {round(strength * 100)}%")
    hotspots = []
    for rank, (row, strength) in enumerate(ranked(lambda r: r["total_volume"], MAX_VOLUME_HOTSPOTS, 0.0), start=1):
        hotspots.append({
            "rank": rank, "strike": float(row["strike"]), "strength": strength,
            "volume": row["total_volume"], "call_volume": row.get("call_volume"),
            "put_volume": row.get("put_volume"),
        })
        row["tags"].append(f"volume #{rank}")
    strikes = [m["strike"] for m in magnets]
    levels.update(
        magnets=magnets,
        volume_hotspots=hotspots,
        nearest_magnet=min(strikes, key=lambda k: abs(k - spot), default=None),
        next_magnet_above=min((k for k in strikes if k > spot), default=None),
        next_magnet_below=max((k for k in strikes if k < spot), default=None),
    )
    marked = {*strikes, levels.get("put_wall"), levels.get("call_wall")}
    gross_gex = sorted(rows, key=lambda row: float(row.get("total_abs_gex") or 0.0), reverse=True)
    for side, direction in (("below", -1), ("above", 1)):
        levels[f"daily_gex_{side}"] = [
            float(row["strike"]) for row in gross_gex
            if (float(row["strike"]) - spot) * direction > 0 and row["strike"] not in marked
            and float(row.get("total_abs_gex") or 0.0) > 0.0
        ][:3]
    return {**grid, "levels": levels, "rows": rows}


class AmethystDashboardApp:
    def __init__(
        self,
        *,
        bars_root: Path = BARS_1D,
        grid_loader: GridLoader | None = None,
        live_flow: LiveOptionFlow | None = None,
        daily_flow: DailyFlowView | None = None,
    ) -> None:
        self.bars_root = Path(bars_root)
        self._grid_loader = grid_loader or self._load_grid_from_dealer
        self._last_view: dict[str, Any] | None = None
        self._last_views: dict[tuple[str, str], dict[str, Any]] = {}
        self._market_client = None
        self._intraday_lock = threading.Lock()
        self._intraday_cache: dict[str, dict[str, Any]] = {}
        self._volume_lock = threading.Lock()
        self._volume_history: dict[tuple, deque] = {}
        self._tape = OptionTapeStore(self._tape_client)
        self._live = live_flow or LiveOptionFlow(background=True)
        self._daily = daily_flow or DailyFlowView()

    def state(self) -> dict[str, Any]:
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "state": "ready",
            "bars_root": str(self.bars_root),
            "last_symbol": (self._last_view or {}).get("symbol"),
            "last_error": (self._last_view or {}).get("error"),
            "intraday_feed": "IEX",
            "intraday_timeframe": "1Min",
        }

    def view(
        self,
        *,
        symbol: str,
        days: int = 260,
        expiration_scope: str = "daily_week",
        window_pct: float = 0.50,
    ) -> dict[str, Any]:
        clean_symbol = _clean_symbol(symbol)
        scope = _clean_scope(expiration_scope)
        days = max(20, min(int(days), 520))
        window_pct = max(0.01, min(float(window_pct), 1.00))
        bars = self._load_daily_bars(clean_symbol, days=days)
        grid: dict[str, Any] = {"rows": [], "levels": {}, "error": None}
        try:
            grid = self._grid_loader(clean_symbol, scope, window_pct)
        except Exception as exc:
            grid = {"rows": [], "levels": {}, "error": str(exc)}
        if "zero_gamma" in grid:
            grid = _use_zero_gamma(grid)
        grid = _rank_levels(grid)
        grid = self._add_recent_volume((clean_symbol, scope, window_pct), grid)
        levels = grid.get("levels") or {}
        now = datetime.now(timezone.utc)
        payload = {
            "symbol": clean_symbol,
            "days": days,
            "expiration_scope": scope,
            "window_pct": window_pct,
            "bars": bars,
            "daily_price_levels": _daily_price_levels(bars, levels.get("spot"), now=now),
            "grid": grid,
            "levels": levels,
            "rows": grid.get("rows") or [],
            "error": grid.get("error"),
            "generated_at": now.isoformat(),
        }
        self._last_view = payload
        if not payload["error"]:
            self._last_views.pop((clean_symbol, scope), None)
            self._last_views[(clean_symbol, scope)] = payload
            while len(self._last_views) > 8:
                self._last_views.pop(next(iter(self._last_views)))
        return payload

    def _add_recent_volume(self, key: tuple, grid: dict[str, Any]) -> dict[str, Any]:
        """Contracts added per strike since an earlier chain load, up to ~10 minutes back.

        Differences of the chain's cumulative day volume, so it is as current as the chain,
        but only exists once this server has loaded the same view before.
        """
        rows = grid.get("rows") or []
        if grid.get("error") or not rows or "total_volume" not in rows[0]:
            return grid
        now_mono = monotonic()
        stamp = grid.get("fetched_at") or datetime.now(timezone.utc).isoformat()
        current = {float(row["strike"]): float(row["total_volume"]) for row in rows}
        day = datetime.now(ET).date()
        full_key = (*key, day, tuple(grid.get("expirations") or ()))
        with self._volume_lock:
            history = self._volume_history.pop(full_key, deque())
            self._volume_history[full_key] = history
            while len(self._volume_history) > 24:
                self._volume_history.pop(next(iter(self._volume_history)))
            while history and now_mono - history[0][0] > RECENT_VOLUME_SECONDS + 60.0:
                history.popleft()
            base = history[0] if history and now_mono - history[0][0] >= 30.0 else None
            if not history or now_mono - history[-1][0] >= 30.0:
                history.append((now_mono, stamp, current))
        if base is None:
            return grid
        for row in rows:
            before = base[2].get(float(row["strike"]))
            row["recent_volume"] = None if before is None else max(0.0, current[float(row["strike"])] - before)
        return {**grid, "recent_volume_since": base[1]}

    def _tape_client(self):
        from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

        return AlpacaOptionsClient(env_file=".env", timeout_sec=20)

    def daily_flow(self, params: dict[str, str]) -> dict[str, Any]:
        """Daily open-interest-confirmed flow for swing trading (see UI/amethyst_daily_flow.py)."""
        return self._daily.query(symbol=_clean_symbol(params.get("symbol") or "SPY"),
                                 scope="all" if params.get("flow_scope") == "all" else "symbol",
                                 sort=params.get("sort", "vol_z"))

    def live_flow(self, params: dict[str, str]) -> dict[str, Any]:
        """Real-time option events from the Schwab recorder (see UI/amethyst_live_flow.py)."""
        strike = params.get("strike")
        return self._live.query(
            symbol=_clean_symbol(params.get("symbol") or ""),
            scope="all" if params.get("flow_scope") == "all" else "symbol",
            minutes=max(0, int(params.get("minutes") or 0)),
            tier=params.get("tier", "all"),
            option_type=params.get("type", "all"),
            side=params.get("side", "all"),
            sort=params.get("sort", "time"),
            strike=float(strike) if strike else None,
            min_premium=float(params.get("min_premium") or 0),
        )

    def flow(self, params: dict[str, str]) -> dict[str, Any]:
        """Today's option prints for the loaded view's nearest expiry."""
        symbol = _clean_symbol(params.get("symbol") or "")
        view = (self._last_views or {}).get((symbol, _clean_scope(params.get("scope"))))
        if view is None:
            raise ValueError("load this symbol and scope before asking for its trades")
        expirations = view["grid"].get("expirations") or []
        spot = float(view["levels"].get("spot") or 0.0)
        if not expirations or spot <= 0.0:
            raise ValueError("the loaded chain has no expiration or spot")
        strike = params.get("strike")
        return self._tape.query(
            symbol=symbol,
            expiry=date.fromisoformat(str(expirations[0])[:10]),
            spot=spot,
            strikes=[float(row["strike"]) for row in view["rows"]],
            advance=params.get("advance", "true") != "false",
            minutes=max(0, int(params.get("minutes") or 0)),
            tier=params.get("tier", "all"),
            option_type=params.get("type", "all"),
            include_multi=params.get("multi", "true") != "false",
            sort=params.get("sort", "time"),
            strike=float(strike) if strike else None,
            min_premium=float(params.get("min_premium") or 0),
        )

    def intraday(self, *, symbol: str, include_bars: bool = True) -> dict[str, Any]:
        """Return cached IEX bars on request and a fresh quote-sampled candle."""
        clean_symbol = _clean_symbol(symbol)
        now = datetime.now(timezone.utc)
        now_mono = monotonic()
        with self._intraday_lock:
            entry = self._intraday_cache.setdefault(clean_symbol, {
                "bars": [],
                "bars_loaded_mono": 0.0,
                "bars_loaded_at": None,
                "bars_error": None,
                "quote": None,
                "quote_loaded_mono": 0.0,
                "quote_error": None,
                "forming_bar": None,
                "extended": None,
                "extended_error": None,
                "last_used_mono": now_mono,
            })
            entry["last_used_mono"] = now_mono
            if len(self._intraday_cache) > 8:
                oldest = min(
                    (key for key in self._intraday_cache if key != clean_symbol),
                    key=lambda key: self._intraday_cache[key]["last_used_mono"],
                    default=None,
                )
                if oldest is not None:
                    self._intraday_cache.pop(oldest, None)
            bars_ttl = INTRADAY_HISTORY_TTL if entry["bars"] else 20.0
            if include_bars and now_mono - entry["bars_loaded_mono"] >= bars_ttl:
                try:
                    entry["bars"] = self._load_intraday_bars(clean_symbol, now=now)
                    entry["bars_error"] = None
                except Exception as exc:
                    entry["bars_error"] = str(exc)
                    logger.warning("Amethyst intraday bars unavailable for %s: %s", clean_symbol, exc)
                try:
                    entry["extended"] = self._load_extended_context(clean_symbol, now=now, iex_bars=entry["bars"])
                    entry["extended_error"] = None
                except Exception as exc:  # the regular-session chart still works
                    entry["extended_error"] = str(exc)
                    logger.warning("Amethyst extended-hours bars unavailable for %s: %s", clean_symbol, exc)
                entry["bars_loaded_mono"] = monotonic()
                entry["bars_loaded_at"] = datetime.now(timezone.utc).isoformat()

            if now_mono - entry["quote_loaded_mono"] >= LIVE_QUOTE_TTL:
                try:
                    entry["quote"] = self._load_live_quote(clean_symbol)
                    entry["quote_error"] = None
                except Exception as exc:
                    entry["quote_error"] = str(exc)
                    logger.warning("Amethyst live quote unavailable for %s: %s", clean_symbol, exc)
                entry["quote_loaded_mono"] = monotonic()

            now = datetime.now(timezone.utc)
            quote = dict(entry["quote"]) if entry["quote"] else None
            if quote:
                quote_at = datetime.fromisoformat(str(quote["timestamp"]).replace("Z", "+00:00"))
                age = (now - quote_at.astimezone(timezone.utc)).total_seconds()
                local = quote_at.astimezone(ET)
                minute_of_day = local.hour * 60 + local.minute
                in_regular_session = local.weekday() < 5 and 570 <= minute_of_day <= 960
                quote["age_seconds"] = max(0.0, age)
                quote["fresh"] = -5.0 <= age <= LIVE_QUOTE_MAX_AGE_SECONDS and in_regular_session
            live_bar = None
            if quote and quote.get("fresh"):
                live_bar = self._update_forming_quote_bar(entry, quote)

            return {
                "symbol": clean_symbol,
                "feed": "IEX",
                "timeframe": "1Min",
                "bars": list(entry["bars"]) if include_bars else [],
                "extended_bars": list((entry["extended"] or {}).get("bars") or []) if include_bars else [],
                "session_levels": (entry["extended"] or {}).get("levels"),
                "extended_as_of": (entry["extended"] or {}).get("as_of"),
                "extended_error": entry["extended_error"],
                "bars_as_of": entry["bars_loaded_at"],
                "bars_error": entry["bars_error"],
                "live_quote": dict(quote) if quote else None,
                "live_bar": dict(live_bar) if live_bar else None,
                "quote_error": entry["quote_error"],
                "generated_at": now.isoformat(),
            }

    def _market_data_client(self):
        if self._market_client is None:
            from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

            self._market_client = AlpacaOptionsClient(env_file=".env", timeout_sec=5)
        return self._market_client

    def _load_intraday_bars(self, symbol: str, *, now: datetime) -> list[dict[str, Any]]:
        start = now - timedelta(days=30)
        end = now - timedelta(minutes=1)  # keep the forming minute separate from completed trade bars
        payload = self._market_data_client().get_stock_bars(
            symbols=symbol,
            timeframe="1Min",
            start=start.isoformat(),
            end=end.isoformat(),
            feed="iex",
            adjustment="raw",
            limit=10000,
            sort="asc",
        )
        raw = (payload or {}).get("bars") or {}
        rows = raw.get(symbol, []) if isinstance(raw, dict) else raw
        out: list[dict[str, Any]] = []
        for row in rows or []:
            stamp = row.get("t", row.get("timestamp"))
            if stamp is None:
                continue
            ts = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts = ts.astimezone(timezone.utc)
            local = ts.astimezone(ET)
            minute_of_day = local.hour * 60 + local.minute
            if local.weekday() >= 5 or not (570 <= minute_of_day < 960):  # 16:00 onward is after hours (SIP)
                continue
            values = {
                "open": row.get("o", row.get("open")),
                "high": row.get("h", row.get("high")),
                "low": row.get("l", row.get("low")),
                "close": row.get("c", row.get("close")),
            }
            if any(value is None for value in values.values()):
                continue
            try:
                clean = {name: float(value) for name, value in values.items()}
                raw_volume = row.get("v", row.get("volume"))
                volume = float(raw_volume) if raw_volume is not None else None
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(clean[name]) for name in ("open", "high", "low", "close")):
                continue
            if clean["high"] < max(clean["open"], clean["close"]) or clean["low"] > min(clean["open"], clean["close"]):
                continue
            if volume is not None and not math.isfinite(volume):
                volume = None
            out.append({"timestamp": ts.isoformat(), **clean, "volume": volume})
        out.sort(key=lambda bar: bar["timestamp"])
        return out[-10000:]

    def _load_extended_context(self, symbol: str, *, now: datetime,
                               iex_bars: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """SIP 1-minute bars for the last few sessions: extended-hours candles, premarket and prior-day levels.

        Also the 09:30-10:00 opening range (SIP bars, topped up with the newer IEX minutes the SIP delay
        has not released yet; complete from 10:00) and ATR14 from SIP daily bars (mean true range of the
        14 sessions before the current one), which sets the confluence tolerance on the page.

        Premarket is 04:00-09:30 ET of the current session (today once 04:00 has passed on a trading day,
        otherwise the last trading day); it is complete only once 09:30 is older than the feed delay.
        Prior day is the previous session's SIP daily bar (its close includes the 16:00 closing auction,
        which the last one-minute bar misses: SPY 2026-12-03 739.20 vs 739.06), falling back to its
        09:30-16:00 one-minute bars if the daily bar is missing.
        """
        from core.calendar.us_market_calendar import is_trading_day, prev_trading_day

        end = now - EXTENDED_DELAY
        payload = self._market_data_client().get_stock_bars(
            symbols=symbol, timeframe="1Min", start=(now - EXTENDED_LOOKBACK).isoformat(), end=end.isoformat(),
            feed="sip", adjustment="raw", limit=10000, sort="asc",
        )
        raw = (payload or {}).get("bars") or {}
        rows = raw.get(symbol, []) if isinstance(raw, dict) else raw
        bars: list[tuple[datetime, int, dict[str, float]]] = []
        for row in rows or []:
            stamp = row.get("t", row.get("timestamp"))
            values = [row.get(k, row.get(n)) for k, n in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))]
            if stamp is None or any(v is None for v in values):
                continue
            ts = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone(timezone.utc)
            local = ts.astimezone(ET)
            if not is_trading_day(local.date()):
                continue
            minute = local.hour * 60 + local.minute
            if PRE_OPEN <= minute < POST_CLOSE:
                o, h, l, c = (float(v) for v in values)
                bars.append((ts, minute, {"open": o, "high": h, "low": l, "close": c,
                                          "volume": float(row.get("v", row.get("volume")) or 0.0)}))
        now_et = now.astimezone(ET)
        session = now_et.date() if is_trading_day(now_et.date()) and now_et.hour * 60 + now_et.minute >= PRE_OPEN \
            else prev_trading_day(now_et.date())
        prior = prev_trading_day(session)
        pre = [b for t, m, b in bars if t.astimezone(ET).date() == session and m < RTH_OPEN]
        rth_prior = [b for t, m, b in bars if t.astimezone(ET).date() == prior and RTH_OPEN <= m < RTH_CLOSE]
        open_at = datetime.combine(session, datetime.min.time(), tzinfo=ET) + timedelta(minutes=RTH_OPEN)
        opening = [b for t, m, b in bars if t.astimezone(ET).date() == session and RTH_OPEN <= m < OPENING_RANGE_END]
        for row in iex_bars or []:
            local = datetime.fromisoformat(str(row["timestamp"])).astimezone(ET)
            if local.date() == session and RTH_OPEN <= local.hour * 60 + local.minute < OPENING_RANGE_END:
                opening.append(row)
        session_open = next((b["open"] for t, m, b in bars if t.astimezone(ET).date() == session and m >= RTH_OPEN), None)
        levels = {
            "session": session.isoformat(), "prior_session": prior.isoformat(),
            "premarket_high": max(b["high"] for b in pre) if pre else None,
            "premarket_low": min(b["low"] for b in pre) if pre else None,
            "premarket_complete": end >= open_at, "premarket_bars": len(pre),
            "prior_high": max(b["high"] for b in rth_prior) if rth_prior else None,
            "prior_low": min(b["low"] for b in rth_prior) if rth_prior else None,
            "prior_close": rth_prior[-1]["close"] if rth_prior else None,
            "opening_range_high": max(float(b["high"]) for b in opening) if opening else None,
            "opening_range_low": min(float(b["low"]) for b in opening) if opening else None,
            "opening_range_complete": now_et >= open_at + timedelta(minutes=OPENING_RANGE_END - RTH_OPEN),
            "session_open": session_open,
        }
        daily = self._daily_context(symbol, session=session, prior=prior, now=now)
        levels["atr14"] = daily.get("atr14")
        for key in ("prior_high", "prior_low", "prior_close"):
            if daily.get(key) is not None:
                levels[key] = daily[key]
        extended = [{"timestamp": t.isoformat(), **b, "ext": True, "session": "pre" if m < RTH_OPEN else "post"}
                    for t, m, b in bars if m < RTH_OPEN or m >= RTH_CLOSE]
        return {"bars": extended, "levels": levels, "as_of": end.isoformat()}

    def _daily_context(self, symbol: str, *, session, prior, now: datetime) -> dict[str, float | None]:
        """ATR14 (mean true range of the 14 sessions before ``session``) and the prior session's daily bar."""
        payload = self._market_data_client().get_stock_bars(
            symbols=symbol, timeframe="1Day", start=(now - timedelta(days=40)).isoformat(),
            end=(now - EXTENDED_DELAY).isoformat(), feed="sip", adjustment="raw", limit=100, sort="asc",
        )
        raw = (payload or {}).get("bars") or {}
        rows = raw.get(symbol, []) if isinstance(raw, dict) else raw
        days, out = [], {}
        for row in rows or []:
            day = datetime.fromisoformat(str(row["t"]).replace("Z", "+00:00")).astimezone(ET).date()
            if day < session:
                days.append((float(row["h"]), float(row["l"]), float(row["c"])))
            if day == prior:
                out.update(prior_high=float(row["h"]), prior_low=float(row["l"]), prior_close=float(row["c"]))
        if len(days) >= ATR_DAYS + 1:
            ranges = [max(h, prev_c) - min(l, prev_c) for (h, l, _), (_, _, prev_c) in zip(days[1:], days[:-1])]
            out["atr14"] = sum(ranges[-ATR_DAYS:]) / ATR_DAYS
        return out

    def _load_live_quote(self, symbol: str, *, now: datetime | None = None) -> dict[str, Any]:
        payload = self._market_data_client().get_stock_quotes(symbols=symbol, feed="iex")
        quotes = (payload or {}).get("quotes") or {}
        raw = quotes.get(symbol) if isinstance(quotes, dict) else None
        if not isinstance(raw, dict):
            raise ValueError("No IEX quote returned")
        stamp = raw.get("t", raw.get("timestamp"))
        bid = raw.get("bp", raw.get("bid_price"))
        ask = raw.get("ap", raw.get("ask_price"))
        if stamp is None or bid is None or ask is None:
            raise ValueError("IEX quote is missing its timestamp or two-sided prices")
        quote_at = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if quote_at.tzinfo is None:
            quote_at = quote_at.replace(tzinfo=timezone.utc)
        quote_at = quote_at.astimezone(timezone.utc)
        bid, ask = float(bid), float(ask)
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask >= bid):
            raise ValueError("IEX quote is crossed or has invalid prices")
        age = ((now or datetime.now(timezone.utc)) - quote_at).total_seconds()
        local = quote_at.astimezone(ET)
        minute_of_day = local.hour * 60 + local.minute
        in_regular_session = local.weekday() < 5 and 570 <= minute_of_day <= 960
        return {
            "timestamp": quote_at.isoformat(),
            "bid": bid,
            "ask": ask,
            "price": (bid + ask) / 2.0,
            "age_seconds": max(0.0, age),
            "fresh": -5.0 <= age <= LIVE_QUOTE_MAX_AGE_SECONDS and in_regular_session,
        }

    @staticmethod
    def _update_forming_quote_bar(entry: dict[str, Any], quote: dict[str, Any]) -> dict[str, Any]:
        quote_at = datetime.fromisoformat(str(quote["timestamp"]).replace("Z", "+00:00"))
        minute = quote_at.replace(second=0, microsecond=0)
        price = float(quote["price"])
        current = entry.get("forming_bar")
        if not current or current.get("timestamp") != minute.isoformat():
            current = {
                "timestamp": minute.isoformat(),
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": None,
                "forming": True,
                "source": "sampled IEX quote midpoint",
                "first_sample_at": quote["timestamp"],
            }
            entry["forming_bar"] = current
        else:
            current["high"] = max(float(current["high"]), price)
            current["low"] = min(float(current["low"]), price)
            current["close"] = price
            current["last_sample_at"] = quote["timestamp"]
        return current

    def _load_daily_bars(self, symbol: str, *, days: int) -> list[dict[str, Any]]:
        import pandas as pd

        path = self.bars_root / f"{symbol}.parquet"
        if not path.exists():
            return []
        df = pd.read_parquet(path)
        if "timestamp" not in df.columns:
            df = df.reset_index().rename(columns={"index": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
        df = df.drop_duplicates("timestamp").sort_values("timestamp").tail(days)
        keep = ["timestamp", "open", "high", "low", "close", "volume"]
        out = []
        for row in df[[c for c in keep if c in df.columns]].to_dict(orient="records"):
            out.append(
                {
                    "timestamp": row["timestamp"].isoformat(),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row.get("volume") or 0.0),
                }
            )
        return out

    def _load_grid_from_dealer(self, symbol: str, expiration_scope: str, window_pct: float) -> dict[str, Any]:
        return DealerDashboardApp().chain_grid(
            symbol=symbol,
            strike_window_pct=window_pct,
            expiration_scope=expiration_scope,
        )


_PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>Amethyst</title>
__THEME_LINK__
__CHARTLIB__
<style>
:root{
  --am-bg:#06070d; --am-panel:#0b0f18; --am-panel2:#111827;
  --am-line:#1d2330; --am-text:#edf2ff; --am-muted:#768095;
  --am-purple:#a855f7; --am-mag:#f7c843; --am-red:#ff3d54; --am-green:#31d17c;
  --am-pink:#ff4fbf; --am-blue:#6ee7ff;
}
body{background:radial-gradient(circle at 58% 42%,rgba(88,28,135,.18),transparent 28%),
  linear-gradient(180deg,#070911,#05060a);color:var(--am-text);overflow:auto}
.shell{display:grid;grid-template-columns:170px minmax(580px,1fr) 470px;height:calc(100vh - 36px);min-height:720px}
.rail{background:#0a0f18;border-right:1px solid #171d29;padding:18px 14px;overflow:hidden}
.rail .brand{display:flex;align-items:center;gap:9px;font-weight:800;letter-spacing:3px;font-size:14px}
.gem{width:24px;height:24px;border-radius:8px;background:linear-gradient(135deg,#2e1065,#a855f7 48%,#f0abfc);
  box-shadow:0 0 22px rgba(168,85,247,.45);transform:rotate(45deg)}
.rail small{display:block;color:#596273;margin:2px 0 28px 34px;letter-spacing:2px;text-transform:uppercase}
.navsec{color:#596273;font-size:10px;letter-spacing:2px;text-transform:uppercase;margin:18px 8px 9px}
.railitem{display:flex;align-items:center;gap:10px;color:#6f788b;padding:10px 11px;border-radius:7px;font-weight:700}
.railitem.active{color:#fff;background:linear-gradient(90deg,rgba(168,85,247,.82),rgba(244,63,94,.46));box-shadow:0 0 22px rgba(168,85,247,.18)}
.main{display:grid;grid-template-rows:auto auto 1fr;background:#070911;min-width:0;min-height:0}
.top{display:flex;align-items:center;gap:10px;padding:8px 14px;border-bottom:1px solid #141a25;background:#0b0f18;flex-wrap:wrap}
input,button,select{background:#101722;color:#e5ecff;border:1px solid #1d2635;border-radius:7px;padding:8px 10px;font:inherit}
button{font-weight:800;cursor:pointer}button.primary{background:linear-gradient(90deg,#7c3aed,#db2777);border:0}
.tickerbox{display:flex;align-items:center;gap:8px;background:#0d131d;border:1px solid #1a2230;border-radius:8px;padding:7px 11px}
.quote{font-weight:900;background:#0f1621;border:1px solid #1d2635;border-radius:8px;padding:7px 13px;min-width:154px}.quote-source{display:block;color:#7f8ba1;font-size:9px;font-weight:800;letter-spacing:.7px;margin-top:3px;text-transform:uppercase}
.quote .chg{font-size:12px;margin-left:8px}.pos{color:var(--am-purple)}.neg{color:var(--am-red)}
.toolbar{margin-left:auto;display:flex;gap:8px;align-items:center}.chip{padding:7px 12px;background:#111827;border:1px solid #1d2635;border-radius:8px;color:#8791a5;font-weight:800}.chip.hot{color:#fff;background:#4c1d95;box-shadow:0 0 16px rgba(168,85,247,.25)}
.scopebar{display:flex;gap:6px;align-items:center;flex-wrap:wrap}.scope-chip{padding:7px 10px;background:#0d131d;border:1px solid #1d2635;border-radius:7px;color:#8190aa;font-weight:900;font-size:12px}.scope-chip.hot{color:#fff;background:linear-gradient(90deg,#5b21b6,#9d174d);box-shadow:0 0 14px rgba(168,85,247,.20)}
.expiry-range{position:relative}.expiry-range summary{cursor:pointer;list-style:none;white-space:nowrap}.expiry-range summary::-webkit-details-marker{display:none}
.expiry-range summary:after{content:' ▾'}.expiry-range[open] summary:after{content:' ▴'}
.expiry-range form{position:absolute;top:calc(100% + 5px);right:0;z-index:20;display:grid;gap:9px;padding:11px;background:#111827;border:1px solid #29364c;border-radius:8px;box-shadow:0 8px 24px #0008;color:#c5d1e5;font-size:12px;white-space:nowrap}
.expiry-inputs{display:flex;gap:8px;align-items:end}.expiry-inputs label{display:grid;gap:4px}.expiry-inputs input{width:76px}.expiry-range small{color:#9caac0}
.timeframes{display:flex;gap:4px;align-items:center;padding:3px;background:#080c14;border:1px solid #1b2432;border-radius:8px}.tf-chip{padding:6px 9px;background:transparent;border:0;border-radius:5px;color:#8290a7;font-size:11px;font-weight:900}.tf-chip.hot{background:#4c1d95;color:#fff;box-shadow:0 0 12px rgba(168,85,247,.25)}
.insightbar{display:grid;gap:8px;border-bottom:1px solid #141a25;background:#080c14;padding:10px 18px;color:#b8c4da;font-size:12px;line-height:1.4}.insight-hero{display:flex;align-items:center;gap:12px;min-height:31px;background:linear-gradient(90deg,rgba(247,200,67,.11),rgba(13,19,29,.64));border:1px solid rgba(247,200,67,.24);border-radius:7px;padding:6px 11px}.insight-hero.over{background:linear-gradient(90deg,rgba(168,85,247,.12),rgba(13,19,29,.64));border-color:rgba(168,85,247,.28)}.insight-hero.at{background:linear-gradient(90deg,rgba(110,231,255,.10),rgba(13,19,29,.64));border-color:rgba(110,231,255,.25)}.insight-state{color:#ffd866;font-size:12px;font-weight:1000;letter-spacing:.7px;white-space:nowrap}.insight-hero.over .insight-state{color:#d8b4fe}.insight-hero.at .insight-state{color:#6ee7ff}.insight-copy{color:#e5ecff;font-size:13px;font-weight:700}.insight-grid{display:grid;grid-template-columns:1fr 1fr 1.2fr;gap:7px}.insight-box{min-width:0;background:#0c121c;border:1px solid #1a2230;border-radius:6px;padding:6px 9px}.insight-box .k{display:block;color:#728099;font-size:9px;font-weight:900;letter-spacing:.9px;text-transform:uppercase;margin-bottom:3px}.insight-box .v{display:block;color:#d7e1f5;font-size:11px;font-weight:700;white-space:normal}.insight-foot{color:#78859a;font-size:10px;line-height:1.35}.insightbar strong{color:#fff}.insightbar .warn{color:#ffd866}.insightbar .scope{color:#d8b4fe;font-weight:800}
.stage{position:relative;padding:14px 18px 18px;min-width:0;min-height:0}
.chart-wrap{position:relative;height:100%;border-left:1px solid #111827;border-right:1px solid #111827}
#chart{width:100%;height:100%;display:block;background:#070911}
.chart-empty{position:absolute;left:30px;top:64px;color:#626d81;font:14px sans-serif;pointer-events:none;z-index:4}
.watermark{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none;opacity:.08;font-size:min(12vw,160px);font-weight:900;letter-spacing:14px;color:#c084fc;filter:blur(.2px)}
.legend{position:absolute;top:14px;right:24px;display:flex;gap:13px;color:#788398;font-size:12px;font-weight:800}
.chart-tools{position:absolute;left:16px;top:14px;display:flex;gap:8px;align-items:center;z-index:5}.mini{padding:5px 8px;border-radius:6px;background:#111827;border:1px solid #222b3b;color:#aeb8cc;font-size:11px;font-weight:900}.mini.live{color:#6ee7ff;border-color:rgba(110,231,255,.35)}
.indicator-menu{position:relative}.indicator-menu>summary{cursor:pointer;list-style:none;user-select:none}.indicator-menu>summary::-webkit-details-marker{display:none}.indicator-menu>summary:after{content:' ▾';color:#6ee7ff}.indicator-menu[open]>summary:after{content:' ▴'}
.indicator-panel{position:absolute;top:calc(100% + 8px);left:0;width:min(360px,calc(100vw - 40px));max-height:68vh;overflow:auto;padding:14px;background:rgba(11,15,24,.98);border:1px solid #354056;border-radius:10px;box-shadow:0 16px 42px #000b;display:grid;gap:10px;z-index:20;color:#dbe4f6;font-size:14px}
.indicator-menu>summary{font-size:13px;padding:7px 10px}
.level-guide,.level-menu{position:static;white-space:nowrap}.level-guide .indicator-panel,.level-menu .indicator-panel{width:min(400px,calc(100vw - 72px));white-space:normal;line-height:1.45}
.level-guide dl{margin:0}.level-guide dt{font-weight:800;color:#e5ecff}.level-guide dd{margin:3px 0 12px;color:#b8c4da}.level-guide dd:last-child{margin-bottom:0}.level-guide p{margin:6px 0 0}
.level-actions{display:flex;gap:6px}.level-categories{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 8px}.level-categories [hidden]{display:none}
.level-lines{border-top:1px solid #1d2635;padding-top:8px}.level-lines summary{cursor:pointer;font-size:13px}.level-lines .indicator-option small{font-variant-numeric:tabular-nums}
.indicator-panel h4{margin:2px 0;color:#aeb8cc;font:800 12px ui-monospace,monospace;letter-spacing:1px;text-transform:uppercase}
.indicator-option{display:flex;align-items:center;gap:8px;min-height:32px;cursor:pointer;font-size:14px}.indicator-option input{accent-color:#a855f7;width:16px;height:16px;margin:0;padding:0;border:0;border-radius:3px;background:transparent}.indicator-option small{margin-left:auto;color:#9aa6bb;font-size:12px}.ma-controls{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px}.ma-type{display:flex;align-items:center;gap:8px;color:#aeb8cc;font-size:13px}.ma-type select{margin-left:auto;padding:5px 8px}.indicator-note{margin:0;color:#a4aec1;font-size:12px;line-height:1.5}.indicator-separator{height:1px;background:#1d2635}
.series-legend{position:absolute;top:48px;left:16px;right:112px;display:flex;flex-wrap:wrap;gap:6px 12px;z-index:3;pointer-events:none;color:#b8c4da;font-size:12px;font-weight:800}.series-legend:empty{display:none}.series-legend span{display:inline-flex;align-items:center;gap:5px}.series-legend i{display:inline-block;width:13px;height:3px;border-radius:2px}
.readout{position:absolute;left:16px;bottom:14px;background:rgba(13,19,29,.86);border:1px solid #232d3e;border-radius:6px;color:#dbeafe;padding:5px 8px;font:700 11px ui-monospace,monospace;pointer-events:none;min-width:96px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;box-shadow:0 0 10px currentColor}
.side{background:#080b12;border-left:1px solid #171d29;display:grid;grid-template-rows:auto auto minmax(0,1fr);min-width:0;min-height:0}
.side-head{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid #171d29}
.panel{border-bottom:1px solid #171d29;padding:12px 14px;min-width:0}
.level-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
.tile{background:#0d131d;border:1px solid #1b2432;border-radius:7px;padding:6px 8px;min-width:0}
.tile .k{color:#748096;font-size:10px;text-transform:uppercase;letter-spacing:1px}.tile .v{font-size:18px;font-weight:900;margin-top:4px}.tile .s{color:#657086;font-size:11px}
.matrix{overflow-y:auto;overflow-x:hidden;padding:0}.matrix table{border-collapse:collapse;width:100%;table-layout:fixed;font-variant-numeric:tabular-nums;font-size:12px}
.matrix th{position:sticky;top:0;background:#0d131d;color:#687489;text-align:right;padding:8px 6px;border-bottom:1px solid #1a2230;z-index:1;white-space:nowrap}
.matrix td{text-align:right;padding:7px 6px;border-bottom:1px solid #111827;color:#c9d3e8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.matrix th:first-child,.matrix td:first-child{text-align:left;position:sticky;left:0;background:#090d14;z-index:2;width:58px}.matrix th:first-child{z-index:3}
.matrix th:nth-child(2),.matrix td:nth-child(2){text-align:center;width:96px;white-space:normal;overflow:visible}
.matrix .spot-row td{box-shadow:inset 0 1px 0 rgba(255,255,255,.45),inset 0 -1px 0 rgba(255,255,255,.45);background:rgba(255,255,255,.06)}
.matrix .spot-row td:first-child::after{content:' SPOT';display:inline-block;margin-left:6px;padding:1px 5px;border-radius:7px;background:#f3f4f6;color:#111827;font-size:9px;font-weight:900}
.matrix .above-spot td:first-child{color:#d8b4fe}.matrix .below-spot td:first-child{color:#ff7384}
.tag{display:block;width:max-content;max-width:96px;margin:2px auto;border-radius:8px;padding:2px 6px;font-size:9px;font-weight:900;text-transform:uppercase;letter-spacing:.5px;line-height:1.15;overflow:hidden;text-overflow:ellipsis}
.t-floor{background:rgba(49,209,124,.18);color:#7bf7ad}.t-ceiling{background:rgba(255,61,84,.18);color:#ff7384}
.t-magnet{background:rgba(247,200,67,.20);color:#ffd866}.t-volume{background:rgba(255,159,28,.24);color:#ffb454}.volbar{display:block;height:4px;margin-top:3px;margin-left:auto;background:#ff9f1c;border-radius:2px}.t-vega{background:rgba(168,85,247,.22);color:#d8b4fe}.t-flip{background:rgba(255,255,255,.13);color:#fff}
tr.floor td{background:rgba(49,209,124,.10)}tr.ceiling td{background:rgba(255,61,84,.10)}tr.magnet td{background:rgba(247,200,67,.10)}tr.vega td{background:rgba(168,85,247,.12)}
.matrix tr.heat td{border-bottom-color:rgba(255,255,255,.08)}
.status{color:#778297;font-size:12px;min-width:220px}.err{color:#ff7384}
@media(min-width:1101px){.shell.tape-open{grid-template-columns:minmax(440px,1fr) 450px 510px}.shell.tape-open .rail{display:none}}
.tape{display:none;background:#080b12;border-left:1px solid #171d29;grid-template-rows:auto auto auto auto minmax(0,1fr);min-width:0;min-height:0}.shell.tape-open .tape{display:grid}
.tape-controls{display:flex;flex-wrap:wrap;gap:6px;padding:8px 10px;border-bottom:1px solid #171d29;font-size:11px}.tape-controls select,.tape-controls button{padding:5px 6px;font-size:11px}.tape-controls label{display:flex;align-items:center;gap:4px;color:#aeb8cc}.tape-controls input{width:auto;padding:0}.tape-controls [hidden]{display:none}
.tape-summary{padding:8px 10px;border-bottom:1px solid #171d29;color:#b8c4da;font-size:11px;line-height:1.6}.tape-note{padding:6px 10px;border-bottom:1px solid #171d29;color:#78859a;font-size:10px;line-height:1.4}
.splitbar{display:flex;height:6px;border-radius:3px;overflow:hidden;background:#1d2330;margin:3px 0}.splitbar i{background:#a855f7}.splitbar b{background:#ff3d54}
.tape-table{overflow:auto;min-height:0}.tape-table table{border-collapse:collapse;width:100%;font-size:11px;font-variant-numeric:tabular-nums}.tape-table th{position:sticky;top:0;background:#0d131d;color:#687489;text-align:right;padding:6px 5px;cursor:pointer}.tape-table td{text-align:right;padding:4px 4px;border-bottom:1px solid #111827;white-space:nowrap}.tape-table tr.top5 td{background:rgba(255,159,28,.14)}.tape-table tr.top1 td{background:rgba(255,159,28,.38);color:#fff;font-weight:800}.tape-table .C{color:#d8b4fe}.tape-table .P{color:#ff7384}.tape-table td.k{cursor:pointer;text-decoration:underline dotted}
@media(max-width:1100px){.shell{grid-template-columns:1fr;height:auto}.rail{display:none}.side{min-height:620px}.main{min-height:720px}.toolbar{margin-left:0}.stage{height:640px}.insight-grid{grid-template-columns:1fr 1fr}.insight-foot{grid-column:1/-1}}
</style></head><body>
__NAV_HTML__
<div class=shell>
  <aside class=rail>
    <div class=brand><span class=gem></span><span>AMETHYST</span></div><small>night vision</small>
    <div class=navsec>Workspace</div>
    <div class="railitem active">Strike Matrix</div>
  </aside>
  <section class=main>
    <div class=top>
      <div class=tickerbox><span style="color:#5f6a7f;font-weight:900">Search</span><input id=symbol value=SPY maxlength=12></div>
      <div class=quote><span><span id=qSym>SPY</span> <span id=qPx>-</span><span id=qChg class=chg></span></span><small id=qSource class=quote-source>waiting for market data</small></div>
      <button class=primary id=load>Load</button>
      <div class=timeframes aria-label="Chart timeframe">
        <button class="tf-chip hot" data-tf=1m>1m</button><button class=tf-chip data-tf=5m>5m</button>
        <button class=tf-chip data-tf=15m>15m</button><button class=tf-chip data-tf=1d>Daily</button>
      </div>
      <input id=days type=number min=30 max=520 value=260 title="Daily bar lookback (260 gives the 200-day average enough warmup)">
      <input id=window type=number min=.01 max=1 step=.01 value=.50 title="Strike window pct">
      <div class=scopebar>
        <button class="scope-chip hot" data-scope=daily_week>Through Week</button>
        <button class=scope-chip data-scope=through_month>Through Month</button>
        <button class=scope-chip data-scope=two_months>2 Months</button>
        <details class=expiry-range id=expiryRange>
          <summary class=scope-chip id=customScope>Custom Range</summary>
          <form id=expiryForm>
            <span>Calendar days to expiration</span>
            <div class=expiry-inputs>
              <label>Min DTE<input id=minDte type=number min=0 max=9999 step=1 value=31 required></label>
              <label>Max DTE<input id=maxDte type=number min=0 max=9999 step=1 value=89 required></label>
              <button class=primary type=submit>Apply</button>
            </div>
            <small>Both bounds are included.</small>
          </form>
        </details>
      </div>
      <div class=toolbar>
        <button class="chip hot" data-mode=gex>GEX</button>
        <button class=chip data-mode=vex>VEX</button>
        <button class=chip data-mode=matrix>Matrix</button>
        <button class=chip data-mode=volume title="Today's option volume beside open interest. Levels are computed from open interest, not volume.">Volume</button>
        <button class=chip id=tapeToggle title="Options flow: live Schwab stream, or the full 15-minute-delayed tape">Flow</button>
      </div>
    </div>
    <div id=insight class=insightbar><div class=insight-hero><span class=insight-state>LOAD A SYMBOL</span><span class=insight-copy>Price and dealer levels will appear here.</span></div></div>
    <div class=stage>
      <div class=chart-wrap><div id=chart></div><div id=chartEmpty class=chart-empty hidden></div><div class=watermark>AMETHYST</div>
      <div class=chart-tools><button class=mini id=resetView>Reset</button><span id=chartFresh class="mini live">1m • IEX</span>
        <details class=indicator-menu id=indicatorMenu name=chart-tools><summary class=mini>Indicators <span id=indicatorCount>0 active</span></summary>
          <div class=indicator-panel>
            <div id=sessionIndicators>
            <h4>Sessions</h4>
            <label class=indicator-option><input type=checkbox data-indicator=dayLines checked> Day lines <small>new day · 09:30 open</small></label>
            <label class=indicator-option><input type=checkbox data-indicator=ext checked> Extended hours <small>SIP · 16 min delayed</small></label>
            <label class=indicator-option><input type=checkbox data-indicator=confluence checked> Confluence ◆ <small>chart level ≈ options level</small></label>
            <div class=indicator-separator></div>
            </div>
            <h4>Price overlays</h4>
            <label class=indicator-option><input type=checkbox data-indicator=vwap> Session VWAP <small>IEX trade volume</small></label>
            <div class=ma-type><span>Moving average type</span><select id=maType><option value=SMA>SMA</option><option value=EMA>EMA</option></select></div>
            <div class=ma-controls>
              <label class=indicator-option><input type=checkbox data-ma=20> 20 MA</label>
              <label class=indicator-option><input type=checkbox data-ma=50> 50 MA</label>
              <label class=indicator-option><input type=checkbox data-ma=100> 100 MA</label>
              <label class=indicator-option><input type=checkbox data-ma=200> 200 MA</label>
            </div>
            <div class=indicator-separator></div><h4>Lower panels · same time axis</h4>
            <label class=indicator-option><input type=checkbox data-indicator=rsi> RSI <small>14 period</small></label>
            <label class=indicator-option><input type=checkbox data-indicator=macd> MACD <small>12 / 26 / 9</small></label>
            <p class=indicator-note id=indicatorNote>Indicators use available candles as returned by Alpaca IEX. Missing trade bars are not filled; quote-sampled candles have no volume. Session VWAP resets each ET trading day and is intraday only.</p>
          </div>
        </details>
        <details class="indicator-menu level-menu" id=levelMenu name=chart-tools>
          <summary class=mini>Levels</summary>
          <div class=indicator-panel>
            <div class=level-actions><button class=mini id=showLevels type=button>Show all</button><button class=mini id=hideLevels type=button>Hide all</button></div>
            <div class=level-categories>
              <label class=indicator-option><input type=checkbox data-level-kind=floor checked> Floor</label>
              <label class=indicator-option><input type=checkbox data-level-kind=ceiling checked> Ceiling</label>
              <label class=indicator-option><input type=checkbox data-level-kind=magnet checked> Magnets</label>
              <label class=indicator-option><input type=checkbox data-level-kind=flip checked> Gamma flip</label>
              <label class=indicator-option><input type=checkbox data-level-kind=vega checked> Vega wall</label>
              <label class=indicator-option><input type=checkbox data-level-kind=volume checked> Volume hotspots</label>
              <label class=indicator-option><input type=checkbox data-level-kind=dailyGex checked> Gross GEX</label>
              <label class=indicator-option><input type=checkbox data-level-kind=dailyRange checked> 20D / 60D highs and lows</label>
              <label class=indicator-option><input type=checkbox data-level-kind=support checked> Support</label>
              <label class=indicator-option><input type=checkbox data-level-kind=resistance checked> Resistance</label>
              <label class=indicator-option><input type=checkbox data-level-kind=session checked> Session levels</label>
              <label class=indicator-option><input type=checkbox data-level-kind=round> Round numbers</label>
            </div>
            <details class=level-lines><summary>Individual levels</summary><div id=individualLevels></div></details>
          </div>
        </details>
        <details class="indicator-menu level-guide" id=levelGuide name=chart-tools hidden>
          <summary class=mini>Level guide</summary>
          <div class=indicator-panel>
            <dl>
              <dt>Support and Resistance</dt>
              <dd>Amethyst looks back up to 60 completed daily candles for swing highs and lows. Each swing is a local high or low confirmed by two completed candles on either side. The chart labels up to three distinct swings below the chain price as support and up to three above it as resistance. Level 1 is the closest on each side. If the chain price is unavailable, the chart uses the last completed daily close for these swing levels.</dd>
              <dt>20D and 60D High / Low</dt>
              <dd>The highest high and lowest low over the last 20 or 60 completed trading sessions.</dd>
              <dt>Gross GEX ↑ / ↓</dt>
              <dd>Gamma exposure (GEX) estimates how much options delta changes as the stock price moves, weighted by open interest. Gross GEX adds the absolute values of call and put GEX at each strike across your selected expirations. In the Strike Matrix this is <strong>Total GEX</strong>. Net GEX keeps the signs, so +$8M in calls and −$6M in puts gives $14M gross and +$2M net.
                <p>↑ marks strikes above the chain price and ↓ marks strikes below it. #1 is the largest gross GEX on that side among strikes in the selected strike window, excluding the floor, ceiling, and magnets. Extra strikes appear in GEX and Matrix modes.</p>
              </dd>
            </dl>
          </div>
        </details>
      </div>
      <div class=series-legend id=seriesLegend></div><div id=chartReadout class=readout>Price -</div>
      <div class=legend><span style="color:var(--am-blue)"><i class=dot></i>Forming</span><span style="color:var(--am-mag)"><i class=dot></i>Magnet</span><span style="color:#ff9f1c"><i class=dot></i>Volume</span><span style="color:var(--am-purple)"><i class=dot></i>Above</span><span style="color:var(--am-red)"><i class=dot></i>Below</span></div></div>
    </div>
  </section>
  <aside class=side>
    <div class=side-head><strong>Strike Matrix</strong><span id=status class=status>ready</span></div>
    <div class=panel><div id=levels class=level-grid></div></div>
    <div class="matrix panel"><table><thead id=matrixHead></thead><tbody id=rows></tbody></table></div>
  </aside>
  <aside class=tape>
    <div class=side-head><strong>Options Flow</strong><span id=tapeStatus class=status>closed</span></div>
    <div class=tape-controls>
      <select id=tapeSource aria-label="Data source"><option value=live selected>Live (Schwab stream)</option><option value=tape>Full tape (Alpaca, 15 min late)</option><option value=daily>Daily · OI-confirmed (swing)</option></select>
      <select id=tapeScope aria-label="Symbols"><option value=symbol selected>This symbol</option><option value=all>All streamed</option></select>
      <select id=tapeTier aria-label="Trade size filter"><option value=all>All trades</option><option value=5 selected>Top 5%</option><option value=1>Top 1%</option></select>
      <select id=tapeMin aria-label="Minimum premium"><option value=0>Any premium</option><option value=10000>$10K+</option><option value=50000>$50K+</option><option value=100000>$100K+</option><option value=250000>$250K+</option><option value=1000000>$1M+</option></select>
      <select id=tapeMinutes aria-label="Time range"><option value=0>Since open</option><option value=30>Last 30 min</option><option value=15 selected>Last 15 min</option><option value=5>Last 5 min</option></select>
      <select id=tapeType aria-label="Calls or puts"><option value=all>Calls + puts</option><option value=C>Calls</option><option value=P>Puts</option></select>
      <select id=tapeSide aria-label="Trade side"><option value=all>Any side</option><option value=ask>At ask (bought)</option><option value=bid>At bid (sold)</option><option value=mid>Between</option></select>
      <label id=tapeMultiLabel><input type=checkbox id=tapeMulti checked> Multi-leg</label>
      <label><input type=checkbox id=tapeMarkers checked> Chart markers</label>
      <button id=tapeStrike hidden></button>
    </div>
    <div id=tapeSummary class=tape-summary>-</div>
    <div id=tapeNote class=tape-note></div>
    <div class=tape-table><table><thead id=tapeHead></thead><tbody id=tapeRows></tbody></table></div>
  </aside>
</div>
<script>
const C={floor:'#31d17c',ceiling:'#ff3d54',magnet:'#f7c843',vega:'#a855f7',flip:'#ffffff',volume:'#ff9f1c',session:'#38bdf8',round:'#64748b',dailyRange:'#77a4da',support:'#50bca6',resistance:'#e2919d',dailyGex:'#be9ce5',grid:'#141a25',text:'#dce6ff',muted:'#626d81',purple:'#a855f7',red:'#ff3d54'};
const INDICATOR_COLORS={vwap:'#ff8a65',20:'#f7c843',50:'#6ee7ff',100:'#31d17c',200:'#ff4fbf',rsi:'#6ee7ff',macd:'#6ee7ff',signal:'#f7c843'};
const INDICATORS={vwap:false,maType:'SMA',ma:{20:false,50:false,100:false,200:false},rsi:false,macd:false,dayLines:true,ext:true,confluence:true};
const LEVEL_CATEGORIES=new Map([...document.querySelectorAll('[data-level-kind]')].map(input=>[input.dataset.levelKind,input]));
const HIDDEN_LEVELS=new Set();
const DAILY_LEVELS=new Set(['dailyRange','support','resistance']);
const INTRADAY_LEVELS=new Set(['session','round']);
let DATA=null, MODE='gex', SCOPE='daily_week', TF='1m', MARKET_REFRESHING=false, LAST_INTRADAY_BARS_FETCH=0, SELECTED_BARS_CACHE=null, INDICATOR_SERIES_CACHE=null, VWAP_SERIES_CACHE=null, VIEW_SEQ=0, CHAIN_REFRESHING=false, CHAIN_ERROR=null, LAST_CHAIN_FETCH=0;
const CHAIN_REFRESH_MS=120000;
let VOLUME_MAX=0, RECENT_MAX=0, CENTER_ON_SPOT=true;
const TAPE={open:false,sort:'time',strike:null,seq:0,timer:null,markers:[]};
const TAPE_NOTES={
  live:'Schwab stream, a few seconds behind. Schwab bundles updates, so a Burst row can be several trades, priced at the last one; Single means one trade. Side compares the price with the quote just before: at the ask suggests a buyer, at the bid a seller (an estimate). Top 5% / 1% rank each symbol\'s events today by premium, so All streamed compares every name against its own cutoffs. Vol>OI: the contract has already traded more today than its open interest.',
  daily:'Swing view: each night\'s option volume, and how many positions it opened, from the next night\'s open interest (so the newest day has volume only). Opened positions show new bets were made, not who is long: no buyer or seller side. Vol z compares the day with the name\'s own previous 20 nights. Calls-led opening (low P/C open) with a volume spike is the pattern the research ties to next-day and next-week strength; it has not been tested here (most history is in the sealed Oct-Nov window). Stocks from 2026-09-11; ETFs from 2026-12-07.',
  tape:'Full tape, 15 minutes delayed, nearest expiry of the loaded view only. Buyer or seller side is not available. Ranking is by dollar premium (price × size × 100) across this session\'s loaded trades.'};
function recentLabel(){return 'New';}
function usd(n){n=Number(n)||0;return '$'+compact(n);}
function tapeSource(){return document.getElementById('tapeSource').value;}
function toggleTape(){TAPE.open=!TAPE.open;document.querySelector('.shell').classList.toggle('tape-open',TAPE.open);document.getElementById('tapeToggle').classList.toggle('hot',TAPE.open);loadTape(true);}
function syncTapeControls(){
  const src=tapeSource(),live=src==='live',daily=src==='daily',scopeAll=document.getElementById('tapeScope').value==='all',all=live&&scopeAll;
  document.getElementById('tapeScope').hidden=!(live||daily);document.getElementById('tapeSide').hidden=!live;document.getElementById('tapeMultiLabel').hidden=live||daily;
  ['tapeTier','tapeMin','tapeMinutes','tapeType'].forEach(id=>document.getElementById(id).hidden=daily);
  document.querySelector('#tapeScope option[value=all]').textContent=daily?'All names (scanner)':'All streamed';
  if(daily){document.getElementById('tapeNote').textContent=TAPE_NOTES.daily;
    const cols=scopeAll?[['symbol','Symbol'],['opened','Opened C'],[null,'Opened P'],['calls','P/C open'],['vol_z','Vol z'],[null,'Biggest new position']]
      :[[null,'Date'],[null,'Calls'],[null,'Puts'],[null,'P/C'],[null,'Opened C'],[null,'Opened P'],[null,'P/C open'],[null,'Vol z']];
    document.getElementById('tapeHead').innerHTML='<tr>'+cols.map(c=>'<th'+(c[0]?' data-sort='+c[0]:'')+'>'+c[1]+'</th>').join('')+'</tr>';
    return {live:false,all:false,daily:true,scopeAll};}
  document.getElementById('tapeNote').textContent=TAPE_NOTES[live?'live':'tape']+' Orange marks top 5%, bright orange top 1%.';
  const cols=[['time','Time'],...(all?[[null,'Sym']]:[]),['strike','Strike'],[null,'C/P'],[null,'Price'],['size','Size'],['premium','Premium'],...(live?[[null,'Side']]:[]),[null,live?'Note':'Type']];
  document.getElementById('tapeHead').innerHTML='<tr>'+cols.map(c=>'<th'+(c[0]?' data-sort='+c[0]:'')+'>'+c[1]+'</th>').join('')+'</tr>';
  return {live,all};
}
async function loadTape(advance){
  clearTimeout(TAPE.timer);const seq=++TAPE.seq;
  if(!TAPE.open||!DATA||!DATA.symbol){TAPE.markers=[];syncMarkers();return;}
  const {live,daily,scopeAll}=syncTapeControls(),status=document.getElementById('tapeStatus');let next=live?3000:30000;
  if(daily){next=600000;
    if(!document.hidden){try{const qs=new URLSearchParams({symbol:DATA.symbol,flow_scope:scopeAll?'all':'symbol',sort:['symbol','opened','calls','puts','vol_z'].includes(TAPE.sort)?TAPE.sort:'vol_z'});
      const r=await fetch('api/daily_flow?'+qs.toString(),{cache:'no-store'}),flow=await r.json();if(seq!==TAPE.seq)return;if(!r.ok)throw new Error(flow.error||('HTTP '+r.status));
      renderDaily(flow);TAPE.markers=(flow.markers||[]).map(m=>({...m,daily:true}));syncMarkers();}
      catch(err){if(seq!==TAPE.seq)return;status.innerHTML='<span class=err>'+esc(String(err.message||err))+'</span>';}}
    TAPE.timer=setTimeout(()=>loadTape(true),next);return;}
  if(!document.hidden){
    const qs=new URLSearchParams({symbol:DATA.symbol,scope:DATA.expiration_scope,tier:document.getElementById('tapeTier').value,minutes:document.getElementById('tapeMinutes').value,type:document.getElementById('tapeType').value,min_premium:document.getElementById('tapeMin').value,sort:TAPE.sort});
    if(live){qs.set('flow_scope',document.getElementById('tapeScope').value);qs.set('side',document.getElementById('tapeSide').value);}
    else{qs.set('advance',String(advance));qs.set('multi',String(document.getElementById('tapeMulti').checked));if(advance)status.textContent='loading trades...';}
    if(TAPE.strike!=null)qs.set('strike',TAPE.strike);
    try{const r=await fetch((live?'api/live_flow?':'api/flow?')+qs.toString(),{cache:'no-store'}),flow=await r.json();if(seq!==TAPE.seq)return;if(!r.ok)throw new Error(flow.error||('HTTP '+r.status));
      if(live)renderLive(flow);else{renderTape(flow);if(flow.backfilling&&!flow.error)next=6000;}
      TAPE.markers=flow.markers||[];syncMarkers();}
    catch(err){if(seq!==TAPE.seq)return;status.innerHTML='<span class=err>'+esc(String(err.message||err))+'</span>';}
  }
  TAPE.timer=setTimeout(()=>loadTape(true),next);
}
function splitRow(label,c,p,show){return '<div>'+label+': calls '+show(c)+' · puts '+show(p)+'<div class=splitbar><i style="width:'+(c+p?100*c/(c+p):0)+'%"></i><b style="width:'+(c+p?100*p/(c+p):0)+'%"></b></div></div>';}
function flowRows(rows,live,all){
  document.getElementById('tapeRows').innerHTML=rows.map(t=>'<tr class="'+(t.tier?'top'+t.tier:'')+'"'+(live?' title="'+esc(t.expiry+' · day volume '+fmt(t.day_volume,0)+' · open interest '+fmt(t.open_interest,0)+' · seen '+fmt(t.seen_after_seconds,1)+'s after the trade')+'"':'')+'><td>'+esc(new Date(t.timestamp).toLocaleTimeString('en-US',{timeZone:'America/New_York',hour12:false}))+'</td>'+(all?'<td>'+esc(t.symbol)+'</td>':'')+'<td class=k data-strike="'+t.strike+'">'+fmt(t.strike,2)+'</td><td class='+t.type+'>'+t.type+'</td><td>'+fmt(t.price,2)+'</td><td>'+fmt(t.size,0)+'</td><td>'+usd(t.premium)+'</td>'+(live?'<td>'+esc(t.side==='ask'?'Ask':t.side==='bid'?'Bid':'Mid')+'</td>':'')+'<td>'+esc(t.condition)+'</td></tr>').join('');
  const chip=document.getElementById('tapeStrike');chip.hidden=TAPE.strike==null;chip.textContent=TAPE.strike==null?'':'Strike '+TAPE.strike+' ✕';
}
function renderLive(f){
  const st=f.status||{},rec=st.recorder||{},all=f.scope==='all',el=document.getElementById('tapeStatus');
  let text;
  if(!st.lines)text=rec.available&&rec.option_contracts?'Recorder is streaming '+rec.option_contracts+' contracts; no option updates written yet today':'No option stream recorded today: restart the Schwab recorder with the new code';
  else text='through '+etTime(st.through)+' ET'+(st.lag_seconds!=null?' ('+fmt(st.lag_seconds,0)+'s ago)':'')+(st.caught_up?'':' · catching up')+(rec.option_contracts?' · '+rec.option_contracts+' contracts':'')+(rec.refused_at?' · Schwab refused more at '+rec.refused_at:'')+(rec.connected===false?' · recorder disconnected':'');
  el.innerHTML=esc(text);
  const box=document.getElementById('tapeSummary'),s=f.summary;
  if(!all&&st.lines&&!(f.streamed||[]).includes(f.symbol)){box.textContent=f.symbol+' options are not streamed. Streamed: '+(f.streamed||[]).join(', ')+'. Choose All streamed, or add it with --option-underlyings.';flowRows([],true,false);return;}
  if(!s){box.textContent='No live option events yet.';flowRows([],true,all);return;}
  box.innerHTML=splitRow('Contracts',s.call_contracts,s.put_contracts,compact)+splitRow('Premium',s.call_premium,s.put_premium,usd)
    +'<div>Calls: '+usd(s.call_ask_premium)+' at ask · '+usd(s.call_bid_premium)+' at bid &nbsp; Puts: '+usd(s.put_ask_premium)+' at ask · '+usd(s.put_bid_premium)+' at bid</div>'
    +'<div>Busiest strikes: '+esc(s.top_strikes.map(x=>(all?x.symbol+' ':'')+fmt(x.strike,2)+' ('+compact(x.contracts)+')').join(' · '))+'</div>'
    +'<div>'+(f.thresholds?'Top 5% from '+usd(f.thresholds.top5)+' · top 1% from '+usd(f.thresholds.top1)+' · ':'')+fmt(f.matched,0)+' events match, showing '+fmt(f.rows.length,0)+'</div>';
  flowRows(f.rows,true,all);
}
function pct(x){return x==null?'-':fmt(100*x,0)+'%';}
function zfmt(z){return z==null?'-':(z>=0?'+':'')+fmt(z,1);}
function renderDaily(f){
  const st=f.status||{},el=document.getElementById('tapeStatus'),box=document.getElementById('tapeSummary'),body=document.getElementById('tapeRows');
  el.innerHTML=esc(st.built_through?'Volume through '+st.built_through+' · opened positions through '+(st.opening_through||'-')+(st.rebuilding?' · updating…':''):(st.rebuilding?'building the daily table…':'no daily table yet'))+(st.error?' <span class=err>'+esc(st.error)+'</span>':'');
  if(f.scope==='all'){
    box.innerHTML=f.scanner&&f.scanner.length?esc('Names with at least 2,000 contracts traded and 500 positions opened on '+f.scanner_date+', ranked by the column you click. Opened = next-night open-interest increase. Click a symbol to load it.'):'No scanner data yet.';
    body.innerHTML=(f.scanner||[]).map(r=>'<tr><td class=k data-load="'+esc(r.symbol)+'">'+esc(r.symbol)+'</td><td>'+compact(r.call_oi_added)+'</td><td>'+compact(r.put_oi_added)+'</td><td>'+pct(r.pcr_open)+'</td><td title="'+esc('latest night: '+zfmt(r.latest_volume_z))+'">'+zfmt(r.volume_z)+'</td><td style="text-align:left">'+esc(r.top_contract||'-')+'</td></tr>').join('');
    return;}
  const s=f.summary;
  if(!s){box.textContent=f.symbol+' has no daily option flow (stocks from 2026-09-11, ETFs from 2026-12-07).';body.innerHTML='';return;}
  const L=s.latest,O=s.latest_opening;
  box.innerHTML='<div><strong>'+esc(L.flow_date)+'</strong> volume: '+splitRow('',L.call_volume,L.put_volume,compact).replace('<div>: ','<div>')+'</div>'
    +(O?'<div><strong>'+esc(O.flow_date)+'</strong> opened positions (from the next night\'s open interest):'+splitRow('',O.call_oi_added,O.put_oi_added,compact).replace('<div>: ','<div>')+'</div>':'<div>No opened-position data yet.</div>')
    +'<div>Vol z '+zfmt(L.volume_z)+' · P/C volume '+pct(L.pcr_volume)+(O?' · P/C opened '+pct(O.pcr_open)+' · '+pct(O.opening_share)+' of volume opened':'')+' · short-dated cheap options '+pct(L.lottery_share)+' of volume</div>'
    +(f.unusual.length?'<div style="margin-top:4px"><strong>Unusual contracts, last 10 nights</strong> (volume ≥ 500 and ≥ 2× open interest; ✓ = the next night\'s open interest rose by at least half):<br>'+f.unusual.slice(0,8).map(u=>esc(u.flow_date.slice(5)+' '+u.expiration.slice(5)+' '+fmt(u.strike,2)+u.option_type+' · '+compact(u.volume)+' traded on '+compact(u.open_interest)+' OI'+(u.d_oi!=null?', '+(u.d_oi>=0?'+':'')+compact(u.d_oi)+' next':'')+' · '+usd(u.premium))+(u.confirmed?' ✓':'')).join('<br>')+'</div>':'');
  body.innerHTML=f.rows.map(r=>'<tr><td>'+esc(r.flow_date.slice(5))+'</td><td>'+compact(r.call_volume)+'</td><td>'+compact(r.put_volume)+'</td><td>'+pct(r.pcr_volume)+'</td><td>'+(r.call_oi_added==null?'-':compact(r.call_oi_added))+'</td><td>'+(r.put_oi_added==null?'-':compact(r.put_oi_added))+'</td><td>'+pct(r.pcr_open)+'</td><td>'+zfmt(r.volume_z)+'</td></tr>').join('');
}
function renderTape(f){
  const through=f.complete_through?etTime(f.complete_through):null;
  document.getElementById('tapeStatus').innerHTML=esc(f.symbol+' '+f.expiry+' | strikes '+fmt(f.strike_low,2)+'-'+fmt(f.strike_high,2)+' | '+(through?(f.tape_from?'from '+etTime(f.tape_from)+', ':'')+(f.backfilling?'loading, complete to ':'through ')+through+' ET':'no trades loaded yet'))+(f.error?' <span class=err>'+esc(f.error)+'</span>':'');
  const s=f.summary,box=document.getElementById('tapeSummary');
  if(!s){box.textContent='No delayed trades available yet.';}
  else box.innerHTML=(f.backfilling?'<div class=err>Still loading: totals and percentiles cover only trades up to '+esc(through||'-')+' ET.</div>':'')+splitRow('Contracts',s.call_contracts,s.put_contracts,compact)+splitRow('Premium',s.call_premium,s.put_premium,usd)+splitRow('Top 1% premium',s.large_call_premium,s.large_put_premium,usd)+'<div>Busiest strikes: '+esc(s.top_strikes.map(x=>fmt(x.strike,2)+' ('+compact(x.contracts)+')').join(' · '))+'</div><div>Top 5% from '+usd(f.thresholds.top5)+' · top 1% from '+usd(f.thresholds.top1)+' · multi-leg '+fmt(100*(s.multi_leg_share||0),0)+'% of contracts · '+fmt(f.matched,0)+' trades match, showing '+fmt(f.rows.length,0)+'</div>';
  flowRows(f.rows,false,false);
}
function syncMarkers(){
  // The session's 20 largest top-1% trades for the loaded symbol (labels on the 8 largest), on their candle.
  // Arrows only where the price was at the ask (likely bought): calls up in purple, puts down in red.
  if(!LW)return;const bars=chartBars(),times=bars.map(lwTime),step=(Number(TF.replace('m',''))||1)*60,list=[];
  const shown=TAPE.open&&document.getElementById('tapeMarkers').checked?TAPE.markers:[];
  if(TF==='1d'){const daily=shown.filter(m=>m.daily),dlist=[];
    daily.forEach(m=>{const t=Date.parse(m.flow_date+'T00:00:00Z')/1000;if(!times.includes(t))return;const lean=m.pcr_open==null?null:m.pcr_open<0.4?'C':m.pcr_open>0.6?'P':null;
      dlist.push({time:t,position:lean==='P'?'aboveBar':'belowBar',shape:lean==='C'?'arrowUp':lean==='P'?'arrowDown':'circle',color:lean==='C'?C.purple:lean==='P'?C.red:'#9aa6bb',text:'z'+fmt(m.volume_z,1)+(lean?' '+lean+'-led':'')});});
    dlist.sort((a,b)=>a.time-b.time);if(!LW.markers)LW.markers=LW.L.createSeriesMarkers(LW.candles,dlist);else LW.markers.setMarkers(dlist);return;}
  const want=shown.filter(m=>!m.daily);
  want.slice(0,20).forEach((m,rank)=>{const t=etSeconds(Date.parse(m.timestamp));let lo=0,hi=times.length-1,idx=-1;
    while(lo<=hi){const mid=(lo+hi)>>1;if(times[mid]<=t){idx=mid;lo=mid+1;}else hi=mid-1;}
    if(idx<0||t-times[idx]>=step)return;const call=m.type==='C',bought=m.side==='ask';
    list.push({time:times[idx],position:call?'belowBar':'aboveBar',shape:bought?(call?'arrowUp':'arrowDown'):'circle',color:call?C.purple:C.red,text:rank<8?usd(m.premium)+' '+fmt(m.strike,2)+m.type+(m.side?' '+m.side:''):''});});
  list.sort((a,b)=>a.time-b.time);
  if(!LW.markers)LW.markers=LW.L.createSeriesMarkers(LW.candles,list);else LW.markers.setMarkers(list);
}
function bindTape(){
  document.getElementById('tapeToggle').onclick=toggleTape;
  ['tapeSource','tapeScope','tapeTier','tapeMin','tapeMinutes','tapeType','tapeSide','tapeMulti'].forEach(id=>document.getElementById(id).addEventListener('change',()=>{if(id==='tapeSource'||id==='tapeScope')TAPE.strike=null;loadTape(false);}));
  document.getElementById('tapeMarkers').addEventListener('change',syncMarkers);
  document.getElementById('tapeHead').addEventListener('click',e=>{const th=e.target.closest('[data-sort]');if(th){TAPE.sort=th.dataset.sort;loadTape(false);}});
  document.getElementById('tapeRows').addEventListener('click',e=>{const sym=e.target.closest('[data-load]');if(sym){document.getElementById('symbol').value=sym.dataset.load;document.getElementById('tapeScope').value='symbol';load();return;}const cell=e.target.closest('[data-strike]');if(cell&&!(tapeSource()==='live'&&document.getElementById('tapeScope').value==='all')){TAPE.strike=Number(cell.dataset.strike);loadTape(false);}});
  document.getElementById('tapeStrike').onclick=()=>{TAPE.strike=null;loadTape(false);};
}
const TAG_HELP={
  floor:'Put wall below spot. Our Aug 2026 test (5 ETFs, 41 sessions): price held here no more often than at an ordinary strike (+1 pt). Context, not a buy signal.',
  'put wall':'Put wall below spot. Our Aug 2026 test: no better than an ordinary strike (+1 pt).',
  ceiling:'Call wall above spot. The one dealer level that tested better than chance: in our Aug 2026 test (5 ETFs, 41 sessions) price rejected here 70% of the time vs 61% at an ordinary strike (+9 pts, CI +3..+15). Still not a standalone short signal.',
  'call wall':'Call wall above spot. Rejected price 70% vs 61% at an ordinary strike in our Aug 2026 test (+9 pts).',
  magnet:'Large net gamma from open interest near spot (within 3%, wider if strikes are sparse). The percent is its size against the largest strike there; low percents are minor. Our tests found no pull or pin beyond chance (Aug and Dec 2026).',
  volume:'One of the three strikes with the most contracts traded today near spot. Shows activity, not open positions or direction.',
  'magnet above':'Nearest high-gamma magnet above spot.',
  'magnet below':'Nearest high-gamma magnet below spot.',
  'vega wall':'High vega exposure. This is a volatility/hedging pressure zone, especially around IV changes.',
  'vega above':'Nearest high-vega wall above spot.',
  'vega below':'Nearest high-vega wall below spot.',
  'gamma flip':'Estimated price where total net gamma changes sign, repricing each contract (IV held fixed; assumes dealer call/put signs). Not a strike; blank if none within 8% of price.'
};
const MATRIX_HEADER_HELP={
  net_gex:'Signed call GEX plus signed put GEX at this strike across the selected expirations.',
  total_abs_gex:'Gross GEX at this strike across the selected expirations. Add the absolute values of call GEX and put GEX.'
};
function fmt(n,d=2){return n==null||Number.isNaN(Number(n))?'-':Number(n).toLocaleString(undefined,{maximumFractionDigits:d});}
function money(n){if(n==null||Number.isNaN(Number(n)))return '-';let a=Math.abs(Number(n));let s=Number(n)<0?'-':'';if(a>=1e9)return s+'$'+fmt(a/1e9,1)+'B';if(a>=1e6)return s+'$'+fmt(a/1e6,1)+'M';if(a>=1e3)return s+'$'+fmt(a/1e3,1)+'K';return s+'$'+fmt(a,0);}
function esc(s){return String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));}
function compact(n){n=Number(n)||0;return n>=1e6?fmt(n/1e6,1)+'M':n>=1e3?fmt(n/1e3,0)+'K':fmt(n,0);}
function levelPrice(v){if(v==null)return null;let n=Number(v);return Number.isFinite(n)&&n>0?n:null;}
function pctFrom(price,spot){return Number.isFinite(price)&&Number.isFinite(spot)&&spot?((price-spot)/spot*100):null;}
function scopeName(scope){
  if(scope.startsWith('custom:')){const [,min,max]=scope.split(':');return min+'–'+max+' DTE';}
  return {next_expiration:'Next Expiration',daily_week:'Through Week',through_month:'Through Month',two_months:'2 Months'}[scope]||scope;
}
function levelList(levels){
  const ranked=Array.isArray(levels.magnets);
  const specs=[['put_wall','Floor','floor'],['call_wall','Ceiling','ceiling'],...(ranked?[]:[['nearest_magnet','Magnet','magnet'],['next_magnet_above','Magnet +','magnet'],['next_magnet_below','Magnet -','magnet']]),['vega_wall','Vega Wall','vega'],['gamma_flip','Gamma Flip','flip']];
  let seen=new Set(), out=[]; specs.forEach(s=>{let v=levelPrice(levels[s[0]]); if(v!=null){let k=s[2]+':'+v.toFixed(4); if(!seen.has(k)){seen.add(k); out.push({key:s[0],label:s[1],price:v,kind:s[2]});}}});
  (levels.magnets||[]).forEach(m=>out.push({key:'magnet',label:'Magnet '+Math.round(m.strength*100)+'%',price:m.strike,kind:'magnet',strength:m.strength}));
  (levels.volume_hotspots||[]).forEach(h=>out.push({key:'volume',label:'Vol #'+h.rank+' '+compact(h.volume),price:h.strike,kind:'volume'}));
  if(TF==='1d'){
    for(const [side,arrow] of [['above','↑'],['below','↓']]){
      (levels['daily_gex_'+side]||[]).forEach((price,i)=>out.push({label:'Gross GEX #'+(i+1)+' '+arrow,price,kind:'dailyGex'}));
    }
  }
  return out;
}
function levelKindAvailable(kind){
  if(DAILY_LEVELS.has(kind))return TF==='1d';
  if(INTRADAY_LEVELS.has(kind))return TF!=='1d';
  if(kind==='dailyGex')return TF==='1d'&&(MODE==='gex'||MODE==='matrix');
  if(MODE==='volume')return kind==='volume'||kind==='magnet';
  if(MODE==='vex')return kind==='vega'||kind==='flip';
  return MODE!=='gex'||kind!=='vega';
}
function chartLevelId(level){
  return JSON.stringify([DATA.symbol,DATA.expiration_scope,level.kind,level.kind==='dailyRange'?level.label:level.key,Number(level.price).toFixed(4)]);
}
function levelsInSelectedCategories(){
  if(!DATA)return [];
  const priceLevels=TF==='1d'?(DATA.daily_price_levels||[]):sessionLevelList();
  return levelList(DATA.levels||{}).concat(priceLevels).filter(level=>levelKindAvailable(level.kind)&&LEVEL_CATEGORIES.get(level.kind).checked);
}
function visibleChartLevels(){
  return levelsInSelectedCategories().filter(level=>!HIDDEN_LEVELS.has(chartLevelId(level)));
}
function updateLevelMenu(){
  LEVEL_CATEGORIES.forEach((input,kind)=>{input.parentElement.hidden=!levelKindAvailable(kind);});
  const list=document.getElementById('individualLevels'),levels=levelsInSelectedCategories().sort((a,b)=>b.price-a.price);
  const contents=levels.map(level=>'<label class=indicator-option><input type=checkbox data-level-id="'+esc(chartLevelId(level))+'"> '+esc(level.label)+' <small>'+fmt(level.price,2)+'</small></label>').join('')||'<p class=indicator-note>No levels in the selected categories.</p>';
  if(list.levelMarkup!==contents){list.innerHTML=contents;list.levelMarkup=contents;}
  list.querySelectorAll('[data-level-id]').forEach(input=>{input.checked=!HIDDEN_LEVELS.has(input.dataset.levelId);});
}
function redrawLevels(){
  updateLevelMenu();
  if(DATA){renderInsight();drawChart();}
}
function setAllLevels(show){
  LEVEL_CATEGORIES.forEach((input,kind)=>{if(levelKindAvailable(kind))input.checked=show;});
  if(show)levelsInSelectedCategories().forEach(level=>HIDDEN_LEVELS.delete(chartLevelId(level)));
  redrawLevels();
}
async function load(){
  const sym=document.getElementById('symbol').value.trim().toUpperCase()||'SPY';
  const seq=++VIEW_SEQ,status=document.getElementById('status');
  status.textContent='Loading '+sym+'…';
  try{
    const view=await fetchView({symbol:sym,days:document.getElementById('days').value,expiration_scope:SCOPE,window_pct:document.getElementById('window').value});
    if(seq!==VIEW_SEQ)return;
    DATA=view; CENTER_ON_SPOT=true; CHAIN_ERROR=null; LAST_CHAIN_FETCH=Date.now(); LAST_INTRADAY_BARS_FETCH=0; resetView(false);
    await refreshIntraday(false,true);
    if(seq===VIEW_SEQ){renderAll();TAPE.strike=null;loadTape(true);}
  }catch(err){if(seq===VIEW_SEQ)status.innerHTML='<span class=err>'+esc(err.message||err)+'</span>';}
}
async function fetchView({symbol,days,expiration_scope,window_pct}){
  const qs=new URLSearchParams({symbol,days,scope:expiration_scope,window_pct});
  const response=await fetch('api/view?'+qs,{cache:'no-store'}),view=await response.json();
  if(!response.ok)throw new Error(view.error||('HTTP '+response.status));
  return view;
}
async function refreshChain(){
  // Re-pull the option chain for the loaded symbol without moving the chart. A failed
  // refresh keeps the previous levels and says so; they are never silently replaced.
  if(!DATA||!DATA.symbol||CHAIN_REFRESHING||document.hidden)return;
  CHAIN_REFRESHING=true;const seq=VIEW_SEQ,previous=DATA;LAST_CHAIN_FETCH=Date.now();
  try{const view=await fetchView(previous);if(seq!==VIEW_SEQ||DATA!==previous)return;if(view.error||!view.grid)throw new Error(view.error||'no chain returned');
    CHAIN_ERROR=null;DATA={...view,intraday:previous.intraday};}
  catch(err){if(seq!==VIEW_SEQ||DATA!==previous)return;CHAIN_ERROR=String(err.message||err);}
  finally{CHAIN_REFRESHING=false;}
  renderAll();loadTape(true);
}
function renderStatus(){
  const grid=DATA.grid||{},rows=DATA.rows||[],el=document.getElementById('status');
  if(grid.error){el.innerHTML='<span class=err>'+esc(grid.error)+'</span>';return;}
  const exp=(grid.expirations||[]).join(', ');
  el.innerHTML=esc('Levels as of '+etTime(grid.fetched_at,true)+' ET | '+(grid.recent_volume_since?'new volume since '+etTime(grid.recent_volume_since)+' | ':'')+rows.length+' strikes'+(exp?' | '+exp:''))+(CHAIN_ERROR?' <span class=err>'+esc('Refresh failed, showing older levels: '+CHAIN_ERROR)+'</span>':'');
}
function liveQuote(){const q=DATA&&DATA.intraday&&DATA.intraday.live_quote;return q&&q.fresh&&Number.isFinite(Number(q.price))?q:null;}
function currentPrice(){const q=liveQuote();return q?Number(q.price):levelPrice(DATA?.levels?.spot);}
function etTime(value,withDate=false){if(!value)return '-';const d=new Date(value);if(Number.isNaN(d.getTime()))return '-';return d.toLocaleString('en-US',{timeZone:'America/New_York',...(withDate?{month:'2-digit',day:'2-digit'}:{}),hour:'2-digit',minute:'2-digit',hour12:false});}
function setTimeframe(tf){TF=tf;document.querySelectorAll('[data-tf]').forEach(b=>b.classList.toggle('hot',b.dataset.tf===TF));document.getElementById('days').style.display=TF==='1d'?'':'none';document.getElementById('chartFresh').textContent=TF==='1d'?'DAILY':TF+' • IEX';updateIndicatorControls();if(DATA)resetView(false);redrawLevels();}
async function refreshIntraday(redraw=true,forceBars=false){
  if(!DATA||MARKET_REFRESHING)return;MARKET_REFRESHING=true;const symbol=DATA.symbol;
  const includeBars=forceBars||!LAST_INTRADAY_BARS_FETCH||Date.now()-LAST_INTRADAY_BARS_FETCH>=60000;
  try{const r=await fetch('api/intraday?'+new URLSearchParams({symbol,include_bars:String(includeBars)}),{cache:'no-store'});const intraday=await r.json();if(!r.ok)throw new Error(intraday.error||('HTTP '+r.status));if(DATA&&DATA.symbol===symbol){const prior=DATA.intraday||{};if(includeBars){LAST_INTRADAY_BARS_FETCH=Date.now();}else{intraday.bars=prior.bars||[];intraday.bars_as_of=prior.bars_as_of||intraday.bars_as_of;intraday.bars_error=prior.bars_error||intraday.bars_error;intraday.extended_bars=prior.extended_bars||[];intraday.extended_as_of=prior.extended_as_of;}DATA.intraday=intraday;}}
  catch(err){if(DATA&&DATA.symbol===symbol){const prior=DATA.intraday||{},staleQuote=prior.live_quote?{...prior.live_quote,fresh:false}:null;DATA.intraday={...prior,feed:'IEX',bars:prior.bars||[],live_quote:staleQuote,live_bar:null,error:String(err),quote_error:String(err)};}}
  finally{MARKET_REFRESHING=false;}
  if(redraw&&DATA&&DATA.symbol===symbol){renderQuoteHeader();renderLevels(DATA.levels||{});updateIndicatorControls();redrawLevels();}
}
function renderQuoteHeader(){
  if(!DATA)return;const q=liveQuote(), bars=DATA.bars||[], last=bars[bars.length-1]||{}, price=currentPrice();
  document.getElementById('qSym').textContent=DATA.symbol||'-';
  if(price!=null){const base=Number(last.close)||price,ch=base?(price/base-1)*100:0;document.getElementById('qPx').textContent='$'+fmt(price,2);const e=document.getElementById('qChg');e.textContent=(ch>=0?'+':'')+fmt(ch,2)+'%';e.className='chg '+(ch>=0?'pos':'neg');}
  document.getElementById('qSource').textContent=q?'IEX LIVE MID • '+etTime(q.timestamp):'CHAIN MARK • LIVE QUOTE UNAVAILABLE';
}
function renderAll(){
  renderQuoteHeader();
  renderStatus();
  renderLevels(DATA.levels||{}); renderRows(DATA.rows||[]); updateIndicatorControls(); redrawLevels();
}
function levelTip(name, price, spot){
  let p=levelPrice(price), rel=pctFrom(p,Number(spot)), side=rel==null?'':(rel>=0?' above spot':' below spot')+' ('+(rel>=0?'+':'')+fmt(rel,1)+'%)';
  let base=TAG_HELP[String(name).toLowerCase()]||TAG_HELP[name]||'Dealer-derived level from the selected option expirations.';
  return base+(p!=null?' Strike '+fmt(p,2)+side+'.':'');
}
function tile(k,v,s,cls,tip){return '<div class=tile title="'+esc(tip||'')+'"><div class=k>'+esc(k)+'</div><div class="v '+(cls||'')+'">'+esc(v)+'</div><div class=s>'+esc(s||'')+'</div></div>'}
function renderLevels(x){
  const spot=Number(x.spot);
  const q=liveQuote(), market=q?Number(q.price):spot;
  document.getElementById('levels').innerHTML=[
    tile('Live Price',fmt(market),q?'IEX quote midpoint':'chain mark fallback','',q?'Fresh two-sided IEX quote midpoint. The chain spot may differ slightly because its snapshot time can differ.':'Live quote unavailable; showing the options-chain spot mark.'),
    tile('Floor',fmt(x.put_wall),'put wall','pos',levelTip('floor',x.put_wall,spot)),
    tile('Ceiling',fmt(x.call_wall),'call wall','neg',levelTip('ceiling',x.call_wall,spot)),
    tile('Magnet',fmt(x.nearest_magnet),'nearest ranked strike','',levelTip('magnet',x.nearest_magnet,spot)),
    tile('Gamma Flip',fmt(x.gamma_flip),Number(x.total_gex)>=0?'positive net':'negative net','',levelTip('gamma flip',x.gamma_flip,spot)),
    tile('Vega Wall',fmt(x.vega_wall),'nearest VEX','',levelTip('vega wall',x.vega_wall,spot)),
    ...(x.volume_hotspots||[]).map(h=>tile('Volume #'+h.rank,fmt(h.strike,2),compact(h.volume)+' (C '+compact(h.call_volume)+' / P '+compact(h.put_volume)+')','',levelTip('volume',h.strike,spot)))
  ].join('');
}
function renderInsight(){
  const chainSpot=levelPrice(DATA.levels?.spot),spot=currentPrice(),levels=visibleChartLevels();
  if(!Number.isFinite(spot)){document.getElementById('insight').innerHTML='<div class=insight-hero><span class=insight-state>NO PRICE</span><span class=insight-copy>Waiting for a usable live quote or chain spot.</span></div>';return;}
  const items=[...groupLevels(levels).values()].map(group=>({price:Number(group[0].price),label:group.map(level=>level.label).join(' · ')}));
  const above=items.filter(x=>x.price>spot).sort((a,b)=>a.price-b.price).slice(0,3);
  const below=items.filter(x=>x.price<spot).sort((a,b)=>b.price-a.price).slice(0,3);
  const signedDistance=(price,digits)=>{const move=pctFrom(price,spot);return (move>=0?'+':'')+fmt(move,digits)+'%';};
  const nearestMagnet=levels.filter(level=>level.kind==='magnet').sort((a,b)=>Math.abs(a.price-spot)-Math.abs(b.price-spot))[0];
  const hero=nearestMagnet?'<div class=insight-hero><span class=insight-state>NEAREST VISIBLE MAGNET</span><span class=insight-copy>$'+fmt(nearestMagnet.price,2)+' ('+signedDistance(nearestMagnet.price,2)+')</span></div>':'';
  const list=arr=>arr.length?arr.map(x=>x.label+' $'+fmt(x.price,2)+' ('+signedDistance(x.price,1)+')').join(' · '):'No visible levels on this side';
  const q=liveQuote(), source=q?'Live IEX midpoint '+fmt(q.price,2)+' at '+etTime(q.timestamp):'Using chain spot '+fmt(chainSpot,2)+'; live quote unavailable';
  const conf=markConfluence(levels),sl=(DATA.intraday||{}).session_levels||{};
  const confText=conf.pairs.length?'◆ Chart and options levels within 0.10 ATR ('+fmt(conf.band,2)+') · '+conf.pairs.sort((a,b)=>Math.abs(a.chart.price-spot)-Math.abs(b.chart.price-spot)).slice(0,4).map(p=>p.chart.label+' '+fmt(p.chart.price,2)+' + '+p.option.label+' '+fmt(p.option.price,2)).join(' · '):'';
  const intraday=DATA.intraday||{}, barsInfo=TF==='1d'?(DATA.bars||[]).length+' daily candles':intraday.bars&&intraday.bars.length?intraday.bars.length+' completed 1m candles':'No recent 1m trade bars returned';
  const chartInfo=TF==='1d'?'Price levels use completed daily candles.':'Bars use Alpaca IEX. The forming candle samples quote midpoints about every 10 seconds and has no quote volume.';
  document.getElementById('insight').innerHTML=hero+'<div class=insight-grid><div class=insight-box><span class=k>Above price $'+fmt(spot,2)+'</span><span class=v>'+esc(list(above))+'</span></div><div class=insight-box><span class=k>Below price $'+fmt(spot,2)+'</span><span class=v>'+esc(list(below))+'</span></div><div class=insight-box><span class=k>Current context</span><span class=v>'+esc(source)+' · chain spot '+fmt(chainSpot,2)+(sl.atr14?' · ATR14 '+fmt(sl.atr14,2):'')+' · '+esc(barsInfo)+'</span></div></div>'+(confText?'<div class=insight-foot style="color:#ffd866">'+esc(confText)+'</div>':'')+'<div class=insight-foot><strong>'+esc(DATA.symbol||'')+' '+esc(scopeName(DATA.expiration_scope||SCOPE))+'</strong> · '+chartInfo+'</div>';
}
function tagHtml(tags){let all=(tags||[]);return all.map(raw=>{let t=String(raw);return '<span title="'+esc(TAG_HELP[t.toLowerCase()]||'Dealer level tag at this strike.')+'" class="tag t-'+(t.includes('floor')?'floor':t.includes('ceiling')||t.includes('call wall')?'ceiling':t.includes('magnet')?'magnet':t.includes('volume')?'volume':t.includes('vega')?'vega':'flip')+'">'+esc(t)+'</span>';}).join('');}
function nearestSpotStrike(rows, spot){
  if(!rows.length||!Number.isFinite(Number(spot))) return null;
  return rows.reduce((best,r)=>Math.abs(Number(r.strike)-spot)<Math.abs(Number(best.strike)-spot)?r:best, rows[0]).strike;
}
function matrixColumns(){
  if(MODE==='vex') return [
    ['strike','Strike',r=>fmt(r.strike,2)],
    ['tags','Tags',r=>tagHtml(r.tags)],
    ['total_vex','Total VEX',r=>money(r.total_vex)],
    ['call_vex','Call VEX',r=>money(r.call_vex)],
    ['put_vex','Put VEX',r=>money(r.put_vex)],
    ['oi','OI',r=>fmt((Number(r.call_oi)||0)+(Number(r.put_oi)||0),0)]
  ];
  if(MODE==='matrix') return [
    ['strike','Strike',r=>fmt(r.strike,2)],
    ['tags','Tags',r=>tagHtml(r.tags)],
    ['net_gex','Net GEX',r=>money(r.net_gex)],
    ['total_abs_gex','Total GEX',r=>money(r.total_abs_gex)],
    ['total_vex','VEX',r=>money(r.total_vex)],
    ['call_oi','Call OI',r=>fmt(r.call_oi,0)],
    ['put_oi','Put OI',r=>fmt(r.put_oi,0)]
  ];
  if(MODE==='volume') return [
    ['strike','Strike',r=>fmt(r.strike,2)],
    ['tags','Tags',r=>tagHtml(r.tags)],
    ['total_volume','Volume',r=>compact(r.total_volume)+'<i class=volbar style="width:'+(VOLUME_MAX?Math.round(100*(r.total_volume||0)/VOLUME_MAX):0)+'%"></i>'],
    ['call_volume','Calls',r=>compact(r.call_volume)],
    ['put_volume','Puts',r=>compact(r.put_volume)],
    ['recent_volume',recentLabel(),r=>r.recent_volume==null?'-':'+'+compact(r.recent_volume)+'<i class=volbar style="width:'+(RECENT_MAX?Math.round(100*r.recent_volume/RECENT_MAX):0)+'%"></i>'],
    ['volume_oi_ratio','Vol/OI',r=>r.volume_oi_ratio==null?'-':fmt(r.volume_oi_ratio,1)+'x'],
    ['volume_gex','Vol GEX',r=>r.volume_gex==null?'-':r.volume_gex>=1e9?'$'+fmt(r.volume_gex/1e9,1)+'B':r.volume_gex>=1e6?'$'+fmt(r.volume_gex/1e6,0)+'M':'$'+fmt(r.volume_gex/1e3,0)+'K']
  ];
  return [
    ['strike','Strike',r=>fmt(r.strike,2)],
    ['tags','Tags',r=>tagHtml(r.tags)],
    ['net_gex','Net GEX',r=>money(r.net_gex)],
    ['total_abs_gex','Total GEX',r=>money(r.total_abs_gex)],
    ['call_gex','Call GEX',r=>money(r.call_gex)],
    ['put_gex','Put GEX',r=>money(r.put_gex)]
  ];
}
function heatMetric(r){
  if(MODE==='volume') return (Number(r.call_volume)||0)+(Number(r.put_volume)||0);
  if(MODE==='vex') return Math.abs(Number(r.total_vex)||0);
  if(MODE==='matrix') return Math.abs(Number(r.total_abs_gex)||0);
  return Math.abs(Number(r.net_gex)||0);
}
function heatStyle(r,maxMag){
  const mag=maxMag?Math.min(1,Math.max(0,heatMetric(r)/maxMag)):0;
  const a=mag>0?(0.018+0.56*Math.pow(mag,0.82)).toFixed(3):'0';
  const net=Number(r.net_gex)||0;
  const color=(MODE==='vex'||MODE==='volume')?'168,85,247':(net<0?'255,61,84':'168,85,247');
  return 'background-color:rgba('+color+','+a+');';
}
function renderRows(rows){
  rows=(rows||[]).slice().sort((a,b)=>Number(b.strike)-Number(a.strike));
  const spot=Number((DATA.levels||{}).spot), spotStrike=nearestSpotStrike(rows,spot), cols=matrixColumns();
  const maxMag=Math.max(0,...rows.map(heatMetric));
  VOLUME_MAX=Math.max(0,...rows.map(r=>Number(r.total_volume)||0));RECENT_MAX=Math.max(0,...rows.map(r=>Number(r.recent_volume)||0));
  document.getElementById('matrixHead').innerHTML='<tr>'+cols.map(([key,label])=>{
    const help=MATRIX_HEADER_HELP[key];
    return '<th'+(help?' title="'+esc(help)+'"':'')+'>'+label+'</th>';
  }).join('')+'</tr>';
  document.getElementById('rows').innerHTML=rows.map(r=>{
    let cls=['heat',r.zone||'', Number(r.strike)>spot?'above-spot':'below-spot', Number(r.strike)===Number(spotStrike)?'spot-row':''].join(' ');
    let tip=(r.tags||[]).length?' title="'+esc('Strike '+fmt(r.strike,2)+': '+(r.tags||[]).join(', '))+'"':'';
    let style=heatStyle(r,maxMag);
    return '<tr class="'+cls+'"'+tip+' data-spot="'+(Number(r.strike)===Number(spotStrike)?'1':'0')+'">'+cols.map(c=>'<td style="'+style+'">'+c[2](r)+'</td>').join('')+'</tr>';
  }).join('');
  if(CENTER_ON_SPOT){CENTER_ON_SPOT=false;setTimeout(()=>{let el=document.querySelector('#rows tr[data-spot="1"]'); if(el) el.scrollIntoView({block:'center'});}, 0);}
}
function selectedBars(){
  if(!DATA)return[];const daily=DATA.bars||[],intraday=DATA.intraday||{},raw=TF==='1d'?null:(intraday.bars||[]),live=TF==='1d'?null:intraday.live_bar;
  const liveKey=live?[live.timestamp,live.open,live.high,live.low,live.close].join('|'):'';
  const ext=TF!=='1d'&&INDICATORS.ext?(intraday.extended_bars||[]):null;
  if(SELECTED_BARS_CACHE&&SELECTED_BARS_CACHE.tf===TF&&SELECTED_BARS_CACHE.daily===daily&&SELECTED_BARS_CACHE.raw===raw&&SELECTED_BARS_CACHE.liveKey===liveKey&&SELECTED_BARS_CACHE.ext===ext)return SELECTED_BARS_CACHE.bars;
  if(TF==='1d'){const bars=daily.map(b=>({...b,forming:false}));SELECTED_BARS_CACHE={tf:TF,daily,raw,liveKey,ext,bars};return bars;}
  const source=(raw||[]).map(b=>({...b,forming:false})).concat((ext||[]).map(b=>({...b,forming:false})));
  if(live){const key=new Date(live.timestamp).getTime(),idx=source.findIndex(b=>new Date(b.timestamp).getTime()===key);if(idx>=0){source[idx]={...source[idx],high:Math.max(Number(source[idx].high),Number(live.high)),low:Math.min(Number(source[idx].low),Number(live.low)),close:Number(live.close),forming:true};}else source.push({...live});}
  source.sort((a,b)=>new Date(a.timestamp)-new Date(b.timestamp));
  const interval=Number(TF.replace('m',''))||1;if(interval===1){SELECTED_BARS_CACHE={tf:TF,daily,raw,liveKey,ext,bars:source};return source;}
  const groups=new Map(),ms=interval*60000;
  source.forEach(b=>{const stamp=new Date(b.timestamp).getTime(),bucket=Math.floor(stamp/ms)*ms,key=String(bucket);let g=groups.get(key);if(!g){g={timestamp:new Date(bucket).toISOString(),open:Number(b.open),high:Number(b.high),low:Number(b.low),close:Number(b.close),volume:Number(b.volume)||0,forming:!!b.forming,ext:!!b.ext};groups.set(key,g);}else{g.high=Math.max(g.high,Number(b.high));g.low=Math.min(g.low,Number(b.low));g.close=Number(b.close);g.volume+=Number(b.volume)||0;g.forming=g.forming||!!b.forming;}});
  const bars=Array.from(groups.values());SELECTED_BARS_CACHE={tf:TF,daily,raw,liveKey,ext,bars};return bars;
}
function smaSeries(values,period){
  const out=Array(values.length).fill(null);let sum=0,window=0;
  for(let i=0;i<values.length;i++){
    const value=values[i]==null?NaN:Number(values[i]);if(!Number.isFinite(value)){sum=0;window=0;continue;}
    sum+=value;window++;if(window>period){sum-=Number(values[i-period]);window--;}
    if(window===period)out[i]=sum/period;
  }
  return out;
}
function emaSeries(values,period){
  const out=Array(values.length).fill(null),alpha=2/(period+1);let seed=0,count=0,ema=null;
  for(let i=0;i<values.length;i++){
    const value=values[i]==null?NaN:Number(values[i]);if(!Number.isFinite(value)){seed=0;count=0;ema=null;continue;}
    if(ema===null){seed+=value;count++;if(count===period){ema=seed/period;out[i]=ema;}}
    else{ema=value*alpha+ema*(1-alpha);out[i]=ema;}
  }
  return out;
}
function rsiSeries(values,period=14){
  const out=Array(values.length).fill(null);let previous=null,gainSeed=0,lossSeed=0,count=0,avgGain=null,avgLoss=null;
  for(let i=0;i<values.length;i++){
    const value=values[i]==null?NaN:Number(values[i]);if(!Number.isFinite(value)){previous=null;gainSeed=0;lossSeed=0;count=0;avgGain=null;avgLoss=null;continue;}
    if(previous===null){previous=value;continue;}
    const delta=value-previous,gain=Math.max(0,delta),loss=Math.max(0,-delta);previous=value;
    if(avgGain===null){gainSeed+=gain;lossSeed+=loss;count++;if(count<period)continue;avgGain=gainSeed/period;avgLoss=lossSeed/period;}
    else{avgGain=((period-1)*avgGain+gain)/period;avgLoss=((period-1)*avgLoss+loss)/period;}
    out[i]=avgLoss===0?(avgGain===0?50:100):100-(100/(1+avgGain/avgLoss));
  }
  return out;
}
function macdSeries(values){
  const fast=emaSeries(values,12),slow=emaSeries(values,26),line=values.map((_,i)=>fast[i]===null||slow[i]===null?null:fast[i]-slow[i]);
  const signal=emaSeries(line,9),histogram=line.map((v,i)=>v===null||signal[i]===null?null:v-signal[i]);
  return{line,signal,histogram};
}
function sessionVwapSeries(bars){
  const out=Array(bars.length).fill(null);let session=null,pv=0,volume=0,firstVolumeBar=true;
  for(let i=0;i<bars.length;i++){
    const bar=bars[i],key=String(bar.timestamp).slice(0,10);
    if(key!==session){session=key;pv=0;volume=0;firstVolumeBar=true;}
    const v=Number(bar.volume),high=Number(bar.high),low=Number(bar.low),close=Number(bar.close);
    let isFirstVolumeBar=false;
    if(Number.isFinite(v)&&v>0&&Number.isFinite(high)&&Number.isFinite(low)&&Number.isFinite(close)){
      pv+=((high+low+close)/3)*v;volume+=v;
      if(firstVolumeBar){firstVolumeBar=false;isFirstVolumeBar=true;}
    }
    if(volume>0&&!isFirstVolumeBar)out[i]=pv/volume;
  }
  return out;
}
function intradayVwapForBars(bars){
  const source=DATA&&DATA.intraday&&DATA.intraday.bars||[],interval=Number(TF.replace('m',''))||1,step=interval*60000,first=bars[0]&&bars[0].timestamp,last=bars[bars.length-1]&&bars[bars.length-1].timestamp,cached=VWAP_SERIES_CACHE;
  if(cached&&cached.source===source&&cached.tf===TF&&cached.length===bars.length&&cached.first===first&&cached.last===last)return cached.values;
  const sourceValues=cached&&cached.source===source?cached.sourceValues:sessionVwapSeries(source);
  let sourceIndex=0,session=null,current=null;
  const values=bars.map(bar=>{
    const stamp=new Date(bar.timestamp).getTime(),key=String(bar.timestamp).slice(0,10);
    if(key!==session){session=key;current=null;}
    const bucketStart=Math.floor(stamp/step)*step,bucketLast=bucketStart+(interval-1)*60000;
    while(sourceIndex<source.length&&new Date(source[sourceIndex].timestamp).getTime()<=bucketLast){
      const sourceBar=source[sourceIndex],sourceKey=String(sourceBar.timestamp).slice(0,10);
      if(sourceKey===key)current=sourceValues[sourceIndex];
      sourceIndex++;
    }
    return current;
  });
  VWAP_SERIES_CACHE={source,sourceValues,tf:TF,length:bars.length,first,last,values};return values;
}
function onRegular(bars,compute){
  // Indicators never see thin extended-hours bars: compute on the regular session, null elsewhere.
  if(!bars.some(b=>b.ext))return compute(bars);
  const idx=[],reg=[];bars.forEach((b,i)=>{if(!b.ext){idx.push(i);reg.push(b);}});
  const expand=v=>{const out=Array(bars.length).fill(null);idx.forEach((i,k)=>{out[i]=v[k];});return out;};
  const r=compute(reg);if(Array.isArray(r))return expand(r);
  const out={};Object.keys(r).forEach(k=>{out[k]=Array.isArray(r[k])?expand(r[k]):r[k];});return out;
}
function activeOverlaySpecs(bars){
  const closes=bars.map(bar=>Number(bar.close)),specs=[];
  if(INDICATORS.vwap&&TF!=='1d')specs.push({name:'VWAP',values:onRegular(bars,intradayVwapForBars),color:INDICATOR_COLORS.vwap,width:2.2});
  Object.keys(INDICATORS.ma).forEach(period=>{if(INDICATORS.ma[period])specs.push({name:INDICATORS.maType+' '+period,values:onRegular(bars,b=>{const c=b.map(x=>Number(x.close));return INDICATORS.maType==='EMA'?emaSeries(c,Number(period)):smaSeries(c,Number(period));}),color:INDICATOR_COLORS[period],width:1.8});});
  return specs;
}
function indicatorSeriesFor(bars){
  const daily=DATA&&DATA.bars||[],intraday=DATA&&DATA.intraday||{},raw=TF==='1d'?null:(intraday.bars||[]),live=TF==='1d'?null:intraday.live_bar;
  const liveKey=live?[live.timestamp,live.close].join('|'):'',config=[INDICATORS.vwap,INDICATORS.maType,...Object.values(INDICATORS.ma),INDICATORS.rsi,INDICATORS.macd,INDICATORS.ext,bars.length].join('|');
  const cached=INDICATOR_SERIES_CACHE;
  if(cached&&cached.tf===TF&&cached.daily===daily&&cached.raw===raw&&cached.liveKey===liveKey&&cached.config===config)return cached;
  const closes=bars.map(bar=>Number(bar.close));
  INDICATOR_SERIES_CACHE={tf:TF,daily,raw,liveKey,config,overlays:activeOverlaySpecs(bars),rsi:INDICATORS.rsi?onRegular(bars,b=>rsiSeries(b.map(x=>Number(x.close)))):null,macd:INDICATORS.macd?onRegular(bars,b=>macdSeries(b.map(x=>Number(x.close)))):null};
  return INDICATOR_SERIES_CACHE;
}
function updateIndicatorControls(){
  document.getElementById('sessionIndicators').hidden=TF==='1d';
  const guide=document.getElementById('levelGuide');
  guide.hidden=TF!=='1d';
  if(guide.hidden)guide.open=false;
  const checked=[...document.querySelectorAll('[data-indicator]:checked,[data-ma]:checked')].filter(input=>!input.closest('[hidden]')),count=document.getElementById('indicatorCount');
  count.textContent=checked.length+' active';
  const bars=selectedBars(),maxPeriod=Math.max(0,...Object.keys(INDICATORS.ma).filter(period=>INDICATORS.ma[period]).map(Number));
  const note=document.getElementById('indicatorNote');let message='MA, RSI, and MACD periods count candles in the selected timeframe. IEX may omit quiet minutes; missing bars are not filled. Quote-sampled candles have no volume. VWAP uses 1m bar HLC3 × IEX trade volume, resets each ET session, and is sampled onto the selected intraday view. The view opens on the recent 390 1m/5m or 260 15m bars; scroll left for the full 30-day history, which indicator warmup also uses. Extended hours (dimmed candles) are consolidated SIP bars, 16 minutes delayed, for the last 5 sessions; indicators use regular-session bars only. Session levels: premarket 04:00-09:30 high/low of the current session (marked "so far" until complete, from 09:46) and the prior session\'s high, low and last-minute close.';
  if(TF==='1d')message='MA, RSI, and MACD periods count daily candles. Session VWAP is available on intraday charts.';
  if(maxPeriod&&bars.length<maxPeriod)message+=' '+TF+' currently has '+bars.length+' candles; '+INDICATORS.maType+' '+maxPeriod+' needs '+maxPeriod+' candles.';
  note.textContent=message;
  const legend=document.getElementById('seriesLegend'),items=[];
  if(INDICATORS.vwap&&TF!=='1d')items.push(['VWAP',INDICATOR_COLORS.vwap]);
  Object.keys(INDICATORS.ma).forEach(period=>{if(INDICATORS.ma[period])items.push([INDICATORS.maType+' '+period,INDICATOR_COLORS[period]]);});
  legend.innerHTML=items.map(item=>'<span><i style="background:'+item[1]+'"></i>'+item[0]+'</span>').join('');
}
/* ---- chart: TradingView Lightweight Charts v5 (vendored, UI/vendor) ----
   The library draws, pans, zooms and keeps the crosshair. This code feeds it the selected
   candles (the forming candle outlined cyan), the MA/VWAP overlays, RSI and MACD in their own
   panes on the same time axis, and the dealer levels, chain spot and live quote as price lines.
   Times: daily = UTC midnight of the session date. Intraday = New York wall-clock time written as if it were
   UTC (the library's documented time-zone method), so its day ticks fall at ET midnight, not at UTC
   midnight, which sits inside after-hours in winter. All labels therefore format in UTC. */
let LW=null;
const AX_HM=new Intl.DateTimeFormat('en-US',{timeZone:'UTC',hour:'2-digit',minute:'2-digit',hour12:false});
const AX_MD=new Intl.DateTimeFormat('en-US',{timeZone:'UTC',month:'2-digit',day:'2-digit'});
const UTC_MD=new Intl.DateTimeFormat('en-US',{timeZone:'UTC',month:'2-digit',day:'2-digit',year:'2-digit'});
const ET_PARTS=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',hourCycle:'h23',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'});
const ET_OFFSETS=new Map();
function etSeconds(ms){
  // Epoch ms -> New York wall clock as UTC seconds (offset cached per hour; no bars trade across a DST switch).
  const hour=Math.floor(ms/3600000);let off=ET_OFFSETS.get(hour);
  if(off===undefined){const p={};ET_PARTS.formatToParts(new Date(hour*3600000)).forEach(x=>{p[x.type]=x.value;});
    off=(Date.UTC(+p.year,+p.month-1,+p.day,+p.hour,+p.minute,+p.second)-hour*3600000)/1000;ET_OFFSETS.set(hour,off);}
  return Math.floor(ms/1000)+off;
}
function lwTime(bar){const t=String(bar.timestamp);return TF==='1d'?Date.parse(t.slice(0,10)+'T00:00:00Z')/1000:etSeconds(Date.parse(t));}
function timeLabel(t,withDate){const d=new Date(Number(t)*1000);if(TF==='1d')return UTC_MD.format(d);return withDate?AX_MD.format(d)+' '+AX_HM.format(d):AX_HM.format(d);}
function tickLabel(t,type){const d=new Date(Number(t)*1000);if(TF==='1d')return UTC_MD.format(d);return type<3?AX_MD.format(d):AX_HM.format(d);}
function ensureLW(){
  if(LW)return LW;const L=window.LightweightCharts;if(!L)return null;
  const chart=L.createChart(document.getElementById('chart'),{autoSize:true,
    layout:{background:{type:'solid',color:'#070911'},textColor:'#8791a5',fontFamily:'ui-monospace,monospace',fontSize:11,
            panes:{separatorColor:'#252d3e',separatorHoverColor:'rgba(168,85,247,.25)'}},
    grid:{vertLines:{color:C.grid},horzLines:{color:C.grid}},
    rightPriceScale:{borderColor:'#263143',scaleMargins:{top:0.14,bottom:0.06}},
    timeScale:{borderColor:'#263143',timeVisible:true,secondsVisible:false,rightOffset:4,tickMarkFormatter:tickLabel},
    localization:{timeFormatter:t=>timeLabel(t,true),priceFormatter:p=>fmt(p,2)},
    crosshair:{mode:L.CrosshairMode.Normal,vertLine:{color:'rgba(216,180,254,.45)',labelBackgroundColor:'#3b2a55'},
               horzLine:{color:'rgba(216,180,254,.65)',labelBackgroundColor:'#3b2a55'}}});
  const candles=chart.addSeries(L.CandlestickSeries,{upColor:C.purple,downColor:C.red,borderVisible:true,
    borderUpColor:C.purple,borderDownColor:C.red,wickUpColor:C.purple,wickDownColor:C.red,priceLineVisible:false,lastValueVisible:false,
    // The one price bubble is the LIVE/CHAIN line from syncLevels, so the candles do not add their own.
    // Keep dealer levels and the current price inside the price range, as before.
    autoscaleInfoProvider:orig=>{const r=orig(),ext=LW&&LW.extent;if(!r||!ext)return r;
      r.priceRange.minValue=Math.min(r.priceRange.minValue,ext.lo);r.priceRange.maxValue=Math.max(r.priceRange.maxValue,ext.hi);return r;}});
  chart.subscribeCrosshairMove(p=>{const el=document.getElementById('chartReadout');if(!el||!LW)return;
    const onPrice=p&&p.point&&(p.paneIndex===undefined||p.paneIndex===0),y=onPrice?candles.coordinateToPrice(p.point.y):null;
    LW.hovering=y!=null&&Number.isFinite(y);el.textContent=LW.hovering?'Y '+fmt(y,2):(liveQuote()?'LIVE '+fmt(liveQuote().price,2):'Price -');});
  LW={L,chart,candles,overlays:new Map(),levelLines:[],ind:{},indKey:null,dataKey:null,extent:null,hovering:false,fitNext:true};
  return LW;
}
function chartBars(){
  const bars=selectedBars();
  for(let i=1;i<bars.length;i++){if(lwTime(bars[i])<=lwTime(bars[i-1])){const seen=new Map();bars.forEach(b=>seen.set(lwTime(b),b));return [...seen.values()].sort((a,b)=>lwTime(a)-lwTime(b));}}
  return bars;
}
function candleData(bars){return bars.map(b=>{const d={time:lwTime(b),open:+b.open,high:+b.high,low:+b.low,close:+b.close};if(b.forming){d.borderColor='#6ee7ff';d.wickColor='#6ee7ff';}
  else if(b.ext){const c=+b.close>=+b.open?'rgba(168,85,247,.38)':'rgba(255,61,84,.38)';d.color=c;d.borderColor=c;d.wickColor=c;}return d;});}
function lineData(bars,values){
  // Blank points (extended hours) do not break a line in this library, and a point's color paints the segment
  // that starts at it (checked 2026-12-06), so the last point before each blank run is made transparent.
  const out=bars.map((b,i)=>{const v=values?values[i]:null;return v==null||!Number.isFinite(Number(v))?{time:lwTime(b)}:{time:lwTime(b),value:Number(v)};});
  let last=-1;out.forEach((p,i)=>{if(p.value===undefined)return;if(last>=0&&i>last+1)out[last].color='rgba(0,0,0,0)';last=i;});
  return out;
}
function syncCandles(bars){
  // The forming candle and a newly opened one go through update(); anything else replaces the data.
  const data=candleData(bars),key=(DATA&&DATA.symbol)+'|'+TF,prev=LW.dataKey,n=data.length;
  const extendsPrev=prev&&prev.key===key&&prev.n>0&&n>0&&data[0].time===prev.first&&(n===prev.n||n===prev.n+1)&&data[prev.n-1].time===prev.last;
  if(extendsPrev){if(n===prev.n+1)LW.candles.update(data[n-2]);LW.candles.update(data[n-1]);}else LW.candles.setData(data);
  LW.dataKey={key,n,first:n?data[0].time:null,last:n?data[n-1].time:null};
}
function syncOverlays(bars,overlays){
  const want=new Set(overlays.map(o=>o.name));
  LW.overlays.forEach((series,name)=>{if(!want.has(name)){LW.chart.removeSeries(series);LW.overlays.delete(name);}});
  overlays.forEach(o=>{let series=LW.overlays.get(o.name);
    if(!series){series=LW.chart.addSeries(LW.L.LineSeries,{color:o.color,lineWidth:2,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false},0);LW.overlays.set(o.name,series);}
    series.setData(lineData(bars,o.values));});
}
function syncIndicators(bars,series){
  const key=(INDICATORS.rsi?'R':'')+(INDICATORS.macd?'M':''),L=LW.L;
  if(LW.indKey!==key){
    Object.values(LW.ind).forEach(x=>{try{LW.chart.removeSeries(x);}catch(_){}});LW.ind={};
    while(LW.chart.panes().length>1)LW.chart.removePane(LW.chart.panes().length-1);
    let pane=1;
    if(INDICATORS.rsi){LW.ind.rsi=LW.chart.addSeries(L.LineSeries,{color:INDICATOR_COLORS.rsi,lineWidth:2,priceLineVisible:false,title:'RSI 14',
        autoscaleInfoProvider:()=>({priceRange:{minValue:0,maxValue:100}})},pane);
      [70,30].forEach(v=>LW.ind.rsi.createPriceLine({price:v,color:'rgba(168,85,247,.55)',lineWidth:1,lineStyle:L.LineStyle.Dashed,axisLabelVisible:true,title:''}));pane++;}
    if(INDICATORS.macd){LW.ind.hist=LW.chart.addSeries(L.HistogramSeries,{priceLineVisible:false,lastValueVisible:false},pane);
      LW.ind.hist.createPriceLine({price:0,color:'rgba(148,164,169,.45)',lineWidth:1,lineStyle:L.LineStyle.Solid,axisLabelVisible:false,title:''});
      LW.ind.macd=LW.chart.addSeries(L.LineSeries,{color:INDICATOR_COLORS.macd,lineWidth:2,priceLineVisible:false,title:'MACD'},pane);
      LW.ind.signal=LW.chart.addSeries(L.LineSeries,{color:INDICATOR_COLORS.signal,lineWidth:1,priceLineVisible:false,title:'Signal'},pane);}
    // Proportions, not pixels: price 4, RSI 1, MACD 1.3 (fixed heights were overridden at layout).
    const panes=LW.chart.panes();panes[0].setStretchFactor(4);if(panes[1])panes[1].setStretchFactor(INDICATORS.rsi?1:1.3);if(panes[2])panes[2].setStretchFactor(1.3);
    LW.indKey=key;
  }
  if(LW.ind.rsi)LW.ind.rsi.setData(lineData(bars,series.rsi));
  if(LW.ind.hist){const m=series.macd;
    LW.ind.hist.setData(bars.map((b,i)=>{const v=m.histogram[i];return v==null||!Number.isFinite(v)?{time:lwTime(b)}:{time:lwTime(b),value:v,color:v>=0?'rgba(49,209,124,.75)':'rgba(255,61,84,.75)'};}));
    LW.ind.macd.setData(lineData(bars,m.line));LW.ind.signal.setData(lineData(bars,m.signal));}
}
function magnetWidth(group){const s=Math.max(...group.map(x=>x.kind==='magnet'?(x.strength==null?1:x.strength):0));return s>=.7?3:s>=.45?2:1;}
function syncDayLines(bars){
  // Full-height bars on a hidden scale: brighter at each new ET date, fainter at the 09:30 open after premarket.
  const L=LW.L;
  if(!LW.dayLines){LW.dayLines=LW.chart.addSeries(L.HistogramSeries,{priceScaleId:'daylines',priceLineVisible:false,lastValueVisible:false,base:0},0);
    LW.chart.priceScale('daylines').applyOptions({scaleMargins:{top:0,bottom:0},visible:false});}
  const on=INDICATORS.dayLines&&TF!=='1d';let prevDay=null,prevExt=false;
  LW.dayLines.setData(bars.map(b=>{const t=lwTime(b),day=new Date(t*1000).toISOString().slice(0,10);let color=null;
    if(prevDay!==null&&day!==prevDay)color='rgba(216,180,254,.42)';
    else if(prevDay===day&&prevExt&&!b.ext)color='rgba(110,231,255,.22)';
    prevDay=day;prevExt=!!b.ext;return on&&color?{time:t,value:1,color}:{time:t};}));
}
function sessionLevelList(){
  const s=DATA?.intraday?.session_levels;if(!s)return[];
  const partial=s.premarket_complete?'':' (so far)',out=[];
  const forming=s.opening_range_complete?'':' (forming)';
  [['premarket_high','PM High'+partial],['premarket_low','PM Low'+partial],['prior_high','Prev High'],['prior_low','Prev Low'],['prior_close','Prev Close'],
   ['opening_range_high','OR High'+forming],['opening_range_low','OR Low'+forming]]
    .forEach(([k,label])=>{const v=levelPrice(s[k]);if(v!=null)out.push({key:k,label,price:v,kind:'session'});});
  const atr=Number(s.atr14),spot=currentPrice();
  if(LEVEL_CATEGORIES.get('round').checked&&atr>0&&Number.isFinite(spot)){
    // Same family as the ES confluence study: the nice step nearest 0.3 ATR (SPY: $5), within 1 ATR of price.
    const step=[0.5,1,2.5,5,10,25,50,100,250].find(x=>x>=0.3*atr)||250;
    for(let v=Math.ceil((spot-atr)/step)*step;v<=spot+atr;v+=step)out.push({key:'round',label:'Round '+fmt(v,2),price:v,kind:'round'});}
  return out;
}
const OPTION_LAYER=new Set(['floor','ceiling','magnet','flip']);  // the study's options layer: walls, flip, magnets
const DOTTED_LEVELS=new Set(['session','round','dailyRange','support','resistance']);
function markConfluence(levels){
  // A chart level (session / round) within 0.10 ATR14 of an options level, the band the ES study used.
  const atr=Number(((DATA&&DATA.intraday||{}).session_levels||{}).atr14),band=0.10*atr,pairs=[];
  if(!INDICATORS.confluence||!(band>0))return {levels,pairs,band:null};
  const chart=levels.filter(l=>l.kind==='session'||l.kind==='round'),opts=levels.filter(l=>OPTION_LAYER.has(l.kind));
  chart.forEach(c=>opts.forEach(o=>{const d=Math.abs(c.price-o.price);if(d<=band){c.conf=true;o.conf=true;pairs.push({chart:c,option:o,atr:d/atr});}}));
  return {levels,pairs,band};
}
function groupLevels(levels){
  const groups=new Map();
  levels.forEach(l=>{const k=Number(l.price).toFixed(4);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(l);});
  return groups;
}
function syncLevels(levels,chainSpot,quote){
  LW.levelLines.forEach(l=>LW.candles.removePriceLine(l));LW.levelLines=[];const L=LW.L;
  groupLevels(levels).forEach(g=>{const l=g[0],magnet=g.some(x=>x.kind==='magnet');
    const conf=g.some(x=>x.conf);
    LW.levelLines.push(LW.candles.createPriceLine({price:Number(l.price),color:C[magnet?'magnet':l.kind]||C.magnet,lineWidth:conf?3:magnet?magnetWidth(g):(['round','dailyRange','support','resistance','dailyGex'].includes(l.kind)?1:2),
      lineStyle:l.kind==='flip'||l.kind==='dailyGex'?L.LineStyle.Dashed:l.kind==='volume'&&!magnet?L.LineStyle.LargeDashed:g.every(x=>DOTTED_LEVELS.has(x.kind))?L.LineStyle.Dotted:L.LineStyle.Solid,axisLabelVisible:true,title:(conf?'◆ ':'')+g.map(x=>x.label).join(' · ')}));});
  // One current-price line, the same value as currentPrice(): the live IEX midpoint, else the chain's spot.
  if(quote)LW.levelLines.push(LW.candles.createPriceLine({price:Number(quote.price),color:'#6ee7ff',lineWidth:1,lineStyle:L.LineStyle.Dotted,axisLabelVisible:true,title:'LIVE'}));
  else if(Number.isFinite(chainSpot))LW.levelLines.push(LW.candles.createPriceLine({price:chainSpot,color:'rgba(255,255,255,.55)',lineWidth:1,lineStyle:L.LineStyle.Dashed,axisLabelVisible:true,title:'CHAIN'}));
}
function drawChart(){
  const lw=ensureLW(),empty=document.getElementById('chartEmpty');
  if(!lw){empty.hidden=false;empty.textContent='Chart library did not load.';return;}
  const bars=chartBars(),levels=markConfluence(visibleChartLevels()).levels,chainSpot=levelPrice(DATA.levels?.spot),quote=liveQuote();
  empty.hidden=bars.length>0;if(!bars.length)empty.textContent=TF==='1d'?'No local daily bars found':'No recent IEX minute bars returned';
  const ext=[...levels.map(l=>Number(l.price)),quote?Number(quote.price):chainSpot].filter(Number.isFinite);
  lw.extent=ext.length?{lo:Math.min(...ext),hi:Math.max(...ext)}:null;
  syncCandles(bars);syncDayLines(bars);
  const series=indicatorSeriesFor(bars);
  syncOverlays(bars,series.overlays);syncIndicators(bars,series);syncLevels(levels,chainSpot,quote);syncMarkers();
  if(lw.fitNext&&bars.length){const win=TF==='1d'?bars.length:(TF==='15m'?260:(TF==='1m'&&INDICATORS.ext?720:390));
    lw.chart.timeScale().setVisibleLogicalRange({from:Math.max(0,bars.length-win),to:bars.length+3});
    lw.chart.priceScale('right').applyOptions({autoScale:true});lw.fitNext=false;}
  const freshness=document.getElementById('chartFresh'),intraday=DATA.intraday||{};freshness.textContent=TF==='1d'?'DAILY':quote?'IEX LIVE • '+etTime(quote.timestamp):intraday.quote_error||intraday.bars_error||intraday.error?'IEX UNAVAILABLE':'IEX STALE';
  if(!lw.hovering)document.getElementById('chartReadout').textContent=quote?'LIVE '+fmt(quote.price,2):'Price -';
}
function setMode(mode){
  MODE=mode;CENTER_ON_SPOT=true;
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('hot',b.dataset.mode===MODE));
  if(DATA) renderAll();
}
function setScope(scope){
  SCOPE=scope;
  document.querySelectorAll('[data-scope]').forEach(b=>b.classList.toggle('hot',b.dataset.scope===SCOPE));
  const custom=SCOPE.startsWith('custom:'),chip=document.getElementById('customScope');
  chip.classList.toggle('hot',custom);chip.textContent=custom?scopeName(SCOPE):'Custom Range';
  document.getElementById('expiryRange').open=false;
  load();
}
function resetView(redraw=true){const lw=ensureLW();if(lw)lw.fitNext=true;if(redraw&&DATA)drawChart();}
function bindChartInteractions(){
  // Pan, zoom (wheel, drag, price-axis drag) and the crosshair come from Lightweight Charts.
  const el=document.getElementById('chart');
  el.addEventListener('dblclick',()=>resetView());
  el.addEventListener('mouseleave',()=>{if(LW)LW.hovering=false;const r=document.getElementById('chartReadout');if(r)r.textContent=liveQuote()?'LIVE '+fmt(liveQuote().price,2):'Price -';});
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
document.querySelectorAll('[data-scope]').forEach(b=>b.onclick=()=>setScope(b.dataset.scope));
const expiryForm=document.getElementById('expiryForm'),minDte=document.getElementById('minDte'),maxDte=document.getElementById('maxDte');
expiryForm.addEventListener('input',()=>maxDte.setCustomValidity(''));
expiryForm.addEventListener('submit',event=>{
  event.preventDefault();
  if(minDte.valueAsNumber>maxDte.valueAsNumber){maxDte.setCustomValidity('Max DTE must be at least Min DTE.');maxDte.reportValidity();return;}
  setScope('custom:'+minDte.valueAsNumber+':'+maxDte.valueAsNumber);
});
document.querySelectorAll('[data-tf]').forEach(b=>b.onclick=()=>setTimeframe(b.dataset.tf));
LEVEL_CATEGORIES.forEach(input=>input.addEventListener('change',redrawLevels));
document.getElementById('showLevels').onclick=()=>setAllLevels(true);
document.getElementById('hideLevels').onclick=()=>setAllLevels(false);
document.getElementById('individualLevels').addEventListener('change',({target})=>{
  const id=target.dataset.levelId;
  if(!id)return;
  if(target.checked)HIDDEN_LEVELS.delete(id);else HIDDEN_LEVELS.add(id);
  redrawLevels();
});
document.querySelectorAll('[data-indicator]').forEach(input=>input.addEventListener('change',()=>{INDICATORS[input.dataset.indicator]=input.checked;updateIndicatorControls();if(DATA){renderInsight();drawChart();}}));
document.querySelectorAll('[data-ma]').forEach(input=>input.addEventListener('change',()=>{INDICATORS.ma[input.dataset.ma]=input.checked;updateIndicatorControls();if(DATA)drawChart();}));
document.getElementById('maType').addEventListener('change',event=>{INDICATORS.maType=event.target.value;updateIndicatorControls();if(DATA)drawChart();});
document.getElementById('resetView').onclick=()=>resetView(true);
document.getElementById('load').onclick=load;document.getElementById('symbol').addEventListener('keydown',e=>{if(e.key==='Enter')load();});window.addEventListener('resize',()=>DATA&&drawChart());bindChartInteractions();bindTape();setTimeframe('1m');{const q=new URLSearchParams(location.search).get('symbol');if(q)document.getElementById('symbol').value=q.trim().toUpperCase().slice(0,12);}load();setInterval(()=>refreshIntraday(true),10000);setInterval(refreshChain,CHAIN_REFRESH_MS);
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&Date.now()-LAST_CHAIN_FETCH>=CHAIN_REFRESH_MS)refreshChain();});
</script></body></html>""".replace("__THEME_LINK__", THEME_LINK).replace("__CHARTLIB__", CHART_LIB_SCRIPT).replace("__NAV_HTML__", NAV_HTML)


class AmethystHTTPServer(ThreadingHTTPServer):
    app: AmethystDashboardApp


class AmethystHandler(BaseHTTPRequestHandler):
    server_version = "CynolycusAmethyst/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
        if self.path.startswith("/api/"):
            return
        super().log_message(fmt, *args)

    def _app(self) -> AmethystDashboardApp:
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, body: bytes, status=HTTPStatus.OK, ctype="application/json; charset=utf-8") -> None:
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _send_json(self, payload: Any, status=HTTPStatus.OK) -> None:
        self._send(json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8"), status=status)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html", "/amethyst"}:
            self._send(_PAGE.encode("utf-8"), ctype="text/html; charset=utf-8")
            return
        if parsed.path == "/static/cynolycus_theme.css":
            serve_theme_css(self)
            return
        if parsed.path == CHART_LIB_URL:
            serve_chart_lib(self)
            return
        if parsed.path == "/api/state":
            self._send_json(self._app().state())
            return
        if parsed.path == "/api/intraday":
            params = parse_qs(parsed.query)
            try:
                include_bars = (params.get("include_bars") or ["true"])[0].strip().lower() not in {"0", "false", "no"}
                payload = self._app().intraday(
                    symbol=(params.get("symbol") or ["SPY"])[0], include_bars=include_bars
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/daily_flow":
            params = {key: values[0] for key, values in parse_qs(parsed.query).items()}
            try:
                payload = self._app().daily_flow(params)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/live_flow":
            params = {key: values[0] for key, values in parse_qs(parsed.query).items()}
            try:
                payload = self._app().live_flow(params)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/flow":
            params = {key: values[0] for key, values in parse_qs(parsed.query).items()}
            try:
                payload = self._app().flow(params)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/view":
            params = parse_qs(parsed.query)
            try:
                payload = self._app().view(
                    symbol=(params.get("symbol") or ["SPY"])[0],
                    days=int((params.get("days") or ["260"])[0]),
                    expiration_scope=(params.get("scope") or ["daily_week"])[0],
                    window_pct=float((params.get("window_pct") or ["0.50"])[0]),
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(payload)
            return
        self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)


def make_server(host: str, port: int, app: AmethystDashboardApp) -> AmethystHTTPServer:
    srv = AmethystHTTPServer((host, port), AmethystHandler)
    srv.daemon_threads = True
    srv.app = app
    return srv


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run the Amethyst dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()

    server = make_server(args.host, args.port, AmethystDashboardApp())
    logger.info("Amethyst dashboard: http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
