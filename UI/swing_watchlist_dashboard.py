"""Swing Watchlist page: swing setups among the 100 most-traded stocks plus the user's watched names, and
alerts when a watched name starts climbing on volume or news.

Read-only toward brokers: no orders, no broker calls. Sources are local files (see
``core/swing_watchlist/scan.py``): the shared daily bar cache, the Schwab minute-bar collector for
today's forming bar, the universe file, the Yahoo earnings calendar, the module decision archive, the SIP
research daily cache (pre-2026-06 liquidity only) and the intraday news ledger (watch-note alerts only).

The only writes: the user's watch notes, their images and ready/alert events under Data/personal/swing_watch/
(gitignored),
and one immutable scan record per completed session under Data/research/swing_watchlist/scans/ so the
lists can be scored against what happened later.

The rules are a triage screen, not a tested edge: research/swing_watchlist_2026-12-18/README.md.

Like the personal page, requests need a loopback Host header (the gateway sends one) and writes need a
JSON body, which blocks cross-site form posts.

Endpoints:
  GET  /                      page
  GET  /api/state             status for the hub/nav
  GET  /api/scan?as_of=       ranked lists for a session (default: today, forming bar during the session)
  GET  /api/chart?ticker=&as_of=&hindsight=1   daily candles, EMAs, setup plan; hindsight adds later bars
  GET  /api/lookup?ticker=&as_of=              one name's setup states and plan
  GET  /api/dossier?ticker=&as_of=             one name, every source: module verdicts and bot orders, options
                                               levels, day/swing level ladder, peer and market confirmation
  GET  /api/board?as_of=      your watched tickers x modules (compact dossier rows)
  GET  /api/watch             the user's notes, each checked against the latest session
  GET  /api/image?name=       an attached image
  POST /api/watch             add a note {ticker, note, setup, level, level_dir, sessions, images:[{type,data}]}
  POST /api/watch/update      {id, status|note|setup|extend|level|level_dir|images}
  POST /api/watch/delete      {id}
"""
from __future__ import annotations

import json
import logging
import math
import sys
import threading
import time as _time
from collections import OrderedDict
from datetime import date, datetime, time, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from core.calendar import is_trading_day, session_close_time
from core.swing_watchlist import dossier as D
from core.swing_watchlist import scan as S
from core.swing_watchlist import watch_items as W
from core.swing_watchlist.setups import RULES, STATES_ACTIVE, compute_features, trade_plan
from UI.ui_chrome import CHART_LIB_SCRIPT, CHART_LIB_URL, NAV_HTML, THEME_LINK, serve_chart_lib, serve_theme_css

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8782
PAGE_PATH = Path(__file__).resolve().parent / "swing_watchlist_static" / "swing_watchlist.html"
MAX_BODY = 16_384
MAX_WATCH_BODY = 24 * 1024 * 1024   # up to four 4 MB images, base64
_LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
CHART_SESSIONS = 200
HINDSIGHT_SESSIONS = 30
REPLAY_CACHE = 6


def render_page() -> bytes:
    page = PAGE_PATH.read_text(encoding="utf-8")
    return (page.replace("__THEME__", THEME_LINK).replace("__NAV__", NAV_HTML)
            .replace("__CHARTLIB__", CHART_LIB_SCRIPT).encode("utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


def _load_events():
    from signals.events.yahoo_earnings import load_yahoo_earnings

    return load_yahoo_earnings()


def _load_orders() -> pd.DataFrame | None:
    from core.decision_state_archive import decision_orders

    return decision_orders()


class SwingWatchlistApp:
    def __init__(self, *, bars_dir: Path = S.BARS_DIR, universe_csv: Path = S.UNIVERSE_CSV,
                 collector_root: Path = S.COLLECTOR_ROOT, store: W.WatchStore | None = None,
                 events_loader: Callable[[], pd.DataFrame | None] = _load_events, archive_root: Path | None = None,
                 scan_log_dir: Path | None = S.SCAN_LOG_DIR, clock: Callable[[], datetime] | None = None,
                 load_n: int = S.LOAD_N, refresh_s: float = 300.0, poll_s: float = 30.0,
                 personal_bars: Callable[[str, datetime], pd.DataFrame | None] | None = None,
                 modules: bool = True, sip_dirs: tuple[Path, ...] | None = None, fund_table: Path | None = S.FUND_TABLE,
                 news_path: Path | None = S.NEWS_LIVE,
                 trading_universe: Path | None = REPO / "strategies" / "multi_ticker_swing" / "config" / "trading_universe.json",
                 dealer_root: Path | None = D.DEALER_ROOT, snapshot_root: Path = D.SNAPSHOT_ROOT,
                 orders_loader: Callable[[], pd.DataFrame | None] | None = _load_orders) -> None:
        self.bars_dir, self.universe_csv, self.collector_root = Path(bars_dir), Path(universe_csv), Path(collector_root)
        self.store = store or W.WatchStore()
        self._events_loader, self.archive_root, self.scan_log_dir = events_loader, archive_root, scan_log_dir
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.load_n, self.refresh_s, self.poll_s, self.modules = load_n, refresh_s, poll_s, modules
        self._personal_bars = personal_bars if personal_bars is not None else _personal_bars
        self.sip_dirs, self.fund_table, self.news_path, self.trading_universe = sip_dirs, fund_table, news_path, trading_universe
        self.dealer_root, self._orders_loader = dealer_root, orders_loader
        self._archive = D.ArchiveIndex(archive_root)
        self._snaps = D.SnapshotReader(snapshot_root)
        self._orders: tuple[float, pd.DataFrame | None] | None = None
        self.funds: frozenset[str] = frozenset()
        self.news_covered: set[str] = set()
        self._news: tuple[float, pd.DataFrame | None] | None = None
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self.panel: S.BarPanel | None = None
        self.universe: pd.DataFrame | None = None
        self._bars_stamp: float | None = None
        self._events: pd.DataFrame | None = None
        self._events_day: date | None = None
        self._curve: tuple[date, np.ndarray | None] | None = None
        self._forming: S.Forming | None = None
        self._forming_as_of: date | None = None
        self._live: dict | None = None
        self._live_key: tuple | None = None
        self._live_at: float = 0.0
        self._replays: OrderedDict[tuple, dict] = OrderedDict()
        self._status: dict[str, Any] = {"state": "starting", "error": None, "loaded_at": None, "scanned_at": None}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="swing-watchlist")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception as exc:  # noqa: BLE001 - keep the page alive and show the error
                logger.exception("swing watchlist refresh failed")
                with self._lock:
                    self._status.update(state="error" if self._live is None else "stale", error=str(exc))
            self._stop.wait(self.poll_s)

    def _bars_on_disk(self) -> float | None:
        spy = self.bars_dir / "SPY.parquet"
        return spy.stat().st_mtime if spy.exists() else None

    def ensure_loaded(self) -> None:
        stamp = self._bars_on_disk()
        if self.panel is not None and stamp == self._bars_stamp:
            return
        with self._lock:
            self._status["state"] = "loading" if self.panel is None else self._status["state"]
        universe = S.load_universe(self.universe_csv)
        funds = S.fund_symbols(universe, self.fund_table)
        names = S.liquid_tickers(universe, self.load_n, exclude=funds)
        panel = S.BarPanel.load(list(dict.fromkeys(names + self._watched())), self.bars_dir, sip_dirs=self.sip_dirs)
        if "SPY" not in panel.frames:
            raise RuntimeError(f"SPY missing from {self.bars_dir}: cannot date sessions")
        covered = set(universe.index[universe["is_eligible"].astype(bool)])
        if self.trading_universe is not None and Path(self.trading_universe).exists():
            try:
                tu = json.loads(Path(self.trading_universe).read_text())
                covered |= {str(t).upper() for t in (tu.keys() if isinstance(tu, dict) else tu)}
            except (ValueError, OSError) as exc:
                logger.warning("swing watchlist: trading universe unreadable: %s", exc)
        with self._lock:
            self.panel, self.universe, self._bars_stamp = panel, universe, stamp
            self.funds, self.news_covered = funds, covered
            self._replays.clear()
            self._live_key = None
            self._status.update(loaded_at=self._clock().isoformat(), names=len(panel.frames))
        logger.info("swing watchlist: %d names loaded through %s", len(panel.frames), panel.last_session)

    def _watched(self) -> list[str]:
        return list(dict.fromkeys(i["ticker"] for i in self.store.items() if i.get("status") == "active"))

    def _news_frame(self) -> pd.DataFrame | None:
        """The intraday news ledger, re-read only when the poller has written to it."""
        if self.news_path is None or not Path(self.news_path).exists():
            return None
        stamp = Path(self.news_path).stat().st_mtime
        if self._news is None or self._news[0] != stamp:
            try:
                self._news = (stamp, S.load_live_news(self.news_path))
            except Exception as exc:  # noqa: BLE001 - news is one of two alert inputs; volume still works
                logger.warning("swing watchlist: news ledger unreadable: %s", exc)
                self._news = (stamp, None)
        return self._news[1]

    def _events_today(self) -> pd.DataFrame | None:
        today = self._clock().astimezone(S.ET).date()
        if self._events_day != today:
            try:
                self._events = self._events_loader()
            except Exception as exc:  # noqa: BLE001 - earnings are context only
                logger.warning("swing watchlist: earnings calendar unavailable: %s", exc)
                self._events = None
            self._events_day = today
        return self._events

    def live_target(self, now: datetime) -> tuple[date, S.Forming | None]:
        """The session the live view shows, and today's forming bar when the cache does not have today."""
        assert self.panel is not None
        today = now.astimezone(S.ET).date()
        last = self.panel.last_session
        if is_trading_day(today) and last is not None and last < today and now.astimezone(S.ET).time() >= time(9, 31):
            if self._curve is None or self._curve[0] != today:
                self._curve = (today, S.volume_curve(self.collector_root, today))
            forming = S.build_forming(today, now, self.collector_root, self._curve[1])
            if forming is not None:
                return today, forming
        return last, None

    def refresh(self, force: bool = False) -> dict:
        """One poll: rebuild today's forming bar, check watch notes on it (alerts every poll), and re-scan the
        lists when the session or watch list changed or the last scan is ``refresh_s`` old."""
        self.ensure_loaded()
        now = self._clock()
        as_of, forming = self.live_target(now)
        with self._lock:
            self._forming, self._forming_as_of = forming, as_of
        watched = tuple(sorted(self._watched()))
        for t in watched:
            self._ensure_ticker(t)
        key = (as_of.isoformat(), forming is not None, forming.complete if forming else None, watched)
        stale = _time.monotonic() - self._live_at >= self.refresh_s
        if force or self._live is None or key != self._live_key or (forming is not None and stale):
            payload = self._scan(as_of, forming, now)
            with self._lock:
                self._live, self._live_key, self._live_at = payload, key, _time.monotonic()
                self._status.update(state="ready", error=None, scanned_at=now.isoformat(), as_of=as_of.isoformat(),
                                    basis=payload["basis"])
            if self.scan_log_dir is not None:
                try:
                    S.write_scan_log(payload, now, self.scan_log_dir)
                except Exception as exc:  # noqa: BLE001 - the record is best effort, the page is not
                    logger.warning("swing watchlist: scan log not written: %s", exc)
        self._check_watch(as_of, forming, now)
        if self.modules:
            try:   # keep the module index current (reads only partitions it has not seen)
                self._archive.frames(as_of, S.session_cutoff(as_of, now))
            except Exception as exc:  # noqa: BLE001 - context only
                logger.warning("swing watchlist: module index refresh failed: %s", exc)
        with self._lock:
            self._status["checked_at"] = now.isoformat()
        return self._live

    def _scan(self, as_of: date, forming: S.Forming | None, now: datetime) -> dict:
        with self._scan_lock:
            payload = S.scan_session(self.panel, as_of, forming=forming, include=self._watched(), funds=self.funds)
            S.attach_context(payload, self.panel, self.universe, events=self._events_today(), now=now,
                             archive_root=self.archive_root, modules=self.modules)
        payload["generated_at"] = now.isoformat()
        return payload

    # ---------------------------------------------------------------- reads
    def state(self) -> dict:
        with self._lock:
            st = dict(self._status)
            live = self._live
        out = {"config": {"mode": "personal", "tradeable": False, "read_only": True}, **st}
        if live:
            out.update(n_top=len(live["top"]), n_setting_up=len(live["setting_up"]))
        try:
            items = self.watch()["items"]
            out["n_ready"] = sum(1 for i in items if i["eval"]["status"] == "ready")
            out["n_moving"] = sum(1 for i in items if i.get("moving"))
        except Exception:  # noqa: BLE001 - nav status must not fail
            out["n_ready"] = out["n_moving"] = None
        return out

    def _as_of(self, raw: str | None) -> date | None:
        if not raw:
            return None
        d = date.fromisoformat(raw)
        if d > self._clock().astimezone(S.ET).date():
            raise ValueError("as_of is in the future")
        return d

    def scan(self, as_of_raw: str | None = None) -> dict:
        if self.panel is None:
            with self._lock:
                return {"status": dict(self._status), "warming": True}
        as_of = self._as_of(as_of_raw)
        live = self._live
        if as_of is None or (live and as_of.isoformat() == live["as_of"]):
            if live is None:
                live = self.refresh()
            with self._lock:
                return {**live, "status": dict(self._status), "live": True}
        if not is_trading_day(as_of):
            raise ValueError(f"{as_of} is not a trading day")
        key = (as_of.isoformat(), tuple(sorted(self._watched())))
        with self._lock:
            hit = self._replays.get(key)
        if hit is None:
            hit = self._scan(as_of, None, self._clock())
            with self._lock:
                self._replays[key] = hit
                while len(self._replays) > REPLAY_CACHE:
                    self._replays.popitem(last=False)
        with self._lock:
            return {**hit, "status": dict(self._status), "live": False}

    def _ensure_ticker(self, ticker: str) -> bool:
        """Make sure the panel holds ``ticker``: the shared cache first, else the personal adjusted-bar fetch."""
        assert self.panel is not None
        if ticker in self.panel.frames:
            return True
        path = self.bars_dir / f"{ticker}.parquet"
        df = S.read_daily(path) if path.exists() else None
        if df is None:
            df = self._personal_bars(ticker, self._clock())
        if df is None or not len(df):
            return False
        self.panel.add(ticker, df)
        return True

    def _view_date(self, as_of_raw: str | None) -> tuple[date, S.Forming | None]:
        as_of = self._as_of(as_of_raw)
        live_as_of = self._forming_as_of or (date.fromisoformat(self._live["as_of"]) if self._live else self.panel.last_session)
        if as_of is None or as_of == live_as_of:
            return live_as_of, self._forming
        return as_of, None

    def lookup(self, ticker: str, as_of_raw: str | None = None) -> dict:
        self._require_panel()
        t = W.normalize_ticker(ticker)
        as_of, forming = self._view_date(as_of_raw)
        if not self._ensure_ticker(t):
            raise LookupError(f"no daily bars for {t}")
        ev = S.evaluate_ticker(self.panel, t, as_of, forming)
        if ev is None:
            raise LookupError(f"{t} has no bar on {as_of}")
        ev["themes"] = S.themes_of(self.universe, t)
        return ev

    def chart(self, ticker: str, as_of_raw: str | None = None, hindsight: bool = False) -> dict:
        self._require_panel()
        t = W.normalize_ticker(ticker)
        as_of, forming = self._view_date(as_of_raw)
        if not self._ensure_ticker(t):
            raise LookupError(f"no daily bars for {t}")
        h = S.history(self.panel, t, as_of, forming)
        if h is None:
            raise LookupError(f"{t} has no bar on {as_of}")
        f = compute_features(h)
        tail = f.iloc[-CHART_SESSIONS:]
        day = lambda ts: pd.Timestamp(ts).date().isoformat()  # noqa: E731

        def line(col: str, frame: pd.DataFrame) -> list[dict]:
            return [{"time": day(i), "value": float(v)} for i, v in frame[col].items() if np.isfinite(v)]

        out: dict[str, Any] = {
            "ticker": t, "as_of": as_of.isoformat(), "provisional": bool(forming and forming.day == as_of and t in forming.bars.index),
            "candles": [{"time": day(i), "open": r.open, "high": r.high, "low": r.low, "close": r.close}
                        for i, r in tail.iterrows()],
            "volume": [{"time": day(i), "value": float(r.volume)} for i, r in tail.iterrows()],
            "ema20": line("ema20", tail), "ema50": line("ema50", tail), "ema200": line("ema200", tail),
            "themes": S.themes_of(self.universe, t),
        }
        tpos = len(f) - 1
        plans = {}
        for fam in ("pivot", "cont"):
            state = f[f"{fam}_state"].iat[tpos]
            k = int(f[f"{fam}_tpos"].iat[tpos])
            if state in STATES_ACTIVE or state in ("pending", "extended"):
                plan = trade_plan(f, tpos, fam, RULES) if state in STATES_ACTIVE else None
                plans[fam] = {"state": state, "trigger_date": day(f.index[k]) if k >= 0 else None,
                              "kind": "pivot" if fam == "pivot" else f["cont_kind"].iat[tpos],
                              "plan": S._plan_json(plan)}
        out["setups"] = plans
        if hindsight:
            later = self.panel.frames[t].loc[pd.Timestamp(as_of) + pd.Timedelta(days=1):].iloc[:HINDSIGHT_SESSIONS]
            out["after"] = [{"time": day(i), "open": r.open, "high": r.high, "low": r.low, "close": r.close}
                            for i, r in later.iterrows()]
        return out

    def _require_panel(self) -> None:
        if self.panel is None:
            raise LookupError("still loading daily bars, try again in a few seconds")

    # ---------------------------------------------------------------- dossier (ticker first)
    def _orders_frame(self) -> pd.DataFrame | None:
        """Every order the bot placed with its fills (``decision_orders``), re-read at most once a minute."""
        if self._orders_loader is None:
            return None
        if self._orders is None or _time.monotonic() - self._orders[0] > 60:
            try:
                self._orders = (_time.monotonic(), self._orders_loader())
            except Exception as exc:  # noqa: BLE001 - context only
                logger.warning("swing watchlist: order journal unreadable: %s", exc)
                self._orders = (_time.monotonic(), None)
        return self._orders[1]

    def _minute_bars(self, ticker: str, day: date) -> pd.DataFrame | None:
        """One name's 1-minute bars (extended hours included) from the Schwab collector, when it has that day."""
        d = self.collector_root / day.isoformat()
        if not d.is_dir():
            return None
        from scripts.stream_recorder.minute_bars import read_bars

        bars = read_bars(d)
        return bars[bars["symbol"] == ticker] if len(bars) else None

    def _bar_states(self, tickers: list[str], as_of: date, forming: S.Forming | None) -> dict[str, dict | None]:
        """Position in today's range per name: the forming bar during the session, else the daily bar."""
        out: dict[str, dict | None] = {}
        live = forming is not None and forming.day == as_of
        for t in tickers:
            df = self.panel.frames.get(t)
            if df is None:
                continue
            past = df.loc[: pd.Timestamp(as_of) - pd.Timedelta(days=1)]
            prev = float(past["close"].iat[-1]) if len(past) else None
            if live and t in forming.bars.index:
                r = forming.bars.loc[t]
            elif pd.Timestamp(as_of) in df.index:
                r = df.loc[pd.Timestamp(as_of)]
            else:
                continue
            out[t] = D.bar_state(float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), prev)
        return out

    def _peers(self, ticker: str, as_of: date, forming: S.Forming | None, detail: bool = True) -> dict:
        candidates = set(self.panel.frames) - set(self.funds)
        themes, peers = D.theme_peers(self.universe, ticker, candidates)
        out = D.confirmation(self._bar_states([ticker, *peers, "SPY", "QQQ", "IWM"], as_of, forming), peers)
        out["themes"] = [x.replace("_", " ") for x in themes]
        out["live"] = bool(forming is not None and forming.day == as_of and not forming.complete)
        if not detail:
            out.pop("peers", None)
        return out

    def dossier(self, ticker: str, as_of_raw: str | None = None) -> dict:
        """Everything the bot has on one name at a session, as known by the cutoff (now when live)."""
        self._require_panel()
        t = W.normalize_ticker(ticker)
        as_of, forming = self._view_date(as_of_raw)
        if not self._ensure_ticker(t):
            raise LookupError(f"no daily bars for {t}")
        h = S.history(self.panel, t, as_of, forming)
        if h is None or len(h) < 30:
            raise LookupError(f"{t} has no bar on {as_of}")
        now = self._clock()
        cutoff = S.session_cutoff(as_of, now)
        ev = S.evaluate_ticker(self.panel, t, as_of, forming)
        levels = D.price_levels(h, compute_features(h))
        minute = D.minute_levels(self._minute_bars(t, as_of), as_of)
        notes: list[str] = []
        if minute is None:
            notes.append("No minute bars for this session (the stream collector starts 2026-12-14): premarket, "
                         "opening range and VWAP are blank.")
        options = (D.options_levels(self._snaps, t, as_of, cutoff, self.dealer_root) if self.dealer_root is not None
                   else {"latest": None, "session": None, "live": None, "ranker": None})
        price = ev["close"] if ev else levels["day"]["close"]
        inputs = D.ladder_inputs(levels, minute, options)
        ladder = {view: D.level_ladder([x for x in inputs if x["view"] == view], price, levels["atr"])
                  for view in ("day", "swing")}
        modules, acts = [], {"actions": [], "holdings": []}
        if self.modules:
            modules = D.module_board(self._archive.frames(as_of, cutoff, t), t)
            acts = D.order_actions(self._orders_frame(), t, cutoff)
        news, earn_today = self._news_for([t], as_of, forming, now)
        earn = S.earnings_context(self._events_today(), [t], as_of, cutoff).get(t) or {}
        items = [i for i in self.store.items() if i["ticker"] == t]
        return {"ticker": t, "as_of": as_of.isoformat(), "cutoff": cutoff.isoformat(),
                "live": bool(forming is not None and forming.day == as_of and not forming.complete),
                "price": price, "atr": levels["atr"], "themes": S.themes_of(self.universe, t), "setup": ev,
                "levels": levels, "minute": minute, "options": options, "ladder": ladder, "modules": modules,
                **acts, "peers": self._peers(t, as_of, forming), "news": news.get(t, []),
                "earnings_today": earn_today.get(t), "earnings": earn, "notes_for": [i["id"] for i in items],
                "notes": notes, "level_rules": {"confluence_atr": D.CONFLUENCE_ATR, "near_atr": D.NEAR_ATR}}

    def board(self, as_of_raw: str | None = None) -> dict:
        """Ticker first: one compact row per watched name with every module's verdict, the bot's position, the
        reigning options walls and peer confirmation, at the live session or a replayed one."""
        self._require_panel()
        as_of, forming = self._view_date(as_of_raw)
        now = self._clock()
        cutoff = S.session_cutoff(as_of, now)
        tickers = self._watched()
        orders = self._orders_frame() if self.modules and tickers else None
        rows = []
        for t in tickers:
            if not self._ensure_ticker(t):
                rows.append({"ticker": t, "error": "no daily bars"})
                continue
            ev = S.evaluate_ticker(self.panel, t, as_of, forming)
            opts = (D.options_levels(self._snaps, t, as_of, cutoff, self.dealer_root) if self.dealer_root is not None
                    else {})
            snap = (opts.get("session") or opts.get("latest") or {}).get("scopes", [])
            live_scopes = [s for s in snap if not s["expired"]]
            rows.append({"ticker": t, "close": ev and ev["close"], "change_pct": ev and ev["change_pct"],
                         "pivot_state": ev and ev["pivot_state"], "cont_state": ev and ev["cont_state"],
                         "cont_kind": ev and ev["cont_kind"],
                         "modules": D.module_board(self._archive.frames(as_of, cutoff, t), t) if self.modules else [],
                         "holdings": D.order_actions(orders, t, cutoff)["holdings"] if self.modules else [],
                         "options": live_scopes[0] if live_scopes else None,
                         "options_live": opts.get("live"), "ranker": opts.get("ranker"),
                         "peers": self._peers(t, as_of, forming, detail=False)})
        return {"as_of": as_of.isoformat(), "cutoff": cutoff.isoformat(), "rows": rows,
                "live": bool(forming is not None and forming.day == as_of and not forming.complete)}

    # ---------------------------------------------------------------- watch notes
    def _news_for(self, tickers: list[str], as_of: date, forming: S.Forming | None,
                  now: datetime) -> tuple[dict[str, list[dict]], dict[str, dict]]:
        """Headlines and earnings reports since the previous close, as known by now (live) or by the session's
        close (completed)."""
        if not tickers:
            return {}, {}
        close = datetime.combine(as_of, session_close_time(as_of), tzinfo=S.ET)   # news after the close is not this move's fuel
        cutoff = now if forming is not None and forming.day == as_of else min(now, close)
        start = S.news_window_start(as_of)
        return (S.news_since(self._news_frame(), tickers, start, cutoff),
                S.earnings_since(self._events_today(), tickers, start, cutoff))

    def _evaluate_items(self, items: list[dict]) -> tuple[date | None, list[dict]]:
        """Each note checked at the live session: setup status, move alert, headlines."""
        if self.panel is None:
            return None, [{**i, "eval": {"status": "no_data", "why": "loading"}, "move": None} for i in items]
        as_of, forming = self._view_date(None)
        now = self._clock()
        active = [i["ticker"] for i in items if i["status"] == "active"]
        news, earn = self._news_for(active, as_of, forming, now)
        peers = {}
        for t in dict.fromkeys(active):
            try:
                peers[t] = self._peers(t, as_of, forming, detail=False)
            except Exception as exc:  # noqa: BLE001 - context only
                logger.warning("swing watchlist: peers for %s failed: %s", t, exc)
        out = []
        for item in items:
            ev = None
            if item["status"] == "active":
                try:
                    if self._ensure_ticker(item["ticker"]):
                        ev = S.evaluate_ticker(self.panel, item["ticker"], as_of, forming)
                except Exception as exc:  # noqa: BLE001 - one bad name must not hide the others
                    logger.warning("swing watchlist: cannot evaluate %s: %s", item["ticker"], exc)
            result = W.evaluate(item, ev, as_of)
            t_news = news.get(item["ticker"], [])
            row = {**item, "eval": result, "now": ev, "news": t_news, "earnings_today": earn.get(item["ticker"]),
                   "move": W.move_check(item, ev, t_news, as_of, earn.get(item["ticker"])),
                   "news_covered": item["ticker"] in self.news_covered, "peers": peers.get(item["ticker"])}
            if ev and item.get("created_price"):
                row["since_added_pct"] = ev["close"] / item["created_price"] - 1
            out.append(row)
        return as_of, out

    @staticmethod
    def _moving(row: dict, as_of: date | None) -> bool:
        """Alerting now, or alerted earlier this session (shown until the session ends, even if it faded)."""
        mv = row.get("move") or {}
        return bool(mv.get("active")) or (as_of is not None and row.get("alert_last_session") == as_of.isoformat()
                                          and row.get("status") == "active")

    def watch(self) -> dict:
        as_of, items = self._evaluate_items(self.store.items())
        order = {"ready": 1, "setting_up": 2, "waiting": 3, "no_data": 4, "expired": 5, "closed": 6}
        items.sort(key=lambda i: (0 if self._moving(i, as_of) else order.get(i["eval"]["status"], 9),
                                  -(pd.Timestamp(i.get("alert_last_at") or i.get("ready_first_at") or i["created_at"]).timestamp())))
        for i in items:
            i["moving"] = self._moving(i, as_of)
        return {"as_of": as_of.isoformat() if as_of else None, "items": items, "setups": W.SETUPS,
                "keywords": W.SETUP_KEYWORDS, "default_sessions": W.DEFAULT_SESSIONS,
                "provisional": bool(self._forming is not None and not self._forming.complete),
                "live": bool(self._forming is not None and not self._forming.complete),
                "checked_at": self._status.get("checked_at"),
                "alert_rule": {"version": W.MOVE_VERSION, "up_atr": W.MOVE_UP_ATR, "off_low_atr": W.MOVE_OFF_LOW_ATR,
                               "min_clv": W.MOVE_MIN_CLV, "rvol": W.MOVE_RVOL}}

    def _check_watch(self, as_of: date, forming: S.Forming | None, now: datetime) -> None:
        """Persist the first time each active note turns ready, and the first move alert, per session."""
        try:
            items = [i for i in self.store.items() if i["status"] == "active"]
            news, earn = self._news_for([i["ticker"] for i in items], as_of, forming, now)
            provisional = bool(forming and forming.day == as_of and not forming.complete)
            for item in items:
                if not self._ensure_ticker(item["ticker"]):
                    continue
                ev = S.evaluate_ticker(self.panel, item["ticker"], as_of, forming)
                res = W.evaluate(item, ev, as_of)
                if res["status"] == "ready":
                    self.store.mark_ready(item["id"], as_of, now, provisional=provisional, detail=res["why"])
                mv = W.move_check(item, ev, news.get(item["ticker"], []), as_of, earn.get(item["ticker"]))
                if mv and mv["active"] and self.store.mark_alert(item["id"], as_of, now, provisional=provisional, move=mv):
                    logger.info("swing watchlist ALERT %s: %s", item["ticker"], mv["why"])
        except Exception as exc:  # noqa: BLE001 - recording is best effort
            logger.warning("swing watchlist: watch check failed: %s", exc)

    def _current_price(self, ticker: str) -> float | None:
        if self.panel is None or not self._ensure_ticker(ticker):
            return None
        as_of, forming = self._view_date(None)
        ev = S.evaluate_ticker(self.panel, ticker, as_of, forming)
        return ev["close"] if ev else None

    def add_watch(self, body: dict) -> dict:
        ticker = W.normalize_ticker(body.get("ticker", ""))
        price = self._current_price(ticker)
        self.store.add(ticker=ticker, note=str(body.get("note") or ""), setup=body.get("setup") or None,
                       level=body.get("level"), level_dir=body.get("level_dir") or None,
                       sessions=body.get("sessions"), images=body.get("images") or [],
                       now=self._clock(), price=price)
        return self.watch()

    def update_watch(self, body: dict) -> dict:
        self.store.update(str(body.get("id") or ""), now=self._clock(), status=body.get("status"),
                          note=body.get("note"), setup=body.get("setup"), extend=body.get("extend"),
                          level=body.get("level"), level_dir=body.get("level_dir"), images=body.get("images"))
        return self.watch()

    def delete_watch(self, body: dict) -> dict:
        self.store.delete(str(body.get("id") or ""), now=self._clock())
        return self.watch()


def _personal_bars(ticker: str, now: datetime) -> pd.DataFrame | None:
    """Split/dividend-adjusted SIP daily bars via the personal page's fetcher, for names the shared cache lacks."""
    from core.personal_portfolio import data as personal

    try:
        personal.refresh_bars([ticker], now)
    except Exception as exc:  # noqa: BLE001
        logger.warning("swing watchlist: personal bar fetch failed for %s: %s", ticker, exc)
        return None
    path = personal.personal_dir() / "bars_1d" / f"{ticker}.parquet"
    return S.read_daily(path) if path.exists() else None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CynolycusSwingWatchlist/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - quiet the stdlib access log
        logger.debug("swing-watchlist %s", fmt % args)

    def _app(self) -> SwingWatchlistApp:
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, body: bytes, status=HTTPStatus.OK, ctype="application/json; charset=utf-8",
              cache: str = "no-store") -> None:
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, payload: Any, status=HTTPStatus.OK) -> None:
        self._send(json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8"), status)

    def _host_ok(self) -> bool:
        if self.server.bind_host not in _LOOPBACK:  # type: ignore[attr-defined]
            return True   # explicitly bound to a LAN address; the operator chose to expose it
        header = self.headers.get("Host") or ""
        host = header.split("]")[0] + "]" if header.startswith("[") else header.rsplit(":", 1)[0]
        return host.lower() in _LOOPBACK

    def do_GET(self) -> None:  # noqa: N802 - stdlib interface
        if not self._host_ok():
            self._json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urlparse(self.path)
        q = {k: v[0].strip() for k, v in parse_qs(parsed.query).items() if v}
        app = self._app()
        try:
            if parsed.path in {"/", "/index.html"}:
                self._send(render_page(), ctype="text/html; charset=utf-8")
            elif parsed.path == "/static/cynolycus_theme.css":
                serve_theme_css(self)
            elif parsed.path == CHART_LIB_URL:
                serve_chart_lib(self)
            elif parsed.path == "/api/state":
                self._json(app.state())
            elif parsed.path == "/api/scan":
                self._json(app.scan(q.get("as_of")))
            elif parsed.path == "/api/chart":
                self._json(app.chart(q.get("ticker", ""), q.get("as_of"), q.get("hindsight") == "1"))
            elif parsed.path == "/api/lookup":
                self._json(app.lookup(q.get("ticker", ""), q.get("as_of")))
            elif parsed.path == "/api/dossier":
                self._json(app.dossier(q.get("ticker", ""), q.get("as_of")))
            elif parsed.path == "/api/board":
                self._json(app.board(q.get("as_of")))
            elif parsed.path == "/api/watch":
                self._json(app.watch())
            elif parsed.path == "/api/image":
                path = app.store.image_path(q.get("name", ""))
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[path.suffix]
                self._send(path.read_bytes(), ctype=ctype, cache="private, max-age=86400")
            else:
                self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
        except (LookupError, FileNotFoundError) as exc:
            self._json({"error": str(exc).strip("'\"")}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001 - a dashboard must not take the server down
            logger.exception("swing-watchlist request failed: %s", parsed.path)
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok():
            self._json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
            return
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._json({"error": "JSON body required"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            limit = MAX_WATCH_BODY if path in ("/api/watch", "/api/watch/update") else MAX_BODY
            if length > limit:
                self.close_connection = True
                raise ValueError("body too large")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
            app = self._app()
            if path == "/api/watch":
                self._json(app.add_watch(body))
            elif path == "/api/watch/update":
                self._json(app.update_watch(body))
            elif path == "/api/watch/delete":
                self._json(app.delete_watch(body))
            else:
                self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._json({"error": str(exc).strip("'\"")}, HTTPStatus.NOT_FOUND)
        except (ValueError, LookupError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc).strip("'\"")}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            logger.exception("swing-watchlist write failed: %s", path)
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT, app: SwingWatchlistApp | None = None,
                start: bool = True) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.bind_host = host  # type: ignore[attr-defined]
    server.app = app or SwingWatchlistApp()  # type: ignore[attr-defined]
    if start:
        server.app.start()  # type: ignore[attr-defined]
    return server


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Swing Watchlist page (read-only toward brokers).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Swing Watchlist: http://{args.host}:{args.port}/")
    make_server(args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
