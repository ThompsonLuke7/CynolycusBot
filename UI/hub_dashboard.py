"""Cynolycus hub — a single overview screen for the combined-server dashboards.

Serves on its own port (default 8764) and links to / monitors / controls every
dashboard. Each module card shows a paper/real-money indicator + its own
real-money toggle (the account choice is per-module — there is no confusing
single global switch). The header shows aggregated account stats.

  GET  /                 → HTML overview (auto-refreshing cards + Start All)
  GET  /api/state        → fan-out: each dashboard's status + account, fetched
                           server-side (avoids cross-port CORS in the browser)
  GET  /api/equity_history?range=1D|1W|1M|3M|YTD|ALL
                         → account value series for the overview chart
                           (UI/account_history.py, read-only broker GET)
  POST /api/start        → start one dashboard ({"key": "swing", "live": false})
  POST /api/stop         → stop one dashboard ({"key": "swing"})
  POST /api/start-all    → start every startable dashboard
                           ({"live_map": {"swing": false, ...}})

Orders default to the paper account; real money only when a card's toggle is on.
"""
from __future__ import annotations

import json
import logging
import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import mimetypes
import threading
from urllib.parse import parse_qs, unquote, urlsplit

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from UI.account_history import AccountHistory
from UI.ui_chrome import CHART_LIB_URL, serve_chart_lib, serve_theme_css
from UI.performance import module_performance

logger = logging.getLogger(__name__)
# Snapshot reads must stay snappy — a slow module should not stall the hub page.
_TIMEOUT = 2.5
# Control POSTs (start/stop) can legitimately block for a while: the swing
# session, for one, warms up ~900 tickers synchronously before /api/start
# returns. Using the read timeout here reported those slow-but-successful starts
# as "timed out" and dropped the socket mid-response (BrokenPipe on the module).
_CONTROL_TIMEOUT = 120.0


class _Dash:
    """Descriptor for one downstream dashboard."""

    def __init__(self, key: str, name: str, port: int, *, startable: bool,
                 stoppable: bool, tradeable: bool, start_path: str | None,
                 start_body: Callable[[bool], dict], adapt: Callable[[dict], dict]) -> None:
        self.key = key
        self.name = name
        self.port = port
        self.startable = startable
        self.stoppable = stoppable
        self.tradeable = tradeable  # has a paper/real-money account choice
        self.start_path = start_path
        self.start_body = start_body
        self.adapt = adapt


def _truthy(*vals: Any) -> bool:
    return any(bool(v) for v in vals)


def _f(v: Any) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, "item"):
        try:
            return _json_safe(obj.item())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:  # noqa: BLE001
            return str(obj)
    return str(obj)


def _positions_upl(positions: list[dict]) -> float:
    tot = 0.0
    for p in positions or []:
        tot += _f(p.get("upl")) or _f(p.get("unrealized_pl")) or 0.0
    return tot


# ---- per-dashboard /api/state adapters -> {state, detail, account_type?, acct?} ----
def _adapt_swing(s: dict) -> dict:
    st = s.get("status") or {}
    alive = _truthy(s.get("session_alive"))
    state = st.get("state") or ("running" if alive else "idle")
    pos = s.get("positions") or []
    out = {"state": state, "detail": f"{len(pos)} open · {st.get('universe_size', 0)} universe",
           "live_available": bool(s.get("live_available")),
           "account_type": "real money" if st.get("real_account_policy") else "paper"}
    if pos:
        out["acct"] = {"n_positions": len(pos), "upl": _positions_upl(pos)}
    return out


def _adapt_spy(s: dict) -> dict:
    st = s.get("status") or {}
    alive = _truthy(s.get("session_alive"))
    state = st.get("state") or s.get("status_message") or ("running" if alive else "idle")
    cfg = s.get("config") or {}
    broker = s.get("broker_state") or {}
    pos = broker.get("positions") or []
    out = {"state": str(state), "detail": f"mode {cfg.get('runner_mode', '-')}",
           "live_available": True, "account_type": "paper"}
    eq = _f(broker.get("equity") or broker.get("account_equity"))
    if eq is not None or pos:
        out["acct"] = {"equity": eq, "n_positions": len(pos), "upl": _positions_upl(pos)}
    return out


def _adapt_dealer(s: dict) -> dict:
    state = s.get("state") or ("running" if _truthy(s.get("session_alive")) else "idle")
    return {"state": str(state), "detail": "analytics"}


def _adapt_dealer_ranker(s: dict) -> dict:
    cfg = s.get("config") or {}
    acct = s.get("account") or {}
    scan = s.get("scan") or {}
    state = "running" if _truthy(s.get("loop_running")) else "ready"
    out = {"state": state, "detail": f"{len(scan.get('picks', []))} ranks · {cfg.get('workers', '-')} workers",
           "live_available": bool(cfg.get("live_available")),
           "account_type": "real money" if cfg.get("live") else "paper"}
    if not acct.get("error"):
        out["acct"] = {"equity": _f(acct.get("equity")),
                       "n_positions": acct.get("n_positions"),
                       "upl": _positions_upl(acct.get("positions") or []),
                       "account_n_positions": acct.get("account_n_positions"),
                       "account_upl": _f(acct.get("account_upl"))}
    return out


def _adapt_amethyst(s: dict) -> dict:
    state = s.get("state") or "ready"
    last = s.get("last_symbol") or "-"
    err = s.get("last_error")
    detail = f"night vision · last {last}"
    if err:
        detail = f"{detail} · {err}"
    return {"state": str(state), "detail": detail}


def _adapt_meta(s: dict) -> dict:
    """Meta is governed: it reports policy mode, not an account choice.

    `policy_mode` says whether the policy is merely observing (SHADOW) or
    actually enforcing, which is the thing an operator needs to see at a
    glance. Production-live is a status, not an option.
    """

    cfg = s.get("config") or {}
    acct = s.get("account") or {}
    state = "running" if _truthy(s.get("loop_running")) else "ready"
    policy_mode = str(cfg.get("policy_mode") or "SHADOW").upper()
    out = {"state": state,
           "detail": f"{cfg.get('mode', 'equity')} · {policy_mode} · "
                     f"{acct.get('n_positions', 0)} positions",
           "policy_mode": policy_mode,
           "live_available": False,
           "account_type": "paper (BLOCKED BY MVP POLICY for live)"}
    if not acct.get("error"):
        out["acct"] = {"equity": _f(acct.get("equity")),
                       "n_positions": acct.get("n_positions"),
                       "upl": _positions_upl(acct.get("positions") or []),
                       "account_n_positions": acct.get("account_n_positions"),
                       "account_upl": _f(acct.get("account_upl"))}
    return out


def _adapt_momentum(s: dict) -> dict:
    cfg = s.get("config") or {}
    acct = s.get("account") or {}
    scan = s.get("scan") or {}
    state = "running" if _truthy(s.get("loop_running")) else "ready"
    out = {"state": state, "detail": f"{len(scan.get('picks', []))} signals",
           "live_available": bool(cfg.get("live_available")),
           "account_type": "real money" if cfg.get("live") else "paper"}
    if not acct.get("error"):
        out["acct"] = {"equity": _f(acct.get("equity")),
                       "n_positions": acct.get("n_positions"),
                       "upl": _positions_upl(acct.get("positions") or []),
                       "account_n_positions": acct.get("account_n_positions"),
                       "account_upl": _f(acct.get("account_upl"))}
    return out


def _adapt_htf(s: dict) -> dict:
    scan = s.get("scan") or {}
    age = scan.get("age_days")
    return {"state": "ready" if scan.get("picks") else "idle",
            "detail": f"{len(scan.get('picks', []))} scored · {age}d old" if age is not None
            else f"{len(scan.get('picks', []))} scored"}


def _adapt_library(s: dict) -> dict:
    idx = s.get("index") or {}
    if idx.get("building"):
        return {"state": "warming", "detail": "building search index"}
    rows, tickers = idx.get("rows"), idx.get("tickers")
    if not idx.get("current"):
        return {"state": "idle", "detail": "index stale — rebuilds on first search"}
    return {"state": "ready",
            "detail": f"{int(rows or 0):,} records · {int(tickers or 0):,} tickers"}


def _adapt_trades(s: dict) -> dict:
    book = s.get("book") or {}
    gaps = len((s.get("health") or {}).get("gaps") or [])
    closed, wr = book.get("closed"), book.get("win_rate")
    if closed is None:
        return {"state": "idle", "detail": "no closed trades yet"}
    detail = f"{closed:,} closed · {book.get('open', 0)} open"
    if wr is not None:
        detail += f" · {wr}% round-trip win"
    if gaps:
        detail += f" · {gaps} ledger gap(s)"
    return {"state": "warming" if gaps else "ready", "detail": detail}


def _adapt_personal(s: dict) -> dict:
    """Counts only. The personal account is real money and separate from the paper book, so this
    adapter never returns an ``acct`` block: its positions must not enter the hub's account totals."""
    if s.get("state") == "error":
        return {"state": "error", "detail": f"sync failed: {str(s.get('error') or '')[:80]}"}
    if s.get("n_positions") is None:
        return {"state": "idle", "detail": "read-only · syncs when the page is open"}
    flags = s.get("n_flags") or {}
    detail = f"{s['n_positions']} positions · {s.get('n_watchlist', 0)} watchlist"
    if flags.get("high") or flags.get("warn"):
        detail += f" · {flags.get('high', 0)} high / {flags.get('warn', 0)} warn flags"
    return {"state": "warming" if s.get("state") == "syncing" else "ready", "detail": detail}


def _adapt_replay(s: dict) -> dict:
    """Read-only page. The archive's last date bounds which decisions can be replayed with features."""
    n = s.get("positions")
    if n is None:
        return {"state": "idle", "detail": "no positions"}
    last = max((d for d in (s.get("archive") or {}).values() if d), default=None)
    return {"state": "ready", "detail": f"{n:,} positions · decision archive through {last or 'none'}"}


def _adapt_intraday_structure(s: dict) -> dict:
    active = len(s.get("active_signals") or [])
    candidates = int(s.get("candidate_count") or 0)
    return {
        "state": "running" if s.get("running") else "idle",
        "detail": f"{active} active setups · {candidates} candidates · paper-only",
    }


class HubDashboardApp:
    def __init__(self, *, host: str = "127.0.0.1", port_spy: int = 8765,
                 port_swing: int = 8766, port_dealer: int = 8768,
                 port_meta: int = 8769, port_momentum: int = 8770,
                 port_htf: int = 8771, port_amethyst: int = 8772,
                 port_dealer_ranker: int = 8773,
                 port_intraday_structure: int | None = None,
                 port_library: int | None = 8775,
                 port_trades: int | None = 8776,
                 port_universe: int | None = 8777,
                 port_personal: int | None = None,
                 port_replay: int | None = None,
                 account_history: AccountHistory | None = None) -> None:
        self.host = host
        # Built on first use, so constructing the hub (and its tests) never reads
        # broker credentials or touches the network.
        self._account_history = account_history
        self._account_history_lock = threading.Lock()
        self.dashboards: list[_Dash] = [
            _Dash("spy", "SPY Intraday", port_spy, startable=True, stoppable=True, tradeable=True,
                  start_path="/api/start",
                  start_body=lambda live: {"runner_mode": "live", "live": live,
                                           "enable_option_orders": True, "simulate_orders": False},
                  adapt=_adapt_spy),
            _Dash("swing", "Swing", port_swing, startable=True, stoppable=True, tradeable=True,
                  start_path="/api/start",
                  start_body=lambda live: {"max_entries": 5, "live": live},
                  adapt=_adapt_swing),
            _Dash("htf", "HTF Swing", port_htf, startable=False, stoppable=False, tradeable=False,
                  start_path=None, start_body=lambda live: {}, adapt=_adapt_htf),
            _Dash("momentum", "Momentum", port_momentum, startable=True, stoppable=False, tradeable=True,
                  start_path="/api/run-loop", start_body=lambda live: {}, adapt=_adapt_momentum),
            _Dash("amethyst", "Amethyst", port_amethyst, startable=False, stoppable=False,
                  tradeable=False, start_path=None, start_body=lambda live: {}, adapt=_adapt_amethyst),
            _Dash("dealer", "Dealer Positioning", port_dealer, startable=True, stoppable=True,
                  tradeable=False, start_path="/api/start", start_body=lambda live: {}, adapt=_adapt_dealer),
            _Dash("dealer_ranker", "Dealer Ranker", port_dealer_ranker, startable=True, stoppable=False,
                  tradeable=True, start_path="/api/run-loop", start_body=lambda live: {},
                  adapt=_adapt_dealer_ranker),
            # Meta execution is owned by DecisionCoordinator -> ExecutionGateway.
            # A hub button has no snapshot, no policy evaluation, and no audit
            # record, so this panel shows state and cannot start or fund a run.
            _Dash("meta", "Meta Ranker", port_meta, startable=False, stoppable=False,
                  tradeable=False, start_path=None, start_body=lambda live: {},
                  adapt=_adapt_meta),
        ]
        if port_intraday_structure is not None:
            self.dashboards.append(
                _Dash("intraday_structure", "Intraday Structure", port_intraday_structure,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {}, adapt=_adapt_intraday_structure)
            )
        if port_library is not None:
            self.dashboards.append(
                _Dash("library", "Library", port_library,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {}, adapt=_adapt_library)
            )
        if port_universe is not None:
            self.dashboards.append(
                _Dash("universe", "Tradable Universe", port_universe,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {},
                      adapt=lambda s: {"state": "warming" if s.get("building") else
                                                ("ready" if s.get("universe") else "idle"),
                                       "detail": "loading watchlist" if s.get("building") else
                                                 f"{(s.get('universe') or {}).get('eligible', 0):,} eligible · "
                                                 f"{(s.get('universe') or {}).get('priced', 0):,} priced"})
            )
        if port_trades is not None:
            self.dashboards.append(
                _Dash("trades", "Trade Library", port_trades,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {}, adapt=_adapt_trades)
            )
        if port_personal is not None:
            self.dashboards.append(
                _Dash("personal", "Personal Portfolio", port_personal,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {}, adapt=_adapt_personal)
            )
        if port_replay is not None:
            self.dashboards.append(
                _Dash("replay", "Decision Replay", port_replay,
                      startable=False, stoppable=False, tradeable=False,
                      start_path=None, start_body=lambda live: {}, adapt=_adapt_replay)
            )

    def _by_key(self, key: str) -> _Dash:
        for d in self.dashboards:
            if d.key == key:
                return d
        raise KeyError(f"unknown dashboard: {key}")

    def _request(self, port: int, path: str, *, method: str = "GET",
                 body: dict | None = None, timeout: float = _TIMEOUT) -> dict:
        url = f"http://{self.host}:{port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return json.loads(raw or b"{}")

    # ---- read ----
    def snapshot(self) -> dict:
        cards = []
        equity: float | None = None
        attributed_positions = 0   # sum of each module's OWN book
        attributed_upl = 0.0
        broker_positions: int | None = None   # true shared-account totals (once)
        broker_upl: float | None = None

        # Fan out to every dashboard CONCURRENTLY. Done sequentially this blocked
        # the hub's own /api/state for up to (2.5s × N) — long enough that the
        # page rendered blank — and one slow module stalled all the others.
        def _fetch(d: _Dash) -> tuple[str, dict | None, str | None]:
            try:
                return d.key, self._request(d.port, "/api/state"), None
            except Exception as exc:  # noqa: BLE001
                return d.key, None, str(exc)

        with ThreadPoolExecutor(max_workers=max(1, len(self.dashboards))) as ex:
            results = {k: (s, e) for k, s, e in ex.map(_fetch, self.dashboards)}

        for d in self.dashboards:
            entry = {"key": d.key, "name": d.name,
                     "url": f"http://{self.host}:{d.port}/", "port": d.port,
                     "startable": d.startable, "stoppable": d.stoppable,
                     "tradeable": d.tradeable, "up": False, "state": "down",
                     "detail": "", "live_available": False,
                     "account_type": None, "error": None}
            s, err = results.get(d.key, (None, "no_result"))
            if err is not None or s is None:
                entry["error"] = err or "unreachable"
            else:
                try:
                    entry.update(d.adapt(s))
                    acct = entry.get("acct") or {}
                    entry["performance"] = module_performance(
                        d.key if d.key != "htf" else "multi_ticker_swing_htf",
                        open_upl=_f(acct.get("upl")),
                    )
                    entry["up"] = True
                    acct = entry.pop("acct", None)
                    if acct:
                        if acct.get("equity") is not None and equity is None:
                            equity = acct["equity"]  # shared account → take first reported
                        attributed_positions += int(acct.get("n_positions") or 0)
                        attributed_upl += _f(acct.get("upl")) or 0.0
                        # Broker-wide totals describe the shared account, so take them
                        # once (first module that reports them) instead of summing.
                        if broker_positions is None and acct.get("account_n_positions") is not None:
                            broker_positions = int(acct.get("account_n_positions") or 0)
                            broker_upl = _f(acct.get("account_upl")) or 0.0
                except Exception as exc:  # noqa: BLE001
                    entry["error"] = str(exc)
            cards.append(entry)
        return {"dashboards": cards,
                "totals": {"equity": equity,
                           "open_positions": attributed_positions,
                           "unrealized_pl": round(attributed_upl, 2),
                           "account_positions": broker_positions,
                           "account_unrealized_pl": (round(broker_upl, 2)
                                                     if broker_upl is not None else None)}}

    def equity_history(self, range_key: str) -> dict:
        with self._account_history_lock:
            if self._account_history is None:
                self._account_history = AccountHistory.from_env()
            history = self._account_history
        return history.history(range_key)

    # ---- control ----
    def start_one(self, key: str, live: bool) -> dict:
        d = self._by_key(key)
        if not d.startable or d.start_path is None:
            return {"key": key, "ok": False, "error": "not_startable"}
        if d.key == "meta":
            # Defence in depth: the panel is already non-startable, and Meta
            # has no account toggle to set.
            return {"key": key, "ok": False, "error": "meta_execution_is_governed"}
        if d.key in ("momentum", "dealer_ranker"):  # set the account before firing the loop
            try:
                self._request(d.port, "/api/set-live", method="POST", body={"live": live},
                              timeout=_CONTROL_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                return {"key": key, "ok": False, "error": f"set-live: {exc}"}
        try:
            res = self._request(d.port, d.start_path, method="POST", body=d.start_body(bool(live)),
                                timeout=_CONTROL_TIMEOUT)
            return {"key": key, "ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"key": key, "ok": False, "error": str(exc)}

    def stop_one(self, key: str) -> dict:
        d = self._by_key(key)
        if not d.stoppable:
            return {"key": key, "ok": False, "error": "not_stoppable"}
        try:
            res = self._request(d.port, "/api/stop", method="POST", body={}, timeout=_CONTROL_TIMEOUT)
            return {"key": key, "ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"key": key, "ok": False, "error": str(exc)}

    def start_all(self, live_map: dict) -> dict:
        live_map = live_map or {}
        # Start All is for continuous live sessions only. Meta/Momentum /api/run-loop
        # is a one-shot 4H order pass, so launching it at boot/open can trade stale
        # cached signals and kick off expensive work. Scheduled passes handle those.
        startable = [d for d in self.dashboards if d.startable and d.key not in ("meta", "momentum", "dealer_ranker")]
        skipped = [
            {"key": d.key, "ok": True, "skipped": True, "reason": "scheduled_4h_loop"}
            for d in self.dashboards
            if d.startable and d.key in ("meta", "momentum", "dealer_ranker")
        ]
        return {"results": [self.start_one(d.key, bool(live_map.get(d.key))) for d in startable] + skipped}


_UI_ROOT = Path(__file__).resolve().parent
_PAGE = (_UI_ROOT / "hub_static" / "index.html").read_text(encoding="utf-8")
_HUB_ASSETS = {
    "/static/hub.css": (_UI_ROOT / "hub_static/hub.css", "text/css; charset=utf-8"),
    "/static/hub.js": (_UI_ROOT / "hub_static/hub.js", "text/javascript; charset=utf-8"),
    "/static/equity_chart.js": (_UI_ROOT / "hub_static/equity_chart.js", "text/javascript; charset=utf-8"),
    **{
        f"/static/fonts/{name}.woff2": (
            _UI_ROOT / f"architecture_atlas/static/fonts/{name}.woff2", "font/woff2"
        ) for name in ("SpaceGrotesk", "JetBrainsMono")
    },
}
_ATLAS_PUBLIC = _UI_ROOT / "architecture_atlas/dist/public"


def _atlas_asset(path: str) -> Path | None:
    """Resolve only files inside the presentation-safe build, including symlink checks."""
    relative = unquote(path.removeprefix("/architecture/")) or "index.html"
    candidate = (_ATLAS_PUBLIC / relative).resolve()
    if not candidate.is_relative_to(_ATLAS_PUBLIC.resolve()) or not candidate.is_file():
        return None
    return candidate


class HubHTTPServer(ThreadingHTTPServer):
    app: HubDashboardApp


class HubHandler(BaseHTTPRequestHandler):
    server_version = "CynolycusHub/1.0"

    def log_message(self, fmt, *a):  # noqa: A002
        return

    def _app(self) -> HubDashboardApp:
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, body: bytes, status=HTTPStatus.OK, ctype="application/json; charset=utf-8"):
        # The hub page polls its own /api/state every 5s and each snapshot fans
        # out to twelve dashboards, so closing the tab mid-fan-out lands here.
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw or b"{}")

    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            initial = [{"key": d.key, "name": d.name, "port": d.port,
                        "startable": d.startable, "stoppable": d.stoppable,
                        "tradeable": d.tradeable, "up": False}
                       for d in self._app().dashboards]
            config = json.dumps(initial).replace("<", "\\u003c")
            # data-hub-port lets hub.js tell direct access (this port) from the gateway.
            page = _PAGE.replace("</head>", '<script id="dashboard-config" type="application/json" '
                                 f'data-hub-port="{self.server.server_address[1]}">'
                                 + config + '</script></head>')
            self._send(page.encode("utf-8"), ctype="text/html; charset=utf-8")
        elif path in _HUB_ASSETS:
            asset, ctype = _HUB_ASSETS[path]
            self._send(asset.read_bytes(), ctype=ctype)
        elif path == "/architecture":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/architecture/")
            self.end_headers()
        elif path.startswith("/architecture/"):
            asset = _atlas_asset(path)
            if asset is not None:
                self._send(asset.read_bytes(), ctype=mimetypes.guess_type(asset.name)[0] or "application/octet-stream")
            elif path == "/architecture/" and not (_ATLAS_PUBLIC / "index.html").is_file():
                self._send(b"Architecture atlas has not been built. Run: .venv/bin/python scripts/build_architecture_atlas.py",
                           status=HTTPStatus.SERVICE_UNAVAILABLE, ctype="text/plain; charset=utf-8")
            else:
                self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
        elif path == "/static/cynolycus_theme.css":
            serve_theme_css(self)
        elif path == CHART_LIB_URL:
            serve_chart_lib(self)
        elif path == "/api/equity_history":
            range_key = (parse_qs(urlsplit(self.path).query).get("range") or ["1D"])[0]
            try:
                self._send_json(self._app().equity_history(range_key))
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc.args[0] if exc.args else exc)},
                                status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001 - broker/network failure, shown on the page
                logger.warning("hub equity history (%s) failed: %s", range_key, exc)
                self._send_json({"ok": False, "error": f"account history unavailable: {exc}"},
                                status=HTTPStatus.BAD_GATEWAY)
        elif self.path.startswith("/api/state"):
            self._send_json(self._app().snapshot())
        else:
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self):  # noqa: N802
        app = self._app()
        try:
            payload = self._body()
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "error": f"bad_json: {exc}"},
                            status=HTTPStatus.BAD_REQUEST)
            return
        if self.path.startswith("/api/start-all"):
            res = app.start_all(payload.get("live_map") or {})
        elif self.path.startswith("/api/start"):
            res = app.start_one(str(payload.get("key")), bool(payload.get("live")))
        elif self.path.startswith("/api/stop"):
            res = app.stop_one(str(payload.get("key")))
        else:
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
            return
        self._send_json(res)

    def _send_json(self, payload: Any, status=HTTPStatus.OK) -> None:
        self._send(
            json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8"),
            status=status,
        )


def make_server(host: str, port: int, app: HubDashboardApp) -> HubHTTPServer:
    srv = HubHTTPServer((host, port), HubHandler)
    srv.daemon_threads = True
    srv.app = app
    return srv
