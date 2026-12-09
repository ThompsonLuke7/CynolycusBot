"""Options Flow dashboard: what traded, what opened new positions and what looks unusual, across every name we record.

Read-only. Two sources, the same reader objects the Amethyst page uses; the combined server passes one shared
instance of each, so the day's live recording (over 1 GB by the close) is read once:

  * Live today: ``UI/amethyst_live_flow.LiveOptionFlow.overview`` over the Schwab recorder's LEVELONE_OPTIONS file
    (real time, conflated, near-the-money contracts of the 16 core names plus the 65 most active others).
  * Nightly, all names: ``UI/amethyst_daily_flow.DailyFlowView.overview`` over the options_flow_daily_v1 table
    (``signals/options_flow/daily_flow.py``): every optionable name's volume vs its own history, positions opened
    (confirmed by the next night's open interest) and unusual contracts, with the next earnings date.

Display only: none of these numbers is a tested trading signal (research/options_flow_literature_2026-12-05/).

Endpoints:
  GET /                          HTML page
  GET /api/state                 status for the shared navigation
  GET /api/live_overview?window  every streamed name today + unusual contracts so far
  GET /api/daily_overview        latest night's names, latest opened positions, last 5 nights' unusual contracts
"""
from __future__ import annotations

import json
import logging
import math
import sys
from datetime import date, datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from UI.amethyst_daily_flow import DailyFlowView
from UI.amethyst_live_flow import LiveOptionFlow
from UI.ui_chrome import NAV_HTML, THEME_LINK, serve_theme_css

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8781
PAGE_PATH = Path(__file__).resolve().parent / "options_flow_static" / "options_flow.html"


def render_page() -> bytes:
    page = PAGE_PATH.read_text(encoding="utf-8")
    return page.replace("__THEME__", THEME_LINK).replace("__NAV__", NAV_HTML).encode("utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        return _json_safe(value.item())
    return value


class OptionsFlowApp:
    def __init__(self, live_flow: LiveOptionFlow | None = None, daily_flow: DailyFlowView | None = None) -> None:
        self.live = live_flow or LiveOptionFlow(background=True)
        self.daily = daily_flow or DailyFlowView()

    def state(self) -> dict[str, Any]:
        return {"ts": datetime.now(timezone.utc).isoformat(), "state": "ready", "mode": "read-only"}

    def live_overview(self, params: dict[str, str]) -> dict[str, Any]:
        return self.live.overview(window_minutes=int(params.get("window") or 30))

    def daily_overview(self) -> dict[str, Any]:
        return self.daily.overview()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CynolycusOptionsFlow/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - quiet the stdlib access log
        logger.debug("options-flow %s", fmt % args)

    def _app(self) -> OptionsFlowApp:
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

    def _json(self, payload: Any, status=HTTPStatus.OK) -> None:
        self._send(json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8"), status)

    def do_GET(self) -> None:  # noqa: N802 - stdlib interface
        parsed = urlparse(self.path)
        params = {k: v[0].strip() for k, v in parse_qs(parsed.query).items() if v}
        try:
            if parsed.path in {"/", "/index.html"}:
                self._send(render_page(), ctype="text/html; charset=utf-8")
            elif parsed.path == "/static/cynolycus_theme.css":
                serve_theme_css(self)
            elif parsed.path == "/api/state":
                self._json(self._app().state())
            elif parsed.path == "/api/live_overview":
                self._json(self._app().live_overview(params))
            elif parsed.path == "/api/daily_overview":
                self._json(self._app().daily_overview())
            else:
                self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001 - a dashboard must not take the server down
            logger.exception("options-flow request failed: %s", parsed.path)
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                app: OptionsFlowApp | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.app = app or OptionsFlowApp()  # type: ignore[attr-defined]
    return server


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Options Flow dashboard (read-only).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Options Flow: http://{args.host}:{args.port}/")
    make_server(args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
