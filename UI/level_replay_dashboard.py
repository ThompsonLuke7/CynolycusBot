"""Level replay dashboard: stream one session of the ES book-levels study bar by bar.

Pick a study day, wait for it to load, press play. The page reveals 1-minute ES bars one at a time with the
study's levels (TA, options, placebo), their tolerance bands, the resting order book as a heatmap with the
current depth profile at the play head, the market context the study measured (trend vs chop, ETF agreement,
VIXY, VIX, regime votes), every counted touch with its measures and outcome race, and every reach of a band
that the rules did NOT count, with the reason.

Research only: it reads the frozen study outputs (``UI/level_replay.py``), never trades, never contacts a broker.
The one write is the reviewer's flags (POST /api/flag), appended to Data/research/es_book_levels/review_flags.jsonl.

Endpoints:
  GET  /                         HTML page
  GET  /api/state                hub status payload
  GET  /api/days                 study sessions with event counts
  GET  /api/session?day&k        one session (bars, levels, book, context, events, misses, parity)
  GET  /api/flags?day            reviewer flags for a day
  POST /api/flag                 append one reviewer flag
"""
from __future__ import annotations

import json
import logging
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from UI import level_replay as lr
from UI.ui_chrome import CHART_LIB_URL, NAV_HTML, THEME_LINK, serve_chart_lib, serve_theme_css

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8780
PAGE_PATH = Path(__file__).resolve().parent / "level_replay_static" / "level_replay.html"
MAX_BODY = 16_384


def render_page() -> bytes:
    page = PAGE_PATH.read_text(encoding="utf-8")
    return page.replace("__THEME__", THEME_LINK).replace("__NAV__", NAV_HTML).encode("utf-8")


def state() -> dict[str, Any]:
    try:
        n = len(lr.listed_days())
    except OSError:
        n = 0
    return {"days": n, "cached": lr.cached_sessions(), "study": lr.STUDY_DIR.name}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003 - quiet the stdlib access log
        logger.debug("level-replay %s", fmt % args)

    def _send(self, body: bytes, status=HTTPStatus.OK, ctype="application/json"):
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, payload: Any, status=HTTPStatus.OK):
        self._send(json.dumps(lr._clean(payload), default=str, allow_nan=False).encode(), status)

    def do_GET(self):  # noqa: N802 - stdlib interface
        parsed = urlparse(self.path)
        q = {k: v[0].strip() for k, v in parse_qs(parsed.query).items() if v}
        try:
            if parsed.path == "/":
                self._send(render_page(), ctype="text/html; charset=utf-8")
            elif parsed.path == "/static/cynolycus_theme.css":
                serve_theme_css(self)
            elif parsed.path == CHART_LIB_URL:
                serve_chart_lib(self)
            elif parsed.path == "/api/state":
                self._json(state())
            elif parsed.path == "/api/days":
                self._json(lr.days())
            elif parsed.path == "/api/session":
                self._json(lr.session(q.get("day", ""), lr.parse_k(q.get("k"))))
            elif parsed.path == "/api/flags":
                self._json({"flags": lr.flags(q.get("day") or None)})
            else:
                self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001 - a dashboard must not take the server down
            logger.exception("level-replay request failed: %s", parsed.path)
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):  # noqa: N802 - stdlib interface
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/flag":
                self._json({"error": "not_found"}, HTTPStatus.NOT_FOUND)
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                raise ValueError("body missing or too large")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            self._json({"ok": True, "flag": lr.add_flag(body)})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            logger.exception("level-replay flag failed")
            self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Level replay of the ES book-levels study (read-only research page).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Level replay: http://{args.host}:{args.port}/")
    make_server(args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
