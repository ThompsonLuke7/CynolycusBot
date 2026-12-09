"""Lightweight Charts is vendored (v5.3.0) and served locally: no CDN, no v4-only calls left."""
from __future__ import annotations

import hashlib
import http.client
import io
import re
import threading
from pathlib import Path

from UI import personal_dashboard as pdash
from UI.tests.test_personal_dashboard import _app, _Fetcher
from UI.ui_chrome import CHART_LIB_FILE, CHART_LIB_SCRIPT, CHART_LIB_URL, serve_chart_lib

UI_DIR = Path(__file__).resolve().parents[1]
# sha256 of package/dist/lightweight-charts.standalone.production.js in the npm 5.3.0 tarball
# (tarball sha512-w16fu2/FteUkIJdgc9G2tOCKs1fwFSqnqF8+kMgHGv0uGIfcfpEJhziSaQbML1yrkbeg4nQXV3msjmhBzhLNhw==).
PINNED_SHA256 = "338a625ece52c5b85fb026e222dad5d0f365f745060afbfae96bda91636142e9"
V4_ONLY = re.compile(r"\.add(Candlestick|Line|Area|Bar|Histogram|Baseline)Series\(|\bseries\.setMarkers\(")


def _ui_sources():
    for p in UI_DIR.rglob("*"):
        if p.suffix in {".py", ".html", ".js"} and "tests" not in p.parts and "vendor" not in p.parts and p.is_file():
            yield p, p.read_text(encoding="utf-8", errors="replace")


def test_vendored_file_is_the_pinned_upstream_build():
    data = CHART_LIB_FILE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PINNED_SHA256
    assert b"Lightweight Charts\xe2\x84\xa2 v5.3.0" in data[:200]
    assert (CHART_LIB_FILE.parent / "LICENSE-lightweight-charts.txt").exists()


def test_no_ui_page_loads_lightweight_charts_from_a_cdn_or_uses_v4_api():
    offenders = []
    for p, text in _ui_sources():
        if re.search(r"(unpkg\.com|jsdelivr\.net|cdnjs)[^\"']*lightweight-charts", text):
            offenders.append(f"{p.name}: CDN")
        if "LightweightCharts." in text and V4_ONLY.search(text):
            offenders.append(f"{p.name}: v4 API {V4_ONLY.search(text).group(0)}")
    assert offenders == []


class _FakeHandler:
    def __init__(self):
        self.wfile, self.headers, self.status = io.BytesIO(), {}, None

    def send_response(self, status):
        self.status = status

    def send_header(self, k, v):
        self.headers[k] = v

    def end_headers(self):
        pass


def test_serve_chart_lib_answers_javascript():
    h = _FakeHandler()
    serve_chart_lib(h)
    assert h.status == 200 and h.headers["Content-Type"].startswith("application/javascript")
    assert h.wfile.getvalue() == CHART_LIB_FILE.read_bytes()


def test_swing_dashboard_routes_the_library():
    src = (UI_DIR / "swing_dashboard.py").read_text()
    assert f'"{CHART_LIB_URL}"' in src and "serve_chart_lib(self)" in src
    assert f'src="{CHART_LIB_URL}"' in (UI_DIR / "swing_index.html").read_text()


def test_personal_page_loads_the_local_library(tmp_path):
    srv = pdash.make_server("127.0.0.1", 0, _app(tmp_path, _Fetcher()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
        page = conn.getresponse().read().decode()
        assert CHART_LIB_SCRIPT in page and "__CHARTLIB__" not in page and "unpkg" not in page
        conn.request("GET", CHART_LIB_URL, headers={"Host": f"127.0.0.1:{port}"})
        r = conn.getresponse()
        assert r.status == 200 and r.read() == CHART_LIB_FILE.read_bytes()
    finally:
        srv.shutdown()


# Every page that draws with Lightweight Charts, and the handler module that serves it.
PAGES = {
    "amethyst_dashboard.py": "amethyst_dashboard.py",
    "library_dashboard.py": "library_dashboard.py",
    "decision_replay_static/replay.html": "decision_replay_dashboard.py",
    "level_replay_static/level_replay.html": "level_replay_dashboard.py",
    "swing_index.html": "swing_dashboard.py",
    "personal_dashboard.py": "personal_dashboard.py",
}


def test_every_chart_page_loads_the_local_library_and_its_handler_serves_it():
    for page, handler in PAGES.items():
        text = (UI_DIR / page).read_text()
        assert "LightweightCharts" in text, page
        assert CHART_LIB_URL in text or "__CHARTLIB__" in text, f"{page} does not load the vendored library"
        src = (UI_DIR / handler).read_text()
        assert "serve_chart_lib(self)" in src and ("CHART_LIB_URL" in src or f'"{CHART_LIB_URL}"' in src), handler
    # no page draws with Lightweight Charts without being listed (and so checked) here
    users = {str(p.relative_to(UI_DIR)) for p, t in _ui_sources() if "LightweightCharts." in t}
    assert users <= set(PAGES), users - set(PAGES)


def test_no_global_canvas_css_rule_on_chart_pages():
    """A bare `canvas{width:100%}` rule stretches the library's own canvases (found in replay)."""
    for page in PAGES:
        text = (UI_DIR / page).read_text()
        assert not re.search(r"(^|[}\s;])canvas\s*\{", text, re.M), page
