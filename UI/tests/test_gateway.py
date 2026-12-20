"""Tests for the single-origin gateway (UI/gateway.py) and the relative page URLs it relies on."""
from __future__ import annotations

import http.client
import importlib
import json
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from UI.gateway import default_routes, host_name, make_server, parse_hosts, resolve

pytestmark = pytest.mark.safe

PUBLIC = "trading.example.net"


# ---------------------------------------------------------------- pure helpers
def test_resolve_strips_module_prefix_and_keeps_query():
    routes = {"swing": 18766, "amethyst": 18772}
    assert resolve("/swing/api/state?x=1", routes, 18764) == ("proxy", 18766, "/api/state?x=1", "/swing")
    assert resolve("/amethyst/", routes, 18764) == ("proxy", 18772, "/", "/amethyst")


def test_resolve_redirects_bare_prefix_so_relative_urls_resolve_under_it():
    assert resolve("/swing?symbol=MU", {"swing": 1}, 2) == ("redirect", None, "/swing/?symbol=MU", "/swing")


def test_resolve_sends_everything_else_to_the_hub_unchanged():
    routes = {"swing": 1}
    for target in ("/", "/api/state", "/architecture/", "/swingers/x", "/static/hub.js?v=2"):
        assert resolve(target, routes, 8764) == ("proxy", 8764, target, "")


def test_host_parsing_and_host_lists():
    assert host_name("Trading.Example.net:443") == "trading.example.net"
    assert host_name("[::1]:8800") == "::1"
    assert host_name("127.0.0.1") == "127.0.0.1"
    assert parse_hosts(" A.example.com., b.example.com ,,") == {"a.example.com", "b.example.com"}


def test_default_routes_follow_the_shared_navigation():
    routes = default_routes()
    assert routes["amethyst"] == 8772 and routes["swing"] == 8766 and routes["levels"] == 8780
    assert len(routes) == len(set(routes.values()))


def test_gateway_refuses_non_loopback_bind():
    with pytest.raises(ValueError, match="loopback"):
        make_server("0.0.0.0", 0, routes={}, public_hosts=set())


def test_gateway_refuses_route_keys_that_shadow_hub_paths():
    with pytest.raises(ValueError, match="collide"):
        make_server("127.0.0.1", 0, routes={"api": 1}, public_hosts=set())


# ---------------------------------------------------------------- live relay
class _Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/landing/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/events":  # SSE: no Content-Length, body ends at close
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: one\n\n")
            self.wfile.flush()
            self.server.release.wait(5)
            self.wfile.write(b"data: two\n\n")
            return
        out = json.dumps({"name": self.server.name, "method": self.command, "path": self.path,
                          "host": self.headers.get("Host"), "fwd_host": self.headers.get("X-Forwarded-Host"),
                          "fwd_prefix": self.headers.get("X-Forwarded-Prefix"),
                          "cookie": self.headers.get("Cookie"), "body": body.decode()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = _reply


def _serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _upstream(name):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    srv.daemon_threads = True
    srv.name, srv.release = name, threading.Event()
    return _serve(srv)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def stack():
    hub, mod = _upstream("hub"), _upstream("mod")
    gw = _serve(make_server("127.0.0.1", 0, routes={"mod": mod.server_address[1], "dead": _free_port()},
                            hub_port=hub.server_address[1], public_hosts={PUBLIC}))
    yield gw.server_address[1], hub, mod
    mod.release.set()
    for srv in (gw, hub, mod):
        srv.shutdown()
        srv.server_close()


def _call(port, method, path, *, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp, data


def test_module_request_reaches_its_port_without_prefix_and_with_loopback_host(stack):
    port, _, mod = stack
    resp, data = _call(port, "GET", "/mod/api/state?x=1", headers={"Host": PUBLIC, "Cookie": "a=1"})
    got = json.loads(data)
    assert resp.status == 200 and got["name"] == "mod" and got["path"] == "/api/state?x=1"
    # Module-side loopback Host checks (personal page) keep passing behind the gateway.
    assert got["host"] == f"127.0.0.1:{mod.server_address[1]}"
    assert got["fwd_host"] == PUBLIC and got["fwd_prefix"] == "/mod" and got["cookie"] == "a=1"


def test_unprefixed_paths_go_to_the_hub(stack):
    port, _, _ = stack
    for path in ("/", "/api/state", "/architecture/"):
        got = json.loads(_call(port, "GET", path)[1])
        assert got["name"] == "hub" and got["path"] == path


def test_bare_prefix_redirects_to_trailing_slash(stack):
    port, _, _ = stack
    resp, _ = _call(port, "GET", "/mod?symbol=MU")
    assert resp.status == 308 and resp.getheader("Location") == "/mod/?symbol=MU"


def test_upstream_redirect_location_gets_the_prefix(stack):
    port, _, _ = stack
    resp, _ = _call(port, "GET", "/mod/moved")
    assert resp.status == 302 and resp.getheader("Location") == "/mod/landing/"


def test_unknown_host_is_refused_before_any_upstream_call(stack):
    port, _, _ = stack
    resp, data = _call(port, "GET", "/mod/api/state", headers={"Host": "attacker.example:8800"})
    assert resp.status == 421 and b"CYNO_GATEWAY_HOSTS" in data


def test_writes_need_same_origin(stack):
    port, _, _ = stack
    body = json.dumps({"key": "swing"})
    json_ct = {"Content-Type": "application/json"}
    cross = _call(port, "POST", "/mod/api/start", body=body,
                  headers={**json_ct, "Host": PUBLIC, "Origin": "https://attacker.example"})
    assert cross[0].status == 403
    same = _call(port, "POST", "/mod/api/start", body=body,
                 headers={**json_ct, "Host": PUBLIC, "Origin": f"https://{PUBLIC}"})
    got = json.loads(same[1])
    assert same[0].status == 200 and got["method"] == "POST" and got["body"] == body
    local = _call(port, "POST", "/mod/api/start", body=body,
                  headers={**json_ct, "Origin": f"http://127.0.0.1:{port}"})
    assert local[0].status == 200
    no_origin = _call(port, "POST", "/mod/api/start", body=body, headers=json_ct)  # curl / scripts
    assert no_origin[0].status == 200


def test_event_stream_is_relayed_as_it_arrives(stack):
    port, _, mod = stack
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    conn.request("GET", "/mod/events")
    resp = conn.getresponse()
    assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
    assert resp.readline() == b"data: one\n"  # arrives while the upstream is still holding the stream
    mod.release.set()
    assert resp.read() == b"\ndata: two\n\n"
    conn.close()


def test_down_module_answers_502(stack):
    port, _, _ = stack
    resp, data = _call(port, "GET", "/dead/")
    assert resp.status == 502 and b"not answering" in data


# ---------------------------------------------------------------- page URLs
_ROOT_ABSOLUTE = re.compile(r"""(?:['"`]|(?:href|src)=")/(?:api|static)/""")


def _page_texts():
    for mod, attr in [("meta_ranker_dashboard", "_PAGE"), ("momentum_dashboard", "_PAGE"),
                      ("htf_dashboard", "_PAGE"), ("amethyst_dashboard", "_PAGE"),
                      ("dealer_ranker_dashboard", "_PAGE"), ("intraday_structure_dashboard", "_PAGE"),
                      ("library_dashboard", "_PAGE"), ("trade_library_dashboard", "PAGE"),
                      ("universe_dashboard", "PAGE"), ("personal_dashboard", "PAGE"),
                      ("options_flow_dashboard", "render_page"), ("decision_replay_dashboard", "render_page"),
                      ("level_replay_dashboard", "render_page"), ("swing_watchlist_dashboard", "render_page")]:
        value = getattr(importlib.import_module(f"UI.{mod}"), attr)
        value = value() if callable(value) else value
        yield mod, value.decode() if isinstance(value, bytes) else value
    ui = Path(__file__).resolve().parents[1]
    for name in ("index.html", "swing_index.html", "dealer_positioning_index.html", "forward_guidance_index.html"):
        yield name, (ui / name).read_text(encoding="utf-8")


def test_module_pages_use_relative_urls_so_they_work_under_a_gateway_prefix():
    from UI.ui_chrome import CHART_LIB_SCRIPT, NAV_HTML, THEME_LINK

    offenders = {name: _ROOT_ABSOLUTE.findall(text) for name, text in _page_texts()}
    offenders["ui_chrome"] = _ROOT_ABSOLUTE.findall(NAV_HTML + THEME_LINK + CHART_LIB_SCRIPT)
    assert {k: v for k, v in offenders.items() if v} == {}


def test_navigation_switches_between_ports_and_gateway_paths():
    from UI.ui_chrome import NAV_HTML

    assert "window.cynoModuleHref=moduleHref" in NAV_HTML
    assert "'/'+key+'/'" in NAV_HTML and '["Amethyst",8772,"AM","amethyst"]' in NAV_HTML


def test_hub_page_tells_the_browser_its_own_port():
    from UI.hub_dashboard import HubDashboardApp, make_server as make_hub

    hub = _serve(make_hub("127.0.0.1", 0, HubDashboardApp()))
    try:
        page = _call(hub.server_address[1], "GET", "/")[1].decode()
        assert f'data-hub-port="{hub.server_address[1]}"' in page
    finally:
        hub.shutdown()
        hub.server_close()


def test_public_hosts_come_from_cli_env_or_env_file(tmp_path, monkeypatch):
    from UI.combined_server import _gateway_public_hosts

    env = tmp_path / ".env"
    env.write_text("CYNO_GATEWAY_HOSTS=from-file.example\n")
    monkeypatch.delenv("CYNO_GATEWAY_HOSTS", raising=False)
    assert _gateway_public_hosts(str(env), ()) == {"from-file.example"}
    assert _gateway_public_hosts(f"{env}#paper", ("cli.example",)) == {"from-file.example", "cli.example"}
    monkeypatch.setenv("CYNO_GATEWAY_HOSTS", "from-env.example")
    assert _gateway_public_hosts(str(env), ()) == {"from-env.example"}
