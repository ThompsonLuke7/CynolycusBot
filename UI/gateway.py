"""Single-origin gateway for the combined-server dashboards.

Each dashboard keeps its own loopback port. This server is the one entry point
a tunnel (Cloudflare Tunnel or similar) points at, and it routes by the first
path segment:

  /<key>/<rest>?q   -> <upstream>:<module port>/<rest>?q   (prefix removed)
  /<key>            -> 308 redirect to /<key>/ (pages use relative URLs, so
                       the trailing slash decides what they resolve against)
  anything else     -> the hub, path unchanged (/, /api/state, /architecture/)

Keys are the navigation keys in UI.ui_chrome.NAV_SECTIONS (spy, swing,
amethyst, ...), which the sidebar and hub links also use.

Authentication happens before traffic reaches this server: Cloudflare Access
on the public hostname, with the tunnel route's "Enforce Access JWT
validation" switched on so cloudflared itself refuses requests without a valid
Access token. Here the gateway:

  * binds only to loopback (a LAN bind would expose every dashboard, with no
    login, to anyone on the network);
  * answers only loopback Host headers and the public hostnames it is given
    (--public-host / CYNO_GATEWAY_HOSTS), the DNS-rebinding rule the personal
    page enforces for itself;
  * refuses writes (any method but GET/HEAD/OPTIONS) whose Origin header is
    another site;
  * sends Host as the module's loopback address, so module-side host checks
    keep working, and passes the public host in X-Forwarded-Host;
  * streams each response as it arrives, so /api/events (SSE) works.

Standalone (e.g. beside a combined_server that predates the gateway):
  PYTHONPATH=. .venv/bin/python -m UI.gateway --port 8800 --public-host trading.example.com
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8800
DEFAULT_HUB_PORT = 8764
HOSTS_ENV = "CYNO_GATEWAY_HOSTS"
_LOOPBACK_NAMES = frozenset({"localhost"})
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
})
_CONNECT_TIMEOUT = 5.0
# Longest legitimate wait between upstream bytes: the hub's start/stop calls
# block up to 120 s (swing warm-up), and SSE streams can sit quiet between
# events. EventSource reconnects by itself if a quiet stream is cut.
_READ_TIMEOUT = 300.0
_CHUNK = 64 * 1024
_MAX_BODY = 8 * 1024 * 1024


def default_routes() -> dict[str, int]:
    """Navigation key -> default dashboard port, from the shared sidebar."""
    from UI.ui_chrome import NAV_SECTIONS

    return {key: port for _, items in NAV_SECTIONS for _, port, _, key in items}


def parse_hosts(value: str | None) -> frozenset[str]:
    """Comma-separated hostnames -> normalized set (lowercase, no trailing dot)."""
    return frozenset(h.strip().lower().rstrip(".") for h in (value or "").split(",") if h.strip())


def host_name(header: str) -> str:
    """Host header -> bare lowercase hostname (port and IPv6 brackets removed)."""
    h = header.strip().lower()
    if h.startswith("["):
        return h[1:].split("]", 1)[0]
    return h.split(":", 1)[0]


def is_loopback(host: str) -> bool:
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _netloc(value: str, default_ports: tuple[str, ...] = (":80", ":443")) -> str:
    v = value.strip().lower()
    for suffix in default_ports:
        if v.endswith(suffix):
            return v[: -len(suffix)]
    return v


def resolve(target: str, routes: dict[str, int], hub_port: int) -> tuple[str, int | None, str, str]:
    """Request target -> (action, port, upstream target or redirect location, prefix).

    action is "proxy" or "redirect". Unknown first segments go to the hub with
    the path unchanged, so the hub's own routes need no prefix.
    """
    parts = urlsplit(target)
    query = f"?{parts.query}" if parts.query else ""
    seg, slash, rest = (parts.path or "/")[1:].partition("/")
    if seg in routes:
        if not slash:
            return "redirect", None, f"/{seg}/{query}", f"/{seg}"
        return "proxy", routes[seg], f"/{rest}{query}", f"/{seg}"
    return "proxy", hub_port, target, ""


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True  # long-lived SSE relays must not block shutdown

    def __init__(self, address: tuple[str, int], *, routes: dict[str, int], hub_port: int,
                 public_hosts: frozenset[str], upstream_host: str) -> None:
        if not is_loopback(address[0]):
            raise ValueError(f"gateway must bind to loopback, not {address[0]!r}: the tunnel "
                             "connects locally and a LAN bind would skip Cloudflare Access")
        clash = [k for k in routes if k in {"", "api", "static", "architecture", "index.html"}]
        if clash:
            raise ValueError(f"route keys collide with hub paths: {clash}")
        self.routes = dict(routes)
        self.hub_port = hub_port
        self.public_hosts = public_hosts
        self.upstream_host = upstream_host
        super().__init__(address, GatewayHandler)

    def host_allowed(self, host: str) -> bool:
        return is_loopback(host) or host in self.public_hosts


class GatewayHandler(BaseHTTPRequestHandler):
    server: GatewayServer
    # HTTP/1.0: one request per connection; a body without Content-Length ends
    # when the connection closes, which is how SSE streams through unchanged.
    protocol_version = "HTTP/1.0"
    timeout = 60  # client socket: a stalled sender cannot pin a thread forever

    def log_message(self, fmt, *args):  # noqa: D401 - stdlib hook
        logger.debug("%s " + fmt, self.address_string(), *args)

    def do_GET(self):  # noqa: N802
        self._proxy()

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

    def _error(self, status: int, message: str) -> None:
        body = (message + "\n").encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:  # non-browser clients send none; browsers always do on writes
            return True
        o = urlsplit(origin)
        return o.scheme in ("http", "https") and _netloc(o.netloc) == _netloc(self.headers.get("Host") or "")

    def _proxy(self) -> None:
        host_header = self.headers.get("Host") or ""
        host = host_name(host_header)
        if not self.server.host_allowed(host):
            logger.warning("Gateway refused Host %r from %s", host_header, self.client_address[0])
            self._error(HTTPStatus.MISDIRECTED_REQUEST,
                        f"Host {host!r} is not served here. Add it to {HOSTS_ENV} or --gateway-public-host.")
            return
        if not self.path.startswith("/"):
            self._error(HTTPStatus.BAD_REQUEST, "origin-form request target required")
            return
        if self.command not in _SAFE_METHODS and not self._same_origin():
            logger.warning("Gateway refused cross-origin %s %s (Origin %r)",
                           self.command, self.path, self.headers.get("Origin"))
            self._error(HTTPStatus.FORBIDDEN, "cross-origin write refused")
            return
        action, port, target, prefix = resolve(self.path, self.server.routes, self.server.hub_port)
        if action == "redirect":
            try:
                self.send_response(HTTPStatus.PERMANENT_REDIRECT)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self._error(HTTPStatus.LENGTH_REQUIRED, "request body needs Content-Length")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "bad Content-Length")
            return
        if length < 0 or length > _MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
            return
        body = self.rfile.read(length) if length else None
        conn = http.client.HTTPConnection(self.server.upstream_host, port, timeout=_CONNECT_TIMEOUT)
        try:
            conn.connect()
            conn.sock.settimeout(_READ_TIMEOUT)
            self._send_upstream(conn, target, port, prefix, host_header, body)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            logger.warning("Gateway upstream %s:%s unavailable for %s: %s",
                           self.server.upstream_host, port, self.path, exc)
            self._error(HTTPStatus.BAD_GATEWAY, f"Dashboard on port {port} is not answering ({exc}).")
            return
        try:
            self._relay(resp, prefix)
        finally:
            conn.close()

    def _send_upstream(self, conn: http.client.HTTPConnection, target: str, port: int,
                       prefix: str, host_header: str, body: bytes | None) -> None:
        drop = _HOP_BY_HOP | {"host", "content-length", "x-forwarded-host", "x-forwarded-prefix"}
        drop |= {t.strip().lower() for t in (self.headers.get("Connection") or "").split(",") if t.strip()}
        upstream = self.server.upstream_host
        upstream = f"[{upstream}]" if ":" in upstream else upstream
        conn.putrequest(self.command, target, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", f"{upstream}:{port}")
        for key, value in self.headers.items():
            if key.lower() not in drop:
                conn.putheader(key, value)
        conn.putheader("X-Forwarded-Host", host_header)
        conn.putheader("X-Forwarded-Prefix", prefix or "/")
        if body is not None or self.command in ("POST", "PUT", "PATCH"):
            conn.putheader("Content-Length", str(len(body or b"")))
        conn.endheaders(body)

    def _relay(self, resp: http.client.HTTPResponse, prefix: str) -> None:
        try:
            self.send_response_only(resp.status, resp.reason)
            for key, value in resp.getheaders():
                lk = key.lower()
                if lk in _HOP_BY_HOP:
                    continue
                if lk == "location" and prefix and value.startswith("/") and not value.startswith("//"):
                    value = prefix + value
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.log_request(resp.status)
            if self.command == "HEAD":
                return
            while True:
                chunk = resp.read1(_CHUNK)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # browser went away (closed tab, EventSource reconnect)
        except (OSError, http.client.HTTPException) as exc:
            self.close_connection = True  # upstream stalled or died mid-body; headers are already sent
            logger.warning("Gateway relay for %s ended early: %s", self.path, exc)


def make_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT, *,
                routes: dict[str, int] | None = None, hub_port: int = DEFAULT_HUB_PORT,
                public_hosts: frozenset[str] | set[str] | None = None,
                upstream_host: str = "127.0.0.1") -> GatewayServer:
    hosts = frozenset(public_hosts) if public_hosts is not None else parse_hosts(os.environ.get(HOSTS_ENV))
    return GatewayServer((host, port), routes=default_routes() if routes is None else routes,
                         hub_port=hub_port, public_hosts=hosts, upstream_host=upstream_host)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--hub-port", type=int, default=DEFAULT_HUB_PORT)
    parser.add_argument("--public-host", action="append", default=[],
                        help=f"Public hostname to answer (repeatable); adds to ${HOSTS_ENV}.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    hosts = parse_hosts(os.environ.get(HOSTS_ENV)) | parse_hosts(",".join(args.public_host))
    server = make_server(args.host, args.port, hub_port=args.hub_port, public_hosts=hosts)
    logger.info("Gateway: http://%s:%d -> hub :%d + %s", args.host, args.port, args.hub_port,
                ", ".join(f"/{k}/ :{p}" for k, p in server.routes.items()))
    if not hosts:
        logger.warning("No public host configured: tunnel requests will get 421 until %s is set", HOSTS_ENV)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
