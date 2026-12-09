"""Idle broker maintenance logs connection errors in one line.

2026-12-08: two Alpaca connect timeouts during an overnight network blip each put
a ~50-line chained urllib traceback on the console. The loop retries on its next
cycle and the audit event keeps the traceback, so only errors that got an HTTP
response (which can be real faults: auth, refusal, 5xx) keep exc_info in the log.
"""

from __future__ import annotations

import http.client
import socket
import urllib.error

import pytest

from UI.live_dashboard import _is_connection_error


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.URLError(TimeoutError("timed out")),
        urllib.error.URLError(ConnectionRefusedError(111, "refused")),
        TimeoutError("timed out"),
        socket.timeout("timed out"),
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        ConnectionResetError(104, "reset"),
    ],
)
def test_no_response_failures_are_connection_errors(exc):
    assert _is_connection_error(exc)


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.HTTPError("https://paper-api.alpaca.markets/v2/positions", 403, "Forbidden", None, None),
        urllib.error.HTTPError("https://paper-api.alpaca.markets/v2/positions", 503, "Unavailable", None, None),
        KeyError("position"),
        ValueError("bad qty"),
    ],
)
def test_http_responses_and_code_faults_keep_their_traceback(exc):
    assert not _is_connection_error(exc)
