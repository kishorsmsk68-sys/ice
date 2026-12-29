"""Tests for Task 1: Dashboard security hardening in ice/ui_server.py."""

from __future__ import annotations

import http.client
import json
from unittest.mock import patch

import pytest

from ice.ui_server import UIServer


@pytest.fixture()
def running_ui():
    ui = UIServer(port=0)
    ui.start()
    assert ui._server is not None
    port = ui._server.server_address[1]
    try:
        yield ui, port
    finally:
        ui.stop()


def _req(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    hdrs = dict(headers or {})
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_headers, data


def test_default_host_is_loopback():
    ui = UIServer()
    assert ui.host == "127.0.0.1"
    assert len(ui.auth_token) >= 32


def test_no_wildcard_cors_header(running_ui):
    ui, port = running_ui
    for path in ("/", "/status"):
        status, headers, _ = _req(port, "GET", path)
        assert status == 200
        assert "access-control-allow-origin" not in headers
    status, headers, _ = _req(port, "OPTIONS", "/command")
    assert status == 204
    assert "access-control-allow-origin" not in headers


def test_dashboard_html_embeds_token_and_uses_it(running_ui):
    ui, port = running_ui
    status, _, data = _req(port, "GET", "/")
    html = data.decode("utf-8")
    assert status == 200
    assert ui.auth_token in html
    assert "__ICE_UI_TOKEN__" not in html
    assert "/events?token=" in html
    assert "'X-Ice-Token': ICE_TOKEN" in html


def test_rejects_foreign_host_and_origin(running_ui):
    ui, port = running_ui
    status, _, _ = _req(port, "GET", "/status", headers={"Host": "evil.example.com"})
    assert status == 403
    status, _, _ = _req(
        port,
        "POST",
        "/command",
        body={"text": "hello"},
        headers={"Origin": "https://evil.example.com", "X-Ice-Token": ui.auth_token},
    )
    assert status == 403
    status, _, _ = _req(
        port,
        "OPTIONS",
        "/command",
        headers={"Origin": "https://evil.example.com"},
    )
    assert status == 403


def test_events_and_post_routes_require_valid_token(running_ui):
    ui, port = running_ui

    # /events without token or with wrong token -> 401
    status, _, _ = _req(port, "GET", "/events")
    assert status == 401
    status, _, _ = _req(port, "GET", "/events?token=wrong")
    assert status == 401

    # Every POST route without token or with wrong token -> 401
    for route, payload in (
        ("/command", {"text": "ping"}),
        ("/vision", {"frame": ""}),
        ("/gesture", {"hands": []}),
    ):
        status, _, _ = _req(port, "POST", route, body=payload)
        assert status == 401, route
        status, _, _ = _req(port, "POST", route, body=payload, headers={"X-Ice-Token": "wrong"})
        assert status == 401, route

    # Valid token succeeds on /command (mock get_ui so test stays isolated)
    with patch("ice.ui_server.get_ui", return_value=ui):
        status, headers, _ = _req(
            port,
            "POST",
            "/command",
            body={"text": "test cmd"},
            headers={"X-Ice-Token": ui.auth_token},
        )
    assert status == 200
    assert "access-control-allow-origin" not in headers
    assert ui.pop_command() == "test cmd"

    # Valid token succeeds on /vision and /gesture with mocks
    with patch("ice.face_recognition_server.process_frame", return_value={"user": None, "confidence": 0.0}):
        status, _, _ = _req(
            port, "POST", "/vision", body={"frame": ""}, headers={"X-Ice-Token": ui.auth_token}
        )
    assert status == 200

    with patch("ice.gesture_controller.process_gesture", return_value={"ok": True}):
        status, _, _ = _req(
            port, "POST", "/gesture", body={"hands": []}, headers={"X-Ice-Token": ui.auth_token}
        )
    assert status == 200


def test_events_accepts_valid_token_header(running_ui):
    ui, port = running_ui
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    conn.request("GET", f"/events?token={ui.auth_token}")
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("Access-Control-Allow-Origin") is None
    assert "text/event-stream" in (resp.getheader("Content-Type") or "")
    conn.close()


def test_command_responds_while_events_sse_is_open(running_ui):
    """Task 2: ThreadingHTTPServer handles /command and /status while /events SSE stays open."""
    ui, port = running_ui
    sse = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    sse.request("GET", f"/events?token={ui.auth_token}")
    sse_resp = sse.getresponse()
    assert sse_resp.status == 200
    assert "text/event-stream" in (sse_resp.getheader("Content-Type") or "")
    try:
        with patch("ice.ui_server.get_ui", return_value=ui):
            status, _, _ = _req(
                port,
                "POST",
                "/command",
                body={"text": "concurrent command"},
                headers={"X-Ice-Token": ui.auth_token},
            )
        assert status == 200
        assert ui.pop_command() == "concurrent command"

        status, _, body = _req(port, "GET", "/status")
        assert status == 200
        payload = json.loads(body.decode("utf-8"))
        assert payload["status"] == "ok"
        assert payload["clients"] >= 1
    finally:
        sse.close()
