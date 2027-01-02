"""Real end-to-end tests for NetworkCoordinator & NetworkNode on 127.0.0.1 (no mocks)."""

from __future__ import annotations

import socket
import threading
import pytest

import ice.network as network_mod
from ice.network import (
    NetworkCoordinator,
    NetworkNode,
    broadcast_coordinator,
    parse_coordinator_address,
    resolve_coordinator_host,
)


def test_real_coordinator_and_node_wrong_secret_right_secret_and_full_handoff():
    coord = NetworkCoordinator(port=0, shared_secret="real-secret-123", host="127.0.0.1")
    coord.start(advertise_mdns=False)
    assert coord.bound_port is not None and coord.bound_port > 0

    deact_a = threading.Event()
    act_b = threading.Event()
    received_stack: list[str] = []

    bad_node = NetworkNode("bad-pc", lambda stack: None, lambda: None, shared_secret="wrong-secret")
    node_a = NetworkNode("desktop", lambda stack: None, deact_a.set, shared_secret="real-secret-123")
    node_b = NetworkNode(
        "laptop",
        lambda stack: (received_stack.extend(stack), act_b.set()),
        lambda: None,
        shared_secret="real-secret-123",
    )

    try:
        # 1. Wrong secret -> rejected
        bad_node.start("127.0.0.1", coord.bound_port)
        assert bad_node.wait_until_ready(timeout=3.0) is False
        assert bad_node.last_error == "unauthorized"
        assert "bad-pc" not in coord.registry

        # 2. Right secret -> both registered
        node_a.start("127.0.0.1", coord.bound_port)
        assert node_a.wait_until_ready(timeout=3.0) is True
        node_b.start("127.0.0.1", coord.bound_port)
        assert node_b.wait_until_ready(timeout=3.0) is True
        assert "desktop" in coord.registry and "laptop" in coord.registry

        # 3. Unknown target -> returns False
        assert node_a.request_handoff("ghost-pc", ["queued task"], timeout=2.0) is False
        assert node_a.last_error == "target_not_found"

        # 4. Full valid handoff desktop -> laptop -> returns True and delivers task_stack
        assert node_a.request_handoff("laptop", ["open notes", "check mail"], timeout=2.0) is True
        assert deact_a.wait(timeout=2.0)
        assert act_b.wait(timeout=2.0)
        assert received_stack == ["open notes", "check mail"]
    finally:
        bad_node.stop()
        node_a.stop()
        node_b.stop()
        coord.stop()


def test_real_node_request_handoff_when_disconnected_returns_false():
    node = NetworkNode("lonely", lambda stack: None, lambda: None, shared_secret="real-secret-123")
    assert node.request_handoff("laptop", ["task"], timeout=1.0) is False
    assert node.last_error == "disconnected"


def test_real_coordinator_fails_closed_when_no_secret_configured(monkeypatch):
    monkeypatch.delenv("ICE_COORDINATOR_SECRET", raising=False)
    coord = NetworkCoordinator(port=0, host="127.0.0.1")
    coord.start(advertise_mdns=False)
    assert coord.bound_port is not None
    node = NetworkNode("dev-x", lambda stack: None, lambda: None, shared_secret="")
    try:
        node.start("127.0.0.1", coord.bound_port)
        assert node.wait_until_ready(timeout=3.0) is False
        assert node.last_error == "unauthorized"
        assert coord.registry == {}
    finally:
        node.stop()
        coord.stop()


def test_coordinator_host_default_and_env(monkeypatch):
    monkeypatch.delenv("ICE_COORDINATOR_HOST", raising=False)
    assert resolve_coordinator_host() == "127.0.0.1"
    coord = NetworkCoordinator(port=0, shared_secret="s")
    assert coord.host == "127.0.0.1"

    monkeypatch.setenv("ICE_COORDINATOR_HOST", "100.64.0.42")
    assert resolve_coordinator_host() == "100.64.0.42"
    coord2 = NetworkCoordinator(port=0, shared_secret="s")
    assert coord2.host == "100.64.0.42"


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", " 0.0.0.0 "])
def test_coordinator_host_rejects_wildcard(monkeypatch, bad_host):
    monkeypatch.setenv("ICE_COORDINATOR_HOST", bad_host)
    with pytest.raises(ValueError, match="wildcard"):
        resolve_coordinator_host()
    with pytest.raises(ValueError, match="wildcard"):
        NetworkCoordinator(port=0, shared_secret="s")
    with pytest.raises(ValueError, match="wildcard"):
        broadcast_coordinator(8765)


def test_broadcast_coordinator_advertises_ice_coordinator_host(monkeypatch):
    monkeypatch.setenv("ICE_COORDINATOR_HOST", "100.64.0.42")
    captured = {}

    class FakeZeroconf:
        def register_service(self, info):
            captured["info"] = info

        def close(self):
            pass

    monkeypatch.setattr(network_mod, "Zeroconf", FakeZeroconf)
    broadcast_coordinator(8765)
    info = captured["info"]
    assert [socket.inet_ntoa(a) for a in info.addresses] == ["100.64.0.42"]
    assert info.port == 8765


def test_parse_coordinator_address_and_rejections(monkeypatch):
    monkeypatch.delenv("ICE_COORDINATOR_ADDRESS", raising=False)
    assert parse_coordinator_address() is None
    assert parse_coordinator_address("100.64.0.5") == ("100.64.0.5", 8765)
    assert parse_coordinator_address("100.64.0.5:9001") == ("100.64.0.5", 9001)
    assert parse_coordinator_address("ws://100.64.0.5:9002") == ("100.64.0.5", 9002)

    monkeypatch.setenv("ICE_COORDINATOR_ADDRESS", "100.64.0.9:8888")
    assert parse_coordinator_address() == ("100.64.0.9", 8888)

    with pytest.raises(ValueError, match="Invalid coordinator address"):
        parse_coordinator_address("0.0.0.0:8765")
    with pytest.raises(ValueError, match="Unsupported coordinator scheme"):
        parse_coordinator_address("wss://100.64.0.5:8765")


def test_real_node_connects_directly_without_mdns(monkeypatch):
    monkeypatch.setenv("ICE_COORDINATOR_HOST", "127.0.0.1")
    coord = NetworkCoordinator(port=0, shared_secret="direct-secret")
    coord.start(advertise_mdns=False)
    assert coord.bound_port is not None

    monkeypatch.setenv("ICE_COORDINATOR_ADDRESS", f"127.0.0.1:{coord.bound_port}")
    node = NetworkNode("tailscale-laptop", lambda stack: None, lambda: None, shared_secret="direct-secret")
    try:
        node.start()
        assert node.wait_until_ready(timeout=3.0) is True
        assert "tailscale-laptop" in coord.registry
    finally:
        node.stop()
        coord.stop()


def test_node_rejects_missing_or_wildcard_address(monkeypatch):
    monkeypatch.delenv("ICE_COORDINATOR_ADDRESS", raising=False)
    node = NetworkNode("no-addr", lambda stack: None, lambda: None, shared_secret="s")
    with pytest.raises(ValueError, match="Coordinator address is required"):
        node.start()
    with pytest.raises(ValueError, match="wildcard"):
        node.start("0.0.0.0", 8765)


def test_agent_module_imports_os_for_multidevice_flag(monkeypatch):
    import ice.agent as agent_mod
    monkeypatch.delenv("ICE_MULTIDEVICE_ENABLED", raising=False)
    assert agent_mod.os.environ.get("ICE_MULTIDEVICE_ENABLED", "") == ""
