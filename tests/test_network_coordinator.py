"""Real end-to-end tests for NetworkCoordinator & NetworkNode on 127.0.0.1 (no mocks)."""

from __future__ import annotations

import threading

from ice.network import NetworkCoordinator, NetworkNode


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
