from pathlib import Path

import pytest

from ice.mcp.audit import MCPAuditLog
from ice.mcp.host import MCPApprovalRequired, MCPHost
from ice.mcp.registry import MCPRegistry
from ice.mcp.servers.gmail import gmail_tool_policy, register_gmail
from ice.mcp.types import MCPRisk, MCPTool, MCPToolResult


class FakeConnection:
    def __init__(self):
        self.calls = []

    def list_tools(self):
        return [
            gmail_tool_policy(MCPTool("search_messages", "Search Gmail")),
            gmail_tool_policy(MCPTool("send_draft", "Send draft")),
            gmail_tool_policy(MCPTool("delete_message", "Delete message")),
        ]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return MCPToolResult(structured_content={"ok": True})


def build_host(tmp_path: Path, approved=False):
    connection = FakeConnection()
    registry = MCPRegistry()
    register_gmail(registry, connection)
    return MCPHost(
        registry,
        audit=MCPAuditLog(tmp_path / "mcp.jsonl"),
        approval_handler=lambda *_: approved,
    ), connection


def test_read_tool_executes_without_approval(tmp_path):
    host, connection = build_host(tmp_path)

    result = host.call("gmail", "search_messages", {"query": "from:alice"}, task_id="task-1")

    assert result.structured_content == {"ok": True}
    assert connection.calls == [("search_messages", {"query": "from:alice"})]


def test_send_tool_requires_and_rejects_approval(tmp_path):
    host, connection = build_host(tmp_path, approved=False)

    with pytest.raises(MCPApprovalRequired):
        host.call("gmail", "send_draft", {"draft_id": "d1"}, task_id="task-2")

    assert connection.calls == []


def test_delete_is_disabled_by_default(tmp_path):
    host, _ = build_host(tmp_path, approved=True)

    with pytest.raises(Exception, match="Destructive MCP tool is disabled"):
        host.call("gmail", "delete_message", {"message_id": "m1"})


def test_audit_records_completion(tmp_path):
    host, _ = build_host(tmp_path)
    host.call("gmail", "search_messages", {"query": "is:unread"})

    content = (tmp_path / "mcp.jsonl").read_text(encoding="utf-8")
    assert "mcp_call_proposed" in content
    assert "mcp_call_completed" in content


def test_read_tool_retries_transient_failure_and_logs(tmp_path, monkeypatch):
    from unittest.mock import patch

    host, connection = build_host(tmp_path)
    attempts = {"count": 0}
    orig_call = connection.call_tool

    def flaky_call(name, arguments):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("temporary glitch")
        return orig_call(name, arguments)

    monkeypatch.setattr(connection, "call_tool", flaky_call)
    with patch("ice.mcp.host.time.sleep") as mock_sleep:
        result = host.call("gmail", "search_messages", {"query": "is:unread"}, task_id="task-retry")

    assert result.structured_content == {"ok": True}
    assert attempts["count"] == 2
    assert mock_sleep.called
    audit_text = (tmp_path / "mcp.jsonl").read_text(encoding="utf-8")
    assert "mcp_call_failed" in audit_text
    assert "mcp_call_completed" in audit_text
