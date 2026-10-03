"""Gmail MCP capability profile and least-privilege tool policy."""

from __future__ import annotations

from dataclasses import replace

from ice.mcp.registry import MCPRegistry, MCPServer
from ice.mcp.types import MCPRisk, MCPTool


GMAIL_ALLOWED_TOOLS = {
    "search_messages",
    "read_message",
    "read_latest_message",
    "list_threads",
    "list_labels",
    "create_draft",
    "send_draft",
    "send_message",
    "trash_message",
    "delete_message",
}


def gmail_tool_policy(tool: MCPTool) -> MCPTool:
    """Apply Ice's Gmail-specific risk classification to discovered tools."""
    name = tool.name.lower()
    if name in {"search_messages", "read_message", "read_latest_message", "list_threads", "list_labels"}:
        return replace(tool, risk=MCPRisk.READ, requires_approval=False, capability="gmail.read")
    if name == "create_draft":
        return replace(tool, risk=MCPRisk.DRAFT, requires_approval=False, capability="gmail.compose")
    if name in {"send_draft", "send_message", "trash_message"}:
        return replace(tool, risk=MCPRisk.WRITE, requires_approval=True, capability="gmail.write")
    if name == "delete_message":
        return replace(tool, risk=MCPRisk.DESTRUCTIVE, requires_approval=True, capability="gmail.delete")
    return tool


def register_gmail(registry: MCPRegistry, connection) -> MCPServer:
    """Register Gmail with its allowlist and risk transform."""
    return registry.register(
        "gmail",
        connection,
        allowed_tools=GMAIL_ALLOWED_TOOLS,
        tool_transform=gmail_tool_policy,
    )
