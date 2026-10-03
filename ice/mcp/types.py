"""Typed MCP contracts used by Ice's host and service adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class MCPRisk(str, Enum):
    READ = "read"
    DRAFT = "draft"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


@dataclass(frozen=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    risk: MCPRisk = MCPRisk.READ
    requires_approval: bool = False
    capability: str = ""

    def action_name(self, server: str) -> str:
        return f"mcp:{server}.{self.name}"


@dataclass(frozen=True)
class MCPToolResult:
    content: list[dict[str, Any]] = field(default_factory=list)
    structured_content: dict[str, Any] | None = None
    is_error: bool = False


class MCPConnection(Protocol):
    """Connection boundary implemented by stdio or remote MCP transports."""

    def list_tools(self) -> list[MCPTool]:
        ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPToolResult:
        ...
