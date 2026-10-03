"""MCP server and tool registry with explicit capability allowlists."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ice.mcp.types import MCPConnection, MCPTool


@dataclass
class MCPServer:
    name: str
    connection: MCPConnection
    allowed_tools: set[str] = field(default_factory=set)
    tool_transform: Callable[[MCPTool], MCPTool] | None = None
    tools: dict[str, MCPTool] = field(default_factory=dict)

    def refresh(self) -> list[MCPTool]:
        discovered = self.connection.list_tools()
        self.tools = {}
        for tool in discovered:
            if self.allowed_tools and tool.name not in self.allowed_tools:
                continue
            if self.tool_transform:
                tool = self.tool_transform(tool)
            self.tools[tool.name] = tool
        return list(self.tools.values())


class MCPRegistry:
    def __init__(self) -> None:
        self._servers: dict[str, MCPServer] = {}

    def register(
        self,
        name: str,
        connection: MCPConnection,
        allowed_tools: set[str] | None = None,
        tool_transform: Callable[[MCPTool], MCPTool] | None = None,
    ) -> MCPServer:
        server = MCPServer(
            name=name,
            connection=connection,
            allowed_tools=allowed_tools or set(),
            tool_transform=tool_transform,
        )
        self._servers[name] = server
        server.refresh()
        return server

    def get(self, server_name: str) -> MCPServer:
        try:
            return self._servers[server_name]
        except KeyError as exc:
            raise KeyError(f"MCP server is not registered: {server_name}") from exc

    def resolve(self, server_name: str, tool_name: str) -> MCPTool:
        server = self.get(server_name)
        try:
            return server.tools[tool_name]
        except KeyError as exc:
            raise KeyError(f"MCP tool is not allowed: {server_name}.{tool_name}") from exc

    def tools(self) -> list[tuple[str, MCPTool]]:
        return [
            (server_name, tool)
            for server_name, server in self._servers.items()
            for tool in server.tools.values()
        ]
