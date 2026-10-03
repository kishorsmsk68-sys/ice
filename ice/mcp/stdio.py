"""Minimal JSON-RPC stdio transport for local MCP servers."""

from __future__ import annotations

import json
import subprocess
import threading
from typing import Any

from ice.mcp.types import MCPTool, MCPToolResult


class StdioMCPConnection:
    """Connect Ice to an MCP server launched as a local subprocess."""

    def __init__(self, command: list[str], cwd: str | None = None, env: dict[str, str] | None = None):
        self.command = command
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 0
        self._io_lock = threading.RLock()
        self._request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "ice", "version": "0.1.0"}})
        self._notify("notifications/initialized", {})

    def _send(self, message: dict[str, Any]) -> None:
        if not self.process.stdin:
            raise RuntimeError("MCP process stdin is closed")
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _read(self) -> dict[str, Any]:
        if not self.process.stdout:
            raise RuntimeError("MCP process stdout is closed")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed its stdout")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(str(message["error"]))
        return message

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        # One stdio connection is shared by the agent and notification
        # watcher. A request and its response must be atomic; interleaving two
        # callers corrupts JSON lines and produces errors at random columns.
        with self._io_lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            while True:
                message = self._read()
                if message.get("id") == request_id:
                    return message.get("result", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        with self._io_lock:
            self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def list_tools(self) -> list[MCPTool]:
        result = self._request("tools/list", {})
        return [
            MCPTool(
                name=item["name"],
                description=item.get("description", ""),
                input_schema=item.get("inputSchema", {}),
            )
            for item in result.get("tools", [])
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPToolResult:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        return MCPToolResult(
            content=result.get("content", []),
            structured_content=result.get("structuredContent"),
            is_error=bool(result.get("isError", False)),
        )

    def close(self) -> None:
        self.process.terminate()
