"""Robust JSON-RPC stdio transport for local MCP servers."""

from __future__ import annotations

import collections
import json
import queue
import subprocess
import threading
import time
from typing import Any

from loguru import logger
from ice.mcp.types import MCPTool, MCPToolResult


class StdioMCPConnection:
    """Connect Ice to an MCP server launched as a local subprocess."""

    def __init__(
        self,
        command: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        default_timeout: float = 30.0,
    ):
        self.command = command
        self.default_timeout = default_timeout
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

        # Stderr continuous consumption to prevent pipe buffer deadlocks
        self._stderr_ring_buffer: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_lock = threading.Lock()
        self._stderr_thread = threading.Thread(
            target=self._stderr_reader_loop, daemon=True, name="mcp-stderr-reader"
        )
        self._stderr_thread.start()

        # Stdout background queue to support timeouts on Windows pipes
        self._stdout_queue: queue.Queue[str | None] = queue.Queue(maxsize=1000)
        self._stdout_thread = threading.Thread(
            target=self._stdout_reader_loop, daemon=True, name="mcp-stdout-reader"
        )
        self._stdout_thread.start()

        self._request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "ice", "version": "0.1.0"}},
            timeout=self.default_timeout,
        )
        self._notify("notifications/initialized", {})

    def _stderr_reader_loop(self) -> None:
        if not self.process.stderr:
            return
        try:
            for raw_line in self.process.stderr:
                if not raw_line:
                    break
                line = raw_line.rstrip("\r\n")
                with self._stderr_lock:
                    self._stderr_ring_buffer.append(line)
                proc_name = self.command[0] if self.command else "proc"
                logger.debug(f"[MCP {proc_name} stderr] {line}")
        except Exception as exc:
            logger.debug(f"[MCP stderr reader exit] {exc}")

    def _stdout_reader_loop(self) -> None:
        if not self.process.stdout:
            self._stdout_queue.put(None)
            return
        try:
            for raw_line in self.process.stdout:
                self._stdout_queue.put(raw_line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def get_stderr_tail(self, n: int = 20) -> list[str]:
        with self._stderr_lock:
            return list(self._stderr_ring_buffer)[-n:]

    def get_stderr_tail_str(self, n: int = 20) -> str:
        tail = self.get_stderr_tail(n)
        return "\n".join(tail) if tail else "(no stderr output recorded)"

    def _send(self, message: dict[str, Any]) -> None:
        if not self.process.stdin or self.process.stdin.closed:
            raise RuntimeError("MCP process stdin is closed")
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _read(self, timeout: float | None = None) -> dict[str, Any]:
        eff_timeout = timeout if timeout is not None else self.default_timeout
        while True:
            try:
                line = self._stdout_queue.get(timeout=eff_timeout)
            except queue.Empty:
                raise TimeoutError(
                    f"MCP server response timed out after {eff_timeout}s.\n"
                    f"Stderr tail:\n{self.get_stderr_tail_str()}"
                )

            if line is None:
                raise RuntimeError(
                    f"MCP server closed its stdout.\n"
                    f"Stderr tail:\n{self.get_stderr_tail_str()}"
                )

            stripped = line.strip()
            if not stripped:
                continue

            try:
                message = json.loads(stripped)
            except json.JSONDecodeError as exc:
                logger.warning(f"[MCP] Ignored malformed non-JSON stdout line: {stripped!r} ({exc})")
                continue

            if "error" in message:
                raise RuntimeError(str(message["error"]))
            return message

    def _request(self, method: str, params: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        with self._io_lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            while True:
                message = self._read(timeout=timeout)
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
        try:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
        except Exception:
            pass
        try:
            self.process.terminate()
            self.process.wait(timeout=2.0)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass
