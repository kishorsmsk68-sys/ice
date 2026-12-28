"""Lazy MCP runtime used by Ice's normal task-execution loop."""

from __future__ import annotations

from typing import Any

from loguru import logger

from ice.mcp.bootstrap import build_gmail_host, build_google_workspace_host, build_rea_host
from ice.mcp.host import MCPHost
from ice.mcp.types import MCPToolResult


class MCPRuntime:
    """Start service MCP hosts only when a task actually needs one."""

    def __init__(self, approval_handler=None, safety_checker=None) -> None:
        self.approval_handler = approval_handler
        self.safety_checker = safety_checker
        self._hosts: dict[str, MCPHost] = {}

    def configure(self, approval_handler=None, safety_checker=None) -> None:
        self.approval_handler = approval_handler
        self.safety_checker = safety_checker

    def _get_host(self, server: str) -> MCPHost:
        if server not in {"gmail", "google_workspace", "rea"}:
            raise ValueError(f"Unsupported MCP server: {server}")
        if server not in self._hosts:
            if server == "gmail":
                factory = build_gmail_host
            elif server == "google_workspace":
                factory = build_google_workspace_host
            else:
                factory = build_rea_host
            self._hosts[server] = factory(
                approval_handler=self.approval_handler,
                safety_checker=self.safety_checker,
            )
        return self._hosts[server]

    def call(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
        task_id: str = "",
    ) -> MCPToolResult:
        server, tool, arguments = self._normalize_call(server, tool, arguments or {})
        return self._get_host(server).call(server, tool, arguments, task_id=task_id)

    @staticmethod
    def _normalize_call(
        server: str, tool: str, arguments: dict[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        """Map common natural-language tool labels to real allowlisted tools."""
        if server == "gmail":
            aliases: dict[str, tuple[str, dict[str, Any]]] = {
                # ── inbox / list variants ──────────────────────────────────────
                "open_inbox":            ("search_messages", {"query": "in:inbox"}),
                "gmail_open_inbox":      ("search_messages", {"query": "in:inbox"}),
                "get_inbox":             ("search_messages", {"query": "in:inbox"}),
                "inbox":                 ("search_messages", {"query": "in:inbox"}),
                "list_inbox":            ("search_messages", {"query": "in:inbox"}),
                "check_inbox":           ("search_messages", {"query": "in:inbox"}),
                "gmail_search_inbox":    ("search_messages", {"query": "in:inbox"}),
                "gmail_list_messages":   ("search_messages", {"query": "in:anywhere"}),
                "list_messages":         ("search_messages", {"query": "in:anywhere"}),
                "list_emails":           ("search_messages", {"query": "in:inbox"}),
                "get_emails":            ("search_messages", {"query": "in:inbox"}),
                "search_inbox":          ("search_messages", {"query": "in:inbox"}),
                "gmail_list_threads":    ("list_threads", {}),
                "gmail_labels":          ("list_labels", {}),
                "get_labels":            ("list_labels", {}),
                # ── read latest / newest ──────────────────────────────────────
                "gmail_read_latest_message": ("read_latest_message", {}),
                "read_latest":           ("read_latest_message", {}),
                "get_latest_email":      ("read_latest_message", {}),
                "get_latest_message":    ("read_latest_message", {}),
                "latest_email":          ("read_latest_message", {}),
                "latest_message":        ("read_latest_message", {}),
                "newest_email":          ("read_latest_message", {}),
                "newest_message":        ("read_latest_message", {}),
                "read_email":            ("read_latest_message", {}),
                "open_email":            ("read_latest_message", {}),
                "open_latest_email":     ("read_latest_message", {}),
                "open_latest_message":   ("read_latest_message", {}),
            }
            if tool in aliases:
                normalized_tool, defaults = aliases[tool]
                merged = {**defaults, **arguments}
                return server, normalized_tool, merged
            # Strip a 'gmail_' prefix that the planner sometimes prepends
            stripped = tool.removeprefix("gmail_")
            if stripped in aliases:
                normalized_tool, defaults = aliases[stripped]
                merged = {**defaults, **arguments}
                return server, normalized_tool, merged
            if tool == "read_message" and str(arguments.get("message_id", "")).lower() in {
                "last", "latest", "newest", "recent",
            }:
                return server, "read_latest_message", {}
        if server == "google_workspace":
            # If the tool is a gmail tool called under google_workspace, remap server to gmail
            if tool.startswith("gmail."):
                return "gmail", tool.removeprefix("gmail."), arguments
            if tool in {"search_messages", "read_message", "read_latest_message", "send_message", "create_draft"}:
                return "gmail", tool, arguments
            aliases = {
                "calendar.get_events": ("calendar.list_events", {}),
                "calendar.search_events": ("calendar.list_events", {}),
                "drive.search": ("drive.search_files", {}),
                "drive.find_file": ("drive.search_files", {}),
                "docs.read_document": ("docs.get_document", {}),
                "sheets.read_values": ("sheets.get_values", {}),
            }
            if tool in aliases:
                normalized_tool, defaults = aliases[tool]
                merged = {**defaults, **arguments}
                return server, normalized_tool, merged
            # It also sometimes forgets the 'calendar.' prefix
            if tool == "get_events":
                return server, "calendar.list_events", arguments
            if tool == "list_events":
                return server, "calendar.list_events", arguments
        return server, tool, arguments


    def close(self) -> None:
        """Cleanly shut down all active MCP server connections."""
        for server_name, host in self._hosts.items():
            try:
                for name, server in host.registry._servers.items():
                    close_fn = getattr(server.connection, "close", None)
                    if close_fn:
                        close_fn()
                        logger.info(f"[MCPRuntime] Closed connection: {server_name}.{name}")
            except Exception as exc:
                logger.warning(f"[MCPRuntime] Error closing {server_name}: {exc}")
        self._hosts.clear()
        logger.info("[MCPRuntime] All MCP connections closed.")

    # Context manager support for use with `with MCPRuntime() as rt:`
    def __enter__(self) -> "MCPRuntime":
        return self

    def __exit__(self, *_) -> None:
        self.close()


_runtime = MCPRuntime()


def configure_mcp_runtime(approval_handler=None, safety_checker=None) -> MCPRuntime:
    _runtime.configure(approval_handler, safety_checker)
    return _runtime


def get_mcp_runtime() -> MCPRuntime:
    return _runtime

def get_mcp_status(server_name: str) -> bool:
    try:
        host = _runtime._get_host(server_name.lower().replace(" ", "_"))
        server = host.registry.get(server_name.lower().replace(" ", "_"))
        return len(server.tools) > 0
    except Exception:
        return False
