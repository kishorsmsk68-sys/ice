"""Factories for starting Ice's local Google MCP servers."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ice.mcp.host import MCPHost
from ice.mcp.registry import MCPRegistry
from ice.mcp.servers.gmail import register_gmail
from ice.mcp.servers.google_workspace import register_google_workspace
from ice.mcp.servers.rea import register_rea
from ice.mcp.stdio import StdioMCPConnection

# Project root = two levels up from this file (ice/mcp/bootstrap.py → d:\ice)
_ICE_ROOT = str(Path(__file__).resolve().parent.parent.parent)


def _host(
    module: str,
    register: Callable[[MCPRegistry, Any], Any],
    approval_handler=None,
    safety_checker=None,
) -> MCPHost:
    # Inherit current env so GMAIL_* vars already loaded by the main process
    # are visible to the subprocess; set cwd so load_dotenv() also finds .env.
    env = {**os.environ}
    connection = StdioMCPConnection([sys.executable, "-m", module], cwd=_ICE_ROOT, env=env)
    registry = MCPRegistry()
    register(registry, connection)
    return MCPHost(
        registry,
        approval_handler=approval_handler,
        safety_checker=safety_checker,
    )


def build_gmail_host(approval_handler=None, safety_checker=None) -> MCPHost:
    return _host(
        "ice.mcp.servers.gmail_server",
        register_gmail,
        approval_handler=approval_handler,
        safety_checker=safety_checker,
    )


def build_google_workspace_host(approval_handler=None, safety_checker=None) -> MCPHost:
    return _host(
        "ice.mcp.servers.google_workspace_server",
        register_google_workspace,
        approval_handler=approval_handler,
        safety_checker=safety_checker,
    )


def build_rea_host(
    approval_handler=None,
    safety_checker=None,
    command: list[str] | None = None,
) -> MCPHost:
    """Start and connect the REA MCP server (using npx -y rea-agents or custom command)."""
    env = {**os.environ}
    cmd = command or ["npx", "-y", "rea-agents"]
    connection = StdioMCPConnection(cmd, cwd=_ICE_ROOT, env=env)
    registry = MCPRegistry()
    register_rea(registry, connection)
    return MCPHost(
        registry,
        approval_handler=approval_handler,
        safety_checker=safety_checker,
    )
