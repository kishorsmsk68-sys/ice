"""MCP host: discovery, policy, approval, execution, and audit."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from loguru import logger

from ice.mcp.audit import MCPAuditLog
from ice.config import cfg
from ice.mcp.policy import is_allowed, requires_approval
from ice.mcp.registry import MCPRegistry
from ice.mcp.types import MCPRisk, MCPToolResult


class MCPCallError(RuntimeError):
    """Raised when an MCP call is invalid or fails."""


class MCPApprovalRequired(MCPCallError):
    """Raised when a write call has no explicit approval."""


ApprovalHandler = Callable[[str, str, dict[str, Any], str], bool]
SafetyChecker = Callable[[str, dict[str, Any], str], bool]


class MCPHost:
    def __init__(
        self,
        registry: MCPRegistry,
        audit: MCPAuditLog | None = None,
        approval_handler: ApprovalHandler | None = None,
        safety_checker: SafetyChecker | None = None,
        allow_destructive: bool = False,
    ) -> None:
        self.registry = registry
        self.audit = audit or MCPAuditLog()
        self.approval_handler = approval_handler
        self.safety_checker = safety_checker
        self.allow_destructive = allow_destructive

    def call(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        task_id: str = "",
    ) -> MCPToolResult:
        arguments = arguments or {}
        tool = self.registry.resolve(server_name, tool_name)
        if not is_allowed(tool, self.allow_destructive):
            raise MCPCallError(f"Destructive MCP tool is disabled: {server_name}.{tool_name}")

        action = tool.action_name(server_name)
        reason = f"MCP {tool.risk.value} action: {server_name}.{tool_name}"
        self.audit.record(
            "mcp_call_proposed",
            task_id=task_id,
            server=server_name,
            tool=tool_name,
            risk=tool.risk.value,
            arguments=arguments,
        )

        if self.safety_checker and not self.safety_checker(action, arguments, reason):
            self.audit.record("mcp_call_denied", task_id=task_id, server=server_name, tool=tool_name)
            raise MCPApprovalRequired(f"Safety policy denied: {action}")

        if requires_approval(tool):
            if self.approval_handler is None:
                self.audit.record("mcp_call_denied", task_id=task_id, server=server_name, tool=tool_name)
                raise MCPApprovalRequired(f"Approval required: {action}")
            if not self.approval_handler(server_name, tool_name, arguments, reason):
                self.audit.record("mcp_call_denied", task_id=task_id, server=server_name, tool=tool_name)
                raise MCPApprovalRequired(f"User denied: {action}")

        # Only idempotent reads may be retried. Retrying a write could create
        # duplicate mail, calendar events, documents, or payments. A failed
        # read is retried with bounded backoff to handle a briefly unavailable
        # local MCP subprocess or Google API connection.
        max_attempts = 1
        if tool.risk == MCPRisk.READ:
            max_attempts += cfg.production.mcp_read_retries

        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = self.registry.get(server_name).connection.call_tool(tool_name, arguments)
                break
            except Exception as exc:
                last_error = exc
                self.audit.record(
                    "mcp_call_failed",
                    task_id=task_id,
                    server=server_name,
                    tool=tool_name,
                    attempt=attempt,
                    retrying=attempt < max_attempts,
                    error=str(exc),
                )
                if attempt >= max_attempts:
                    raise MCPCallError(f"MCP call failed: {action}: {exc}") from exc
                delay = cfg.production.mcp_retry_delay_s * (2 ** (attempt - 1))
                logger.warning(
                    f"[MCPHost] Read failed for {server_name}.{tool_name}; "
                    f"retrying in {delay:.2f}s ({attempt}/{max_attempts - 1})."
                )
                time.sleep(delay)
        else:  # Defensive guard for type checkers and future changes.
            raise MCPCallError(f"MCP call failed: {action}: {last_error}") from last_error

        self.audit.record(
            "mcp_call_completed",
            task_id=task_id,
            server=server_name,
            tool=tool_name,
            is_error=result.is_error,
        )
        return result
