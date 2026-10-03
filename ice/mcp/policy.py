"""Default MCP safety policy for service-level actions."""

from __future__ import annotations

from ice.mcp.types import MCPRisk, MCPTool


def requires_approval(tool: MCPTool) -> bool:
    """Require human approval for any external side effect."""
    return tool.requires_approval or tool.risk in {MCPRisk.WRITE, MCPRisk.DESTRUCTIVE}


def is_allowed(tool: MCPTool, allow_destructive: bool = False) -> bool:
    """Keep destructive operations disabled unless explicitly enabled."""
    if tool.risk == MCPRisk.DESTRUCTIVE and not allow_destructive:
        return False
    return True
