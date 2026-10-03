"""MCP host layer for service-level capabilities such as Gmail."""

from ice.mcp.host import MCPHost, MCPApprovalRequired, MCPCallError
from ice.mcp.bootstrap import build_gmail_host, build_google_workspace_host
from ice.mcp.registry import MCPRegistry
from ice.mcp.runtime import configure_mcp_runtime, get_mcp_runtime
from ice.mcp.types import MCPRisk, MCPTool, MCPToolResult

__all__ = [
    "MCPApprovalRequired",
    "MCPCallError",
    "MCPHost",
    "MCPRegistry",
    "MCPRisk",
    "MCPTool",
    "MCPToolResult",
    "build_gmail_host",
    "build_google_workspace_host",
    "configure_mcp_runtime",
    "get_mcp_runtime",
]
