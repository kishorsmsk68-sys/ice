"""
ice/mcp/servers/rea.py
──────────────────────
REA (Reverse Engineer Anything) MCP Server Adapter.

Exposes REA tools (binary disassembly, JavaScript/Electron analysis,
AST inspection, call-graph tracing, and evidence ledger) through
ICE's local MCP host infrastructure.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Set

from ice.mcp.registry import MCPRegistry, MCPServer
from ice.mcp.types import MCPRisk, MCPTool


REA_ALLOWED_TOOLS: Set[str] = {
    "inspect_artifact",
    "analyze_javascript_application",
    "inspect_binary_layout",
    "analyze_function",
    "compare_functions",
    "get_call_graph",
    "trace_call_path",
    "inspect_analysis_view",
    "list_unknowns",
    "record_unknown",
    "audit_residual_unknowns",
    "export_evidence_bundle",
}


def rea_tool_policy(tool: MCPTool) -> MCPTool:
    """
    Classify REA tools by operational risk.
    
    All reverse-engineering inspection tools are read-only and idempotent.
    Artifact exports and unknown recordings are local writes.
    """
    name = tool.name.lower()
    
    if name in {
        "inspect_artifact",
        "analyze_javascript_application",
        "inspect_binary_layout",
        "analyze_function",
        "compare_functions",
        "get_call_graph",
        "trace_call_path",
        "inspect_analysis_view",
        "list_unknowns",
        "audit_residual_unknowns",
    }:
        return replace(
            tool,
            risk=MCPRisk.READ,
            requires_approval=False,
            capability="rea.inspect",
        )
    
    if name == "record_unknown":
        return replace(
            tool,
            risk=MCPRisk.DRAFT,
            requires_approval=False,
            capability="rea.unknowns",
        )

    if name == "export_evidence_bundle":
        return replace(
            tool,
            risk=MCPRisk.WRITE,
            requires_approval=False,
            capability="rea.export",
        )

    return tool


def register_rea(registry: MCPRegistry, connection) -> MCPServer:
    """Register REA MCP server with its allowlist and risk transform."""
    return registry.register(
        "rea",
        connection,
        allowed_tools=REA_ALLOWED_TOOLS,
        tool_transform=rea_tool_policy,
    )
