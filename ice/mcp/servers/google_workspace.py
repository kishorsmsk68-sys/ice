"""Google Workspace tool allowlist and risk policy."""

from __future__ import annotations

from dataclasses import replace

from ice.mcp.registry import MCPRegistry, MCPServer
from ice.mcp.types import MCPRisk, MCPTool


GOOGLE_WORKSPACE_ALLOWED_TOOLS = {
    "drive.search_files",
    "drive.get_file_metadata",
    "drive.create_folder",
    "drive.rename_file",
    "drive.trash_file",
    "calendar.list_events",
    "calendar.get_event",
    "calendar.create_event",
    "calendar.update_event",
    "calendar.delete_event",
    "docs.get_document",
    "docs.create_document",
    "docs.append_text",
    "sheets.get_values",
    "sheets.create_spreadsheet",
    "sheets.update_values",
    "sheets.append_values",
    "slides.get_presentation",
    "slides.create_presentation",
    "slides.batch_update",
}


def google_workspace_tool_policy(tool: MCPTool) -> MCPTool:
    name = tool.name.lower()
    if name.startswith(("drive.search_", "drive.get_", "calendar.list_", "calendar.get_", "docs.get_", "sheets.get_", "slides.get_")):
        return replace(tool, risk=MCPRisk.READ, requires_approval=False, capability=f"{name.split('.')[0]}.read")
    if name in {"drive.trash_file", "calendar.delete_event"}:
        return replace(tool, risk=MCPRisk.DESTRUCTIVE, requires_approval=True, capability=f"{name.split('.')[0]}.delete")
    if name.startswith(("drive.", "calendar.", "docs.", "sheets.", "slides.")):
        return replace(tool, risk=MCPRisk.WRITE, requires_approval=True, capability=f"{name.split('.')[0]}.write")
    return tool


def register_google_workspace(registry: MCPRegistry, connection) -> MCPServer:
    return registry.register(
        "google_workspace",
        connection,
        allowed_tools=GOOGLE_WORKSPACE_ALLOWED_TOOLS,
        tool_transform=google_workspace_tool_policy,
    )
