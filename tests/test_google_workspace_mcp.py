from ice.mcp.registry import MCPRegistry
from ice.mcp.servers.google_workspace import (
    GOOGLE_WORKSPACE_ALLOWED_TOOLS,
    google_workspace_tool_policy,
    register_google_workspace,
)
from ice.mcp.types import MCPRisk, MCPTool


class FakeWorkspaceConnection:
    def list_tools(self):
        return [
            MCPTool("drive.search_files", "Search Drive"),
            MCPTool("calendar.create_event", "Create event"),
            MCPTool("docs.append_text", "Append Docs text"),
            MCPTool("sheets.get_values", "Read Sheets"),
            MCPTool("slides.batch_update", "Update Slides"),
            MCPTool("calendar.delete_event", "Delete event"),
        ]

    def call_tool(self, name, arguments):
        raise AssertionError(f"Not expected in policy test: {name} {arguments}")


def test_workspace_allowlist_contains_all_five_services():
    assert any(name.startswith("drive.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("calendar.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("docs.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("sheets.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("slides.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)


def test_workspace_policy_separates_read_write_and_delete():
    assert google_workspace_tool_policy(MCPTool("drive.search_files", "Search")).risk == MCPRisk.READ
    assert google_workspace_tool_policy(MCPTool("calendar.create_event", "Create")).risk == MCPRisk.WRITE
    assert google_workspace_tool_policy(MCPTool("calendar.delete_event", "Delete")).risk == MCPRisk.DESTRUCTIVE


def test_workspace_registry_filters_and_transforms_tools():
    registry = MCPRegistry()
    register_google_workspace(registry, FakeWorkspaceConnection())

    assert registry.resolve("google_workspace", "drive.search_files").risk == MCPRisk.READ
    assert registry.resolve("google_workspace", "calendar.create_event").requires_approval is True
