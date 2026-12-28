from pathlib import Path
import pytest

from ice.kernel.evidence import EvidenceLedger, EvidenceRecord, Provenance
from ice.kernel.models import ObservationSource
from ice.mcp.host import MCPHost
from ice.mcp.registry import MCPRegistry
from ice.mcp.servers.rea import REA_ALLOWED_TOOLS, rea_tool_policy, register_rea
from ice.mcp.types import MCPRisk, MCPTool, MCPToolResult


class FakeREAConnection:
    def __init__(self):
        self.calls = []

    def list_tools(self):
        return [
            rea_tool_policy(MCPTool(tool_name, f"REA tool: {tool_name}"))
            for tool_name in REA_ALLOWED_TOOLS
        ]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "inspect_artifact":
            return MCPToolResult(
                structured_content={
                    "target_sha256": "abcdef1234567890",
                    "file_type": "PE32+",
                    "sections": [".text", ".rdata", ".data"],
                    "imports": ["KERNEL32.dll", "USER32.dll"],
                }
            )
        if name == "analyze_function":
            return MCPToolResult(
                structured_content={
                    "address": "0x140001000",
                    "name": "sub_140001000",
                    "pseudocode": "int __fastcall sub_140001000() { return 1; }",
                    "callers": ["main"],
                    "callees": ["GetProcAddress"],
                }
            )
        return MCPToolResult(structured_content={"ok": True})


def test_rea_tool_policy_classification():
    """Verify inspection tools are marked READ and export tools marked WRITE."""
    inspect_tool = rea_tool_policy(MCPTool("inspect_artifact", "Inspect binary"))
    assert inspect_tool.risk == MCPRisk.READ
    assert inspect_tool.requires_approval is False
    assert inspect_tool.capability == "rea.inspect"

    unknown_tool = rea_tool_policy(MCPTool("record_unknown", "Record unknown"))
    assert unknown_tool.risk == MCPRisk.DRAFT
    assert unknown_tool.requires_approval is False

    export_tool = rea_tool_policy(MCPTool("export_evidence_bundle", "Export bundle"))
    assert export_tool.risk == MCPRisk.WRITE
    assert export_tool.capability == "rea.export"


def test_rea_mcp_host_execution_and_evidence_ingestion(tmp_path):
    """Verify REA tool execution through MCPHost and ingestion into EvidenceLedger."""
    connection = FakeREAConnection()
    registry = MCPRegistry()
    register_rea(registry, connection)

    host = MCPHost(registry)
    ledger = EvidenceLedger()

    # Call inspect_artifact
    result = host.call(
        "rea",
        "inspect_artifact",
        {"path": "D:/apps/target.exe"},
        task_id="re-task-1",
    )

    assert result.structured_content["file_type"] == "PE32+"
    assert ("inspect_artifact", {"path": "D:/apps/target.exe"}) in connection.calls

    # Ingest into EvidenceLedger
    evidence = EvidenceRecord.create(
        target_identifier="D:/apps/target.exe",
        source=ObservationSource.REA_MCP,
        normalized_data=result.structured_content,
        provenance=Provenance(source_type="binary", untrusted_content=True, source_agent_or_tool="rea_mcp"),
        facet_availability={"sections": True, "imports": True},
    )
    ledger.record(evidence)

    assert ledger.count() == 1
    assert ledger.get(evidence.evidence_id) is not None
    assert ledger.get(evidence.evidence_id).normalized_data["file_type"] == "PE32+"
    assert ledger.get(evidence.evidence_id).provenance.untrusted_content is True
