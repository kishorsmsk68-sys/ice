import pytest
from ice.kernel.evidence import EvidenceLedger, EvidenceRecord, Provenance, compute_evidence_id
from ice.kernel.models import ObservationSource
from ice.kernel.unknowns import ResidualUnknown, UnknownStatus, UnknownsLedger


def test_deterministic_evidence_id():
    """Verify that same canonical facts produce the exact same evidence ID."""
    id1 = compute_evidence_id("app.exe", "REA_MCP", {"sections": [".text", ".data"]})
    id2 = compute_evidence_id("app.exe", "REA_MCP", {"sections": [".text", ".data"]})
    id3 = compute_evidence_id("app.exe", "REA_MCP", {"sections": [".data", ".text"]})

    assert id1.startswith("ev_")
    assert id1 == id2
    # Different payload order/content produces different hash
    assert id1 != id3


def test_evidence_ledger_storage_and_queries():
    """Verify storing, querying by target, and fail-closed assertion."""
    ledger = EvidenceLedger()

    rec1 = EvidenceRecord.create(
        target_identifier="calc.exe",
        source=ObservationSource.REA_MCP,
        normalized_data={"functions_count": 142, "compiler": "msvc"},
        provenance=Provenance(source_type="binary", untrusted_content=True),
        facet_availability={"assembly": True, "pseudocode": True, "cfg": False},
        limitations=["PDB symbols stripped"],
    )

    rec2 = EvidenceRecord.create(
        target_identifier="calc.exe",
        source=ObservationSource.UIA,
        normalized_data={"window_title": "Calculator", "controls": 24},
    )

    ledger.record(rec1)
    ledger.record(rec2)

    assert ledger.count() == 2
    assert ledger.get(rec1.evidence_id) == rec1
    assert ledger.require(rec1.evidence_id) == rec1

    # Query by target
    calc_records = ledger.query_by_target("calc.exe")
    assert len(calc_records) == 2

    # Query by source
    mcp_records = ledger.query_by_source(ObservationSource.REA_MCP)
    assert len(mcp_records) == 1
    assert mcp_records[0].evidence_id == rec1.evidence_id

    # Fail-closed assertion on nonexistent ID
    with pytest.raises(KeyError, match="Missing required Evidence"):
        ledger.require("ev_nonexistent_1234567890abcdef")


def test_unknowns_ledger_audit_lifecycle():
    """Verify explicit unknowns tracking, blocking behavior, and residual audit."""
    ledger = UnknownsLedger()

    # Record two unknowns: one blocking, one non-blocking
    u1 = ledger.record(
        domain="binary_symbols",
        question="What is the cryptographic algorithm at sub_140001020?",
        is_blocking=True,
    )
    u2 = ledger.record(
        domain="performance",
        question="Does this app use hardware acceleration?",
        is_blocking=False,
    )

    assert u1.status == UnknownStatus.OPEN
    assert len(ledger.list_open()) == 2
    assert len(ledger.list_open(blocking_only=True)) == 1

    # Audit fails because u1 is blocking
    clean, blocking = ledger.audit_residual_unknowns()
    assert clean is False
    assert len(blocking) == 1
    assert blocking[0].unknown_id == u1.unknown_id

    # Resolve u1 with backing evidence ID
    ledger.resolve(
        u1.unknown_id,
        evidence_ids=["ev_aes_constants_found"],
        notes="Identified S-Box constants for AES-256 CBC",
    )
    assert u1.status == UnknownStatus.RESOLVED

    # Now audit passes because no blocking unknowns remain open
    clean, blocking = ledger.audit_residual_unknowns()
    assert clean is True
    assert len(blocking) == 0

    # Waive non-blocking u2
    ledger.waive(u2.unknown_id, reason="Not required for MVP feature")
    assert u2.status == UnknownStatus.WAIVED
