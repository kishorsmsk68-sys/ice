"""
ice/kernel/evidence.py
──────────────────────
Formal Evidence Ledger and Cryptographic Provenance Model.

Adapted from state-of-the-art agentic reverse-engineering architectures (such as REA):
Enforces fail-closed ground-truth verification where conclusions, beliefs, and
goal predicates must link to concrete, immutable Evidence records rather than
speculative LLM inferences.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ice.kernel.models import ObservationSource


def compute_evidence_id(
    target_identifier: str,
    source: str,
    normalized_data: Dict[str, Any],
) -> str:
    """Compute a deterministic cryptographic SHA-256 evidence identifier."""
    canonical = json.dumps(
        {
            "target": target_identifier,
            "source": source,
            "data": normalized_data,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"ev_{digest[:32]}"


@dataclass(frozen=True)
class Provenance:
    """Metadata detailing where an observation was extracted and its trust tier."""
    source_type: str = "local"
    untrusted_content: bool = False
    source_agent_or_tool: str = "ice_agent"
    origin_hash: Optional[str] = None


@dataclass(frozen=True)
class EvidenceRecord:
    """
    An immutable, canonical record of ground-truth observation.
    
    Attributes:
        evidence_id: Deterministic SHA-256 hex string.
        target_identifier: Target application, file path, URL, or memory region.
        source: Observation source (e.g., UIA, DOM, VISION_OCR, REA_MCP).
        provenance: Trust metadata (flags untrusted target content).
        facet_availability: Mapping of observed facets to availability status.
                            e.g. {"assembly": True, "pseudocode": True, "cfg": False}
        normalized_data: Tool-agnostic, structured dictionary of facts.
        raw_data: Optional tool-specific representation (e.g. Ghidra/Hopper output).
        limitations: Explicit caveats (e.g. "stripped symbols", "truncated 10MB frame").
        created_at: Monotonic or wall-clock timestamp.
    """
    evidence_id: str
    target_identifier: str
    source: ObservationSource
    provenance: Provenance = field(default_factory=Provenance)
    facet_availability: Dict[str, bool] = field(default_factory=dict)
    normalized_data: Dict[str, Any] = field(default_factory=dict)
    raw_data: Optional[Dict[str, Any]] = None
    limitations: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @classmethod
    def create(
        cls,
        target_identifier: str,
        source: ObservationSource,
        normalized_data: Dict[str, Any],
        provenance: Optional[Provenance] = None,
        facet_availability: Optional[Dict[str, bool]] = None,
        raw_data: Optional[Dict[str, Any]] = None,
        limitations: Optional[List[str]] = None,
    ) -> EvidenceRecord:
        prov = provenance or Provenance()
        ev_id = compute_evidence_id(target_identifier, source.value, normalized_data)
        return cls(
            evidence_id=ev_id,
            target_identifier=target_identifier,
            source=source,
            provenance=prov,
            facet_availability=facet_availability or {},
            normalized_data=normalized_data,
            raw_data=raw_data,
            limitations=limitations or [],
            created_at=time.time(),
        )


class EvidenceLedger:
    """
    Thread-safe session ledger storing and indexing all verified ground-truth Evidence.
    
    Prevents hallucination by allowing the Executive and Safety checkers to query
    verifiable facts with O(1) lookups by ID and indexed lookups by target or source.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: Dict[str, EvidenceRecord] = {}
        self._by_target: Dict[str, List[str]] = {}
        self._by_source: Dict[ObservationSource, List[str]] = {}

    def record(self, evidence: EvidenceRecord) -> EvidenceRecord:
        """Store an evidence record in the ledger."""
        with self._lock:
            self._records[evidence.evidence_id] = evidence
            
            target = evidence.target_identifier
            if target not in self._by_target:
                self._by_target[target] = []
            if evidence.evidence_id not in self._by_target[target]:
                self._by_target[target].append(evidence.evidence_id)

            src = evidence.source
            if src not in self._by_source:
                self._by_source[src] = []
            if evidence.evidence_id not in self._by_source[src]:
                self._by_source[src].append(evidence.evidence_id)

            return evidence

    def get(self, evidence_id: str) -> Optional[EvidenceRecord]:
        """Fetch a specific evidence record by its deterministic ID."""
        with self._lock:
            return self._records.get(evidence_id)

    def require(self, evidence_id: str) -> EvidenceRecord:
        """Fail-closed assertion: retrieve evidence or raise KeyError."""
        with self._lock:
            if evidence_id not in self._records:
                raise KeyError(f"Missing required Evidence in ledger: {evidence_id}")
            return self._records[evidence_id]

    def query_by_target(self, target_identifier: str) -> List[EvidenceRecord]:
        """Retrieve all evidence records associated with a specific target."""
        with self._lock:
            ids = self._by_target.get(target_identifier, [])
            return [self._records[i] for i in ids if i in self._records]

    def query_by_source(self, source: ObservationSource) -> List[EvidenceRecord]:
        """Retrieve all evidence records from a given source."""
        with self._lock:
            ids = self._by_source.get(source, [])
            return [self._records[i] for i in ids if i in self._records]

    def count(self) -> int:
        """Total records stored in the ledger."""
        with self._lock:
            return len(self._records)

    def all_records(self) -> List[EvidenceRecord]:
        """Return a snapshot of all records in chronological order."""
        with self._lock:
            return list(self._records.values())

    def clear(self) -> None:
        """Clear session ledger."""
        with self._lock:
            self._records.clear(
                )
            self._by_target.clear()
            self._by_source.clear()
