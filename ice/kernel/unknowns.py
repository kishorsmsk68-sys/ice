"""
ice/kernel/unknowns.py
──────────────────────
First-Class Unknowns and Residual Tracking Ledger.

Inspired by REA's residual unknown audit model:
Treats missing information, unresolved symbols, and unverified assumptions as
first-class entities rather than ignoring them or allowing the LLM to speculate.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class UnknownStatus(str, Enum):
    OPEN = "OPEN"
    RESOLVED = "RESOLVED"
    WAIVED = "WAIVED"


@dataclass
class ResidualUnknown:
    """
    A concrete unverified assumption, unobserved facet, or open question.
    
    Attributes:
        unknown_id: Unique identifier.
        domain: Area of uncertainty (e.g. "auth_flow", "binary_symbol", "api_schema", "network").
        question: Specific question or unverified property.
        is_blocking: If True, prevents goal completion or sensitive actions until resolved.
        evidence_links: List of EvidenceRecord IDs that support the resolution.
        status: OPEN, RESOLVED, or WAIVED.
        resolution_notes: Explanation of how the unknown was resolved.
        created_at: Timestamp.
        resolved_at: Timestamp when resolved or waived.
    """
    unknown_id: str = field(default_factory=lambda: f"unk_{uuid.uuid4().hex[:8]}")
    domain: str = "general"
    question: str = ""
    is_blocking: bool = True
    evidence_links: List[str] = field(default_factory=list)
    status: UnknownStatus = UnknownStatus.OPEN
    resolution_notes: str = ""
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None

    def resolve(self, evidence_ids: List[str], notes: str = "") -> None:
        self.evidence_links = list(evidence_ids)
        self.resolution_notes = notes
        self.status = UnknownStatus.RESOLVED
        self.resolved_at = time.time()

    def waive(self, reason: str) -> None:
        self.resolution_notes = f"Waived: {reason}"
        self.status = UnknownStatus.WAIVED
        self.resolved_at = time.time()


class UnknownsLedger:
    """
    Thread-safe ledger tracking all open unknowns across an agentic task.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._unknowns: Dict[str, ResidualUnknown] = {}

    def record(
        self,
        domain: str,
        question: str,
        is_blocking: bool = True,
    ) -> ResidualUnknown:
        """Register a new unknown item."""
        with self._lock:
            unk = ResidualUnknown(
                domain=domain,
                question=question,
                is_blocking=is_blocking,
            )
            self._unknowns[unk.unknown_id] = unk
            return unk

    def resolve(
        self,
        unknown_id: str,
        evidence_ids: List[str],
        notes: str = "",
    ) -> ResidualUnknown:
        """Resolve an open unknown with backing evidence."""
        with self._lock:
            unk = self._unknowns.get(unknown_id)
            if not unk:
                raise KeyError(f"Unknown item not found: {unknown_id}")
            unk.resolve(evidence_ids=evidence_ids, notes=notes)
            return unk

    def waive(self, unknown_id: str, reason: str) -> ResidualUnknown:
        """Waive an unknown item with explicit justification."""
        with self._lock:
            unk = self._unknowns.get(unknown_id)
            if not unk:
                raise KeyError(f"Unknown item not found: {unknown_id}")
            unk.waive(reason=reason)
            return unk

    def get(self, unknown_id: str) -> Optional[ResidualUnknown]:
        with self._lock:
            return self._unknowns.get(unknown_id)

    def list_open(self, blocking_only: bool = False) -> List[ResidualUnknown]:
        """List currently unresolved unknowns."""
        with self._lock:
            return [
                u for u in self._unknowns.values()
                if u.status == UnknownStatus.OPEN and (not blocking_only or u.is_blocking)
            ]

    def audit_residual_unknowns(self) -> Tuple[bool, List[ResidualUnknown]]:
        """
        Audit the ledger before declaring a goal complete or executing a high-risk action.
        
        Returns:
            (is_clean, blocking_unknowns):
                is_clean is True if NO blocking unknowns remain OPEN.
                Otherwise False with the list of blocking unknowns.
        """
        with self._lock:
            blocking = [
                u for u in self._unknowns.values()
                if u.status == UnknownStatus.OPEN and u.is_blocking
            ]
            return (len(blocking) == 0, blocking)

    def all_items(self) -> List[ResidualUnknown]:
        with self._lock:
            return list(self._unknowns.values())

    def clear(self) -> None:
        with self._lock:
            self._unknowns.clear()
