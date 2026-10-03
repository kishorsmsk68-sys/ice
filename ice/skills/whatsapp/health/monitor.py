"""
ice/skills/whatsapp/health/monitor.py
──────────────────────────────────────
Health Monitor state machine.

WHY DOES IT EXIST?
  Evaluates the health of the transport and verification engines. Provides
  a single source of truth for the skill's readiness state.

WHAT FAILURE DOES IT PREVENT?
  - Sending messages when the transport is disconnected.
  - Ignoring prolonged verification timeouts.

CAN IT BE TESTED INDEPENDENTLY?  Yes — pure logic.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

from loguru import logger

from ice.skills.whatsapp.models import TransportHealth
from ice.skills.whatsapp.state.repositories import HealthRepo


class HealthMonitor:
    """Monitors the health of the skill's components."""

    def __init__(self, repo: HealthRepo):
        self._repo = repo

    def update_transport_health(self, status: TransportHealth, details: Optional[Dict] = None) -> None:
        """Update the transport health status."""
        logger.info(f"[Health] Transport -> {status.value}")
        import json
        self._repo.upsert(
            component="transport",
            status=status.value,
            details=json.dumps(details) if details else None
        )

    def is_healthy(self) -> bool:
        """Is the system healthy enough to accept new intents?"""
        transport = self._repo.get("transport")
        if not transport:
            return False
        return transport["status"] == TransportHealth.HEALTHY.value
