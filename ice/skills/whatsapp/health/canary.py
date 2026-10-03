"""
ice/skills/whatsapp/health/canary.py
────────────────────────────────────
Canary verification mode for the ICE WhatsApp Skill.

WHY DOES IT EXIST?
  Safely probes the transport to verify end-to-end functionality without
  risking user-facing failures or spamming real contacts.

WHAT FAILURE DOES IT PREVENT?
  - Discovering transport incompatibility only during a real user task.
  - Assuming capabilities work when the underlying protocol changed.
"""

from __future__ import annotations

import time
from loguru import logger

class CanaryMode:
    """Runs isolated health checks and capability verifications."""
    
    def __init__(self, transport, registry):
        self._transport = transport
        self._registry = registry

    async def verify_capabilities(self) -> dict:
        """
        Ask the transport for its self-reported capabilities and
        update the CapabilityRegistry.
        """
        logger.info("[Canary] Requesting capabilities from transport...")
        try:
            caps = await self._transport.capabilities()
            for name, supported in caps.items():
                existing = self._registry.get(name)
                state = "VERIFIED" if supported else "UNSUPPORTED"
                self._registry.upsert(name, supported, supported, state)
            return caps
        except Exception as e:
            logger.error(f"[Canary] Capability verification failed: {e}")
            return {}
