"""Optional local-to-cloud offload bridge for ICE Laptop Agent."""

from __future__ import annotations

from typing import Any, Dict, Optional

from loguru import logger

from ice_cloud.laptop_client import LaptopBridgeClient


class CloudBridge:
    """Safely routes/offloads eligible goals to ICE Cloud 2.0 when configured."""

    def __init__(self, client: Optional[LaptopBridgeClient] = None) -> None:
        self._client = client if client is not None else LaptopBridgeClient.from_env()

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def maybe_offload(
        self,
        goal: str,
        *,
        auto_submit: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Route a goal to ICE Cloud if configured; return None on disabled or error."""
        if self._client is None:
            return None
        try:
            return self._client.route(
                goal,
                auto_submit=auto_submit,
                input_data={"goal": goal},
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            logger.warning(f"[CloudBridge] Offload unavailable, falling back to local: {exc}")
            return None
