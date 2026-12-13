"""Deterministic Brain Router for ICE Cloud 2.0 (§7.2)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from ice_cloud.registry import BrainRegistry


class RouteDecision(BaseModel):
    brain_id: str
    intent: str
    risk: Literal["low", "medium", "high", "critical"]
    confidence: float
    needs_clarification: bool = False
    reason: str = ""


class BrainRouter:
    """Maps user requests deterministically to registered brains and intents."""

    def __init__(self, registry: BrainRegistry) -> None:
        self.registry = registry

    def route(self, text: str) -> RouteDecision:
        low = " ".join((text or "").lower().split())
        if not low:
            return RouteDecision(
                brain_id="system",
                intent="system.ping",
                risk="low",
                confidence=0.0,
                needs_clarification=True,
                reason="Empty request",
            )

        if any(w in low for w in ("whatsapp", "whats app", "message ", "text ")):
            if any(w in low for w in ("draft", "compose", "prepare")):
                return RouteDecision(
                    brain_id="whatsapp",
                    intent="whatsapp.message.draft",
                    risk="low",
                    confidence=0.92,
                    reason="Matched WhatsApp draft intent",
                )
            if any(w in low for w in ("send", "tell ")):
                return RouteDecision(
                    brain_id="whatsapp",
                    intent="whatsapp.message.send",
                    risk="high",
                    confidence=0.90,
                    reason="Matched WhatsApp send intent (requires approval)",
                )
            return RouteDecision(
                brain_id="whatsapp",
                intent="whatsapp.contact.lookup",
                risk="low",
                confidence=0.75,
                reason="Matched WhatsApp lookup intent",
            )

        if any(w in low for w in ("research", "docs", "documentation", "find source", "search")):
            return RouteDecision(
                brain_id="research",
                intent="research.doc.retrieve",
                risk="low",
                confidence=0.88,
                reason="Matched Research retrieval intent",
            )

        if any(w in low for w in ("blender", "3d ", "animation", "render", "mesh", "keyframe")):
            if any(w in low for w in ("create", "make", "generate", "animate", "render")):
                return RouteDecision(
                    brain_id="blender",
                    intent="blender.project.execute",
                    risk="medium",
                    confidence=0.90,
                    reason="Matched Blender creation/animation intent",
                )
            return RouteDecision(
                brain_id="blender",
                intent="blender.scene.inspect",
                risk="low",
                confidence=0.85,
                reason="Matched Blender inspect intent",
            )

        if low in ("ping", "health", "status"):
            return RouteDecision(
                brain_id="system",
                intent="system.ping",
                risk="low",
                confidence=0.99,
                reason="System health ping",
            )

        return RouteDecision(
            brain_id="research",
            intent="research.doc.retrieve",
            risk="low",
            confidence=0.35,
            needs_clarification=True,
            reason="Low confidence; clarify target brain or intent",
        )
