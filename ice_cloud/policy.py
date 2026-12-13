"""Zero-trust default-DENY authorization policy engine for ICE Cloud 2.0."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from ice_cloud.registry import BrainRegistry


class PolicyDecision(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_HUMAN_APPROVAL = "REQUIRE_HUMAN_APPROVAL"


class PolicyInput(BaseModel):
    subject: str = Field(min_length=1)
    tenant: str = Field(min_length=1)
    brain: str = Field(min_length=2)
    tool: str = Field(min_length=2)
    resource: str = Field(default="")
    data_class: str = Field(default="public_status")
    risk: Literal["low", "medium", "high", "critical"] = "low"
    approval: Literal["none", "pending", "approved", "denied"] = "none"


class PolicyResult(BaseModel):
    decision: PolicyDecision
    reason: str


class PolicyEngine:
    """Centralized default-DENY policy evaluator; manifests never self-authorize."""

    # Cross-brain domain prefixes: a brain cannot invoke another domain's prefix.
    _DOMAIN_PREFIXES = ("whatsapp.", "blender.", "research.", "system.")

    def __init__(self, registry: BrainRegistry) -> None:
        self.registry = registry

    def evaluate(self, req: PolicyInput) -> PolicyResult:
        manifest = self.registry.get(req.brain)
        if manifest is None:
            return PolicyResult(decision=PolicyDecision.DENY, reason=f"Unknown brain '{req.brain}'")
        if manifest.status != "enabled":
            return PolicyResult(decision=PolicyDecision.DENY, reason=f"Brain '{req.brain}' is disabled")

        # 1. Cross-brain tool prefix boundary
        for prefix in self._DOMAIN_PREFIXES:
            if req.tool.startswith(prefix) and prefix != f"{req.brain}.":
                return PolicyResult(
                    decision=PolicyDecision.DENY,
                    reason=f"Cross-brain tool denied: '{req.brain}' cannot invoke '{req.tool}'",
                )

        # 2. Capability allowlist check
        if req.tool not in manifest.capabilities:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason=f"Tool '{req.tool}' is not in '{req.brain}' declared capabilities",
            )

        # 3. Data-class isolation check (explicit deny + allowlist)
        if req.data_class in manifest.data_policy.deny or req.data_class == "secrets":
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason=f"Data class '{req.data_class}' is denied for brain '{req.brain}'",
            )
        allowed_classes = set(manifest.data_policy.read) | set(manifest.data_policy.write) | {"public_status"}
        if req.data_class not in allowed_classes:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason=f"Data class '{req.data_class}' not permitted for brain '{req.brain}'",
            )

        # 4. Risk / human-approval gate
        if req.risk == "critical":
            if req.approval != "approved":
                return PolicyResult(
                    decision=PolicyDecision.REQUIRE_HUMAN_APPROVAL,
                    reason="Critical risk action requires explicit owner approval",
                )
        if req.risk == "high" and req.approval != "approved":
            return PolicyResult(
                decision=PolicyDecision.REQUIRE_HUMAN_APPROVAL,
                reason="High-risk external side effect requires human approval",
            )

        return PolicyResult(decision=PolicyDecision.ALLOW, reason="Authorized by policy")
