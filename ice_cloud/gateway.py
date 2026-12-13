"""Privacy-aware Model Gateway for ICE Cloud 2.0 (§12 & §21.2)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional, Set

from pydantic import BaseModel, Field

from ice_cloud.budget import BudgetPolicy


DataClass = Literal["public", "internal", "private", "secret"]


class PrivacyPolicyError(PermissionError):
    """Raised when a model request violates data-classification / provider-tier rules."""


class ModelRequest(BaseModel):
    brain_id: str
    model_profile: str = "text_structured"
    prompt: str
    data_class: DataClass = "public"
    max_output_tokens: int = Field(default=1024, ge=1, le=8192)


class ModelGateway:
    """Centralizes provider routing, token budgets, and free-tier privacy enforcement."""

    def __init__(
        self,
        *,
        budget: Optional[BudgetPolicy] = None,
        free_tier_providers: Optional[Set[str]] = None,
        private_approved_providers: Optional[Set[str]] = None,
    ) -> None:
        self.budget = budget or BudgetPolicy()
        self.free_tier_providers = free_tier_providers or {"gemini_free", "groq_free", "openrouter_free"}
        self.private_approved_providers = private_approved_providers or {"local_ollama", "paid_enterprise"}

    def validate_request(self, req: ModelRequest, provider: str) -> None:
        if req.data_class == "secret":
            raise PrivacyPolicyError("Secret data must NEVER be sent to any model provider")
        if req.data_class == "private" and provider in self.free_tier_providers:
            raise PrivacyPolicyError(
                f"Private data cannot be sent to free-tier provider '{provider}' "
                "(use synthetic/redacted data or an approved private provider)"
            )
        if req.data_class == "private" and provider not in self.private_approved_providers:
            raise PrivacyPolicyError(f"Provider '{provider}' is not approved for private data")

    def call(
        self,
        req: ModelRequest,
        *,
        provider: str,
        invoke_fn: Callable[[str, int], str],
    ) -> Dict[str, Any]:
        self.validate_request(req, provider)
        capped_tokens = min(req.max_output_tokens, self.budget.model_request_max_output_tokens)
        output = invoke_fn(req.prompt, capped_tokens)
        return {
            "provider": provider,
            "data_class": req.data_class,
            "max_output_tokens": capped_tokens,
            "output": output,
        }
