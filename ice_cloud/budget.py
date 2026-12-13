"""Cost-control and per-brain concurrency budget policy for ICE Cloud 2.0."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BudgetPolicy(BaseModel):
    monthly_cloud_spend_limit_usd: float = Field(default=0.0, ge=0.0)
    model_request_max_output_tokens: int = Field(default=3000, ge=64)
    model_request_timeout_seconds: int = Field(default=90, ge=5)
    max_active_jobs_global: int = Field(default=2, ge=1)
    max_active_jobs_whatsapp: int = Field(default=1, ge=1)
    max_active_jobs_blender: int = Field(default=1, ge=1)
    max_scraper_pages_per_job: int = Field(default=50, ge=1)
    max_scraper_response_mb: int = Field(default=10, ge=1)
    max_blender_job_minutes: int = Field(default=15, ge=1)
    max_retry_attempts: int = Field(default=4, ge=1)

    def max_active_for_brain(self, brain_id: str) -> int:
        if brain_id == "whatsapp":
            return self.max_active_jobs_whatsapp
        if brain_id == "blender":
            return self.max_active_jobs_blender
        return self.max_active_jobs_global
