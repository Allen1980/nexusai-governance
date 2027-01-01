"""Deterministic local provider used by P1.3."""

from __future__ import annotations

from src.providers.base import ProviderRequest, ProviderResponse


class MockProvider:
    """Local deterministic provider for synthetic review cases."""

    provider_name = "mock_provider"
    provider_mode = "local_mock"

    def review(self, request: ProviderRequest) -> ProviderResponse:
        recommendation = request.ai_recommendation.get(
            "recommendation", "submit_for_human_review"
        )
        summary = request.ai_recommendation.get(
            "summary",
            "Proceed only as a local mock workflow with human decision capture and evidence generation.",
        )
        return ProviderResponse(
            provider_name=self.provider_name,
            provider_mode=self.provider_mode,
            status="completed",
            recommendation=str(recommendation),
            summary=str(summary),
            external_api_calls=0,
            cloud_resources_created=0,
            adapter_send_status="not_sent",
            boundary_notes=(
                "Local deterministic response only.",
                "No external provider was called.",
                "Human review remains required before downstream action.",
            ),
        )
