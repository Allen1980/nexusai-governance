"""OpenAI provider stub for future integration planning.

This module intentionally does not import an SDK, read environment files, or
call a remote service.
"""

from __future__ import annotations

from src.providers.base import ProviderRequest, ProviderResponse


class OpenAIProviderStub:
    """Safe stub that blocks real OpenAI calls in P1.3."""

    provider_name = "openai_provider_stub"
    provider_mode = "stub_blocked"

    def review(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            provider_name=self.provider_name,
            provider_mode=self.provider_mode,
            status="not_implemented",
            recommendation="blocked_until_explicit_approval",
            summary=(
                "Real OpenAI provider calls are intentionally blocked in P1.3. "
                f"Case {request.case_id} remains local-only."
            ),
            external_api_calls=0,
            cloud_resources_created=0,
            adapter_send_status="not_sent",
            boundary_notes=(
                "No SDK is imported.",
                "No API key is requested or read.",
                "No external provider endpoint is called.",
            ),
        )
