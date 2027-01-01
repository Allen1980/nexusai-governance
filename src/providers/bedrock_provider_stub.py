"""Amazon Bedrock provider stub for future integration planning.

This module intentionally does not import AWS libraries, does not call AWS CLI, does not read credentials, and does not create cloud resources.
"""

from __future__ import annotations

from src.providers.base import ProviderRequest, ProviderResponse


class BedrockProviderStub:
    """Safe stub that blocks real Bedrock calls in P1.3."""

    provider_name = "bedrock_provider_stub"
    provider_mode = "stub_blocked"

    def review(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            provider_name=self.provider_name,
            provider_mode=self.provider_mode,
            status="not_implemented",
            recommendation="blocked_until_explicit_approval",
            summary=(
                "Real Bedrock provider calls are intentionally blocked in P1.3. "
                f"Case {request.case_id} remains local-only."
            ),
            external_api_calls=0,
            cloud_resources_created=0,
            adapter_send_status="not_sent",
            boundary_notes=(
                "No AWS library is imported.",
                "No AWS CLI command is executed.",
                "No cloud resource is created.",
            ),
        )
