"""Common provider adapter contract.

The provider layer is intentionally local-first. Provider adapters return a
normalized response object that records boundary evidence even when the real
provider is not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ProviderRequest:
    """Local review request passed to a provider adapter."""

    case_id: str
    title: str
    proposed_action: dict[str, Any]
    evidence_inputs: list[dict[str, Any]]
    risk_flags: list[dict[str, Any]]
    reviewer_role: str
    ai_recommendation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_case(cls, case: dict[str, Any]) -> "ProviderRequest":
        """Build a provider request from a validated synthetic review case."""
        return cls(
            case_id=str(case["case_id"]),
            title=str(case["title"]),
            proposed_action=dict(case.get("proposed_action", {})),
            evidence_inputs=list(case.get("evidence_inputs", [])),
            risk_flags=list(case.get("risk_flags", [])),
            reviewer_role=str(case.get("reviewer_role", "governance_reviewer")),
            ai_recommendation=dict(case.get("ai_recommendation", {})),
        )


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized provider response used by the governance workflow."""

    provider_name: str
    provider_mode: str
    status: str
    recommendation: str
    summary: str
    external_api_calls: int = 0
    cloud_resources_created: int = 0
    adapter_send_status: str = "not_sent"
    boundary_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "provider_mode": self.provider_mode,
            "status": self.status,
            "recommendation": self.recommendation,
            "summary": self.summary,
            "external_api_calls": self.external_api_calls,
            "cloud_resources_created": self.cloud_resources_created,
            "adapter_send_status": self.adapter_send_status,
            "boundary_notes": list(self.boundary_notes),
        }


class ProviderAdapter(Protocol):
    """Protocol for local provider adapter implementations."""

    provider_name: str
    provider_mode: str

    def review(self, request: ProviderRequest) -> ProviderResponse:
        """Return a normalized provider response without side effects."""
