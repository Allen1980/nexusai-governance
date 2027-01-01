from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.providers.p3_controlled_inference import (
    ControlledInferenceBoundaryError,
    ControlledInferenceRequest,
    validate_controlled_inference_response,
)


@dataclass(frozen=True)
class ExecutionDecision:
    allowed: bool
    reason_code: str


def evaluate_p3_b1_execution(request: ControlledInferenceRequest) -> ExecutionDecision:
    if request.provider_name == "mock_provider":
        return ExecutionDecision(False, "existing_local_mock_path_only")
    return ExecutionDecision(False, "p3_b1_execution_disabled")


class ExecutionDisabledModelAdapter:
    """P3.B1 external-model boundary with no execution capability."""

    def execute(self, request: ControlledInferenceRequest) -> dict[str, Any]:
        decision = evaluate_p3_b1_execution(request)
        if decision.reason_code == "existing_local_mock_path_only":
            raise ControlledInferenceBoundaryError(
                "mock_provider remains on the existing local provider path"
            )

        payload = {
            "request_id": request.request_id,
            "correlation_id": request.correlation_id,
            "provider_name": request.provider_name,
            "model_id": request.model_id,
            "status": "INFERENCE_BLOCKED",
            "stop_reason": "not_applicable",
            # must not fabricate token evidence when no provider call occurred
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0,
            "response_summary": (
                "P3.B1 validated the governed request but external model execution "
                "is structurally disabled until a later separately approved phase."
            ),
            "response_hash": "not_applicable",
            "external_api_calls": 0,
            "cloud_resources_created": 0,
            "adapter_send_status": "blocked",
            "attempt_count": 0,
            "started_at": None,
            "completed_at": None,
            "error_category": "authorization",
            "retryable": False,
            "boundary_notes": [
                "Schema validity does not authorize model execution.",
                "No provider request was sent.",
                "No cloud resource was created.",
            ],
        }
        return validate_controlled_inference_response(payload)
