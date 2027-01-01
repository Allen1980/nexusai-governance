"""Text-only, offline AWS Bedrock Converse adapter with a deterministic transport.

Wire contract: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
No SDK client, credential discovery, retries, or network transport is created.
Multimodal content, tools, streaming and managed prompts are outside this slice.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Any

from src.providers.base import ProviderRequest, ProviderResponse


class ConverseValidationError(ValueError):
    """Unsupported or invalid text request; transport was not called."""


class ConverseResponseError(ValueError):
    """Malformed Converse response."""


class ConverseTransportError(RuntimeError):
    """Synthetic service failure with a stable code and no raw service body."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Offline Converse transport failed.")


@dataclass(frozen=True)
class ConverseResult:
    text: str
    stop_reason: str
    usage: dict[str, int]
    metrics: dict[str, int]


def _text_blocks(blocks: Any) -> bool:
    return isinstance(blocks, list) and bool(blocks) and all(
        isinstance(block, dict) and set(block) == {"text"}
        and isinstance(block["text"], str) and bool(block["text"].strip())
        for block in blocks
    )


def _validate_request(request: dict[str, Any]) -> None:
    model = request["modelId"]
    if not isinstance(model, str) or not model.strip() or len(model) > 2048:
        raise ConverseValidationError("modelId must be a nonempty string of at most 2048 characters.")
    if ":prompt/" in model:
        raise ConverseValidationError("Managed prompts are not supported by this text-only adapter.")
    messages = request["messages"]
    if not isinstance(messages, list) or not messages:
        raise ConverseValidationError("messages must be a nonempty list.")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("user", "assistant")
                or not _text_blocks(message["content"])):
            raise ConverseValidationError("Each message requires a user/assistant role and text content blocks.")
    if "system" in request and request["system"] != [] and not _text_blocks(request["system"]):
        raise ConverseValidationError("system must contain text blocks.")
    config = request.get("inferenceConfig", {})
    if not isinstance(config, dict) or set(config) - {"maxTokens", "temperature", "topP", "stopSequences"}:
        raise ConverseValidationError("Unsupported inferenceConfig fields.")
    if "maxTokens" in config and (type(config["maxTokens"]) is not int or config["maxTokens"] < 1):
        raise ConverseValidationError("maxTokens must be a positive integer.")
    for key in ("temperature", "topP"):
        if key in config:
            value = config[key]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ConverseValidationError("Sampling parameters must be finite numbers between zero and one.")
    if "stopSequences" in config:
        sequences = config["stopSequences"]
        if (not isinstance(sequences, list) or len(sequences) > 2500
                or any(not isinstance(item, str) or not item for item in sequences)):
            raise ConverseValidationError("stopSequences must be a list of at most 2500 nonempty strings.")


def parse_converse_response(response: Any) -> ConverseResult:
    """Extract only assistant text and public completion metadata."""
    try:
        message = response["output"]["message"]
        blocks = message["content"]
        stop_reason = response["stopReason"]
        usage = response["usage"]
        metrics = response["metrics"]
        if message["role"] != "assistant" or not isinstance(blocks, list) or not blocks:
            raise ValueError
        if not isinstance(stop_reason, str) or not stop_reason:
            raise ValueError
        texts = []
        for block in blocks:
            if not isinstance(block, dict) or len(block) != 1:
                raise ValueError
            if "text" in block:
                if not isinstance(block["text"], str):
                    raise ValueError
                texts.append(block["text"])
        if not isinstance(usage, dict) or not isinstance(metrics, dict):
            raise ValueError
        for key in ("inputTokens", "outputTokens", "totalTokens"):
            if type(usage[key]) is not int or usage[key] < 0:
                raise ValueError
        if type(metrics["latencyMs"]) is not int or metrics["latencyMs"] < 0:
            raise ValueError
        return ConverseResult("".join(texts), stop_reason, deepcopy(usage), {"latencyMs": metrics["latencyMs"]})
    except (KeyError, TypeError, ValueError):
        raise ConverseResponseError("Invalid Converse response.") from None


class MockConverseTransport:
    """Replay a copied synthetic fixture; record requests without external I/O.

    Responses do not simulate model inference or enforce generation settings.
    Parameters are preserved to exercise the official wire shape offline.
    """

    def __init__(self, *, response: dict[str, Any] | None = None, error_code: str | None = None):
        self._response = deepcopy(response) if response is not None else {
            "output": {"message": {"role": "assistant", "content": [
                {"text": "Synthetic offline review: submit this change for human review."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0},
            "metrics": {"latencyMs": 0},
        }
        self._error_code = error_code
        self.requests: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append(deepcopy(request))
        if self._error_code is not None:
            raise ConverseTransportError(self._error_code)
        return deepcopy(self._response)


class BedrockConverseOfflineProvider:
    """Application provider using only the built-in deterministic transport."""

    provider_name = "bedrock_converse_offline"
    provider_mode = "local_mock"

    def __init__(self, *, model_id: str = "synthetic-model", transport: MockConverseTransport | None = None):
        if transport is not None and type(transport) is not MockConverseTransport:
            raise ConverseValidationError("Only the built-in offline transport is supported.")
        self.model_id = model_id
        self.transport = transport if transport is not None else MockConverseTransport()

    def converse(self, *, modelId: str, messages: list[dict[str, Any]],
                 system: list[dict[str, str]] | None = None,
                 inferenceConfig: dict[str, Any] | None = None) -> ConverseResult:
        request = {"modelId": modelId, "messages": messages}
        if system is not None:
            request["system"] = system
        if inferenceConfig is not None:
            request["inferenceConfig"] = inferenceConfig
        _validate_request(request)
        return parse_converse_response(self.transport.converse(**deepcopy(request)))

    def review(self, request: ProviderRequest) -> ProviderResponse:
        try:
            result = self.converse(
                modelId=self.model_id,
                messages=[{"role": "user", "content": [{"text": json.dumps(asdict(request), sort_keys=True)}]}],
                system=[{"text": "Review synthetic evidence. Human approval is required before downstream action."}],
                inferenceConfig={"maxTokens": 256, "temperature": 0},
            )
            completed = result.stop_reason in ("end_turn", "stop_sequence") and bool(result.text.strip())
            summary = result.text if completed else "Offline Converse response did not complete a text review."
        except (ConverseValidationError, ConverseResponseError, ConverseTransportError):
            completed = False
            summary = "Offline Converse review failed; human review remains required."
        return ProviderResponse(
            provider_name=self.provider_name, provider_mode=self.provider_mode,
            status="completed" if completed else "blocked",
            recommendation="submit_for_human_review" if completed else "blocked_until_explicit_approval",
            summary=summary,
            boundary_notes=("Deterministic synthetic Converse transport only.",
                            "No external provider was called.",
                            "Human review remains required before downstream action."),
        )
