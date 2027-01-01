from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

ROOT = Path(__file__).resolve().parents[2]
REQUEST_SCHEMA_PATH = ROOT / "schemas" / "p3-controlled-inference-request.schema.json"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "p3-controlled-inference-response.schema.json"


class ControlledInferenceValidationError(ValueError):
    """Stable public-safe validation failure for the P3 inference boundary."""


class ControlledInferenceBoundaryError(ValueError):
    """Stable boundary-routing/control failure that does not imply provider failure."""


@lru_cache(maxsize=2)
def _validator(schema_path: str) -> Draft202012Validator:
    with Path(schema_path).open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _validate(
    payload: Mapping[str, Any], schema_path: Path, label: str
) -> dict[str, Any]:
    candidate = json.loads(json.dumps(dict(payload)))
    validator = _validator(str(schema_path))
    try:
        validator.validate(candidate)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise ControlledInferenceValidationError(
            f"{label} schema validation failed at {path}: {exc.validator}"
        ) from None
    return candidate


@dataclass(frozen=True)
class ControlledInferenceRequest:
    _canonical_json: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ControlledInferenceRequest":
        candidate = _validate(payload, REQUEST_SCHEMA_PATH, "request")
        canonical = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        return cls(canonical)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._canonical_json)

    @property
    def request_id(self) -> str:
        return str(self.to_dict()["request_id"])

    @property
    def correlation_id(self) -> str:
        return str(self.to_dict()["correlation_id"])

    @property
    def provider_name(self) -> str:
        return str(self.to_dict()["provider_name"])

    @property
    def provider_mode(self) -> str:
        return str(self.to_dict()["provider_mode"])

    @property
    def model_id(self) -> str:
        return str(self.to_dict()["model_id"])

    @property
    def aws_region(self) -> str:
        return str(self.to_dict()["aws_region"])


def validate_controlled_inference_response(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return _validate(payload, RESPONSE_SCHEMA_PATH, "response")
