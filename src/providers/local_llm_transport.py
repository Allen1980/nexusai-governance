"""Bounded local inference transport. No execution authority."""

import hashlib
import http.client
import json
from jsonschema import Draft202012Validator


class LocalInferenceRejected(RuntimeError):
    """Inference failed closed."""


def _reject_constant(value):
    raise ValueError("NON_FINITE_JSON")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _decode(raw):
    return json.loads(
        raw,
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def infer_local(messages, schema, *, enabled=False):
    """Return untrusted model output after transport validation."""

    if enabled is not True:
        raise LocalInferenceRejected("LOCAL_INFERENCE_DISABLED")

    try:
        Draft202012Validator.check_schema(schema)

        if not isinstance(messages, list) or not messages:
            raise ValueError("INVALID_MESSAGES")

        for message in messages:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in {"system", "user"}
                or not isinstance(message["content"], str)
            ):
                raise ValueError("INVALID_MESSAGE")

        payload = {
            "model": "nexus-open-smoke",
            "messages": messages,
            "temperature": 0,
            "seed": 42,
            "max_tokens": 1024,
            "stream": False,
            "response_format": {
                "type": "json_object",
                "schema": schema,
            },
        }

        body = json.dumps(
            payload, allow_nan=False
        ).encode("utf-8")

        if len(body) > 65536:
            raise ValueError("REQUEST_TOO_LARGE")

    except Exception:
        raise LocalInferenceRejected(
            "INVALID_REQUEST_CONTRACT"
        ) from None

    conn = http.client.HTTPConnection(
        "127.0.0.1", 8080, timeout=180
    )

    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )

        response = conn.getresponse()

        if response.status != 200:
            raise ValueError("HTTP_ERROR")

        raw = response.read(262145)

        if len(raw) > 262144:
            raise ValueError("RESPONSE_TOO_LARGE")

        data = _decode(raw)

        if data.get("model") != "nexus-open-smoke":
            raise ValueError("MODEL_MISMATCH")

        choices = data.get("choices")

        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("INVALID_CHOICES")

        choice = choices[0]

        if choice.get("finish_reason") != "stop":
            raise ValueError("INCOMPLETE_OUTPUT")

        message = choice["message"]

        if message.get("role") != "assistant":
            raise ValueError("INVALID_ROLE")

        if message.get("tool_calls") or message.get("function_call"):
            raise ValueError("TOOL_CALL_REJECTED")

        output = _decode(message["content"])

        Draft202012Validator(schema).validate(output)

        return {
            "mode": "LOCAL_LLM_UNTRUSTED_OUTPUT",
            "output": output,
            "request_sha256": hashlib.sha256(body).hexdigest(),
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "execution_approved": False,
            "test_execution": "NOT_RUN",
            "governance_validation": "PENDING",
        }

    except Exception:
        raise LocalInferenceRejected(
            "LOCAL_RESPONSE_REJECTED"
        ) from None

    finally:
        conn.close()
