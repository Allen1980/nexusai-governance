import json
from unittest.mock import patch

import pytest

from src.providers.local_llm_transport import (
    infer_local,
    LocalInferenceRejected,
)

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}

MESSAGES = [{"role": "user", "content": "Synthetic test"}]


def response_data():
    return {
        "model": "nexus-open-smoke",
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": '{"answer":"synthetic"}',
            },
        }],
    }


def invoke(data, status=200, raw=None):
    with patch(
        "src.providers.local_llm_transport.http.client.HTTPConnection"
    ) as factory:
        conn = factory.return_value
        response = conn.getresponse.return_value
        response.status = status
        response.read.return_value = (
            raw if raw is not None
            else json.dumps(data).encode()
        )

        try:
            return infer_local(
                MESSAGES, SCHEMA, enabled=True
            )
        finally:
            factory.assert_called_once_with(
                "127.0.0.1", 8080, timeout=180
            )
            conn.close.assert_called_once()


def test_disabled_by_default():
    with patch(
        "src.providers.local_llm_transport.http.client.HTTPConnection"
    ) as factory:
        with pytest.raises(LocalInferenceRejected):
            infer_local(MESSAGES, SCHEMA)
        factory.assert_not_called()


def test_valid_output_remains_untrusted():
    result = invoke(response_data())
    assert result["output"] == {"answer": "synthetic"}
    assert result["execution_approved"] is False
    assert result["test_execution"] == "NOT_RUN"
    assert result["governance_validation"] == "PENDING"
    assert len(result["response_sha256"]) == 64


@pytest.mark.parametrize("mutation", [
    "wrong_model",
    "truncated",
    "tool_call",
    "function_call",
    "invalid_schema",
    "invalid_json",
    "duplicate_key",
    "non_finite",
    "wrong_role",
    "empty_choices",
])
def test_reject_invalid_output(mutation):
    data = response_data()
    choice = data["choices"][0]
    message = choice["message"]

    if mutation == "wrong_model":
        data["model"] = "other"
    elif mutation == "truncated":
        choice["finish_reason"] = "length"
    elif mutation == "tool_call":
        message["tool_calls"] = [{"id": "synthetic"}]
    elif mutation == "function_call":
        message["function_call"] = {"name": "synthetic"}
    elif mutation == "invalid_schema":
        message["content"] = '{"answer":123}'
    elif mutation == "invalid_json":
        message["content"] = "not JSON"
    elif mutation == "duplicate_key":
        message["content"] = '{"answer":"a","answer":"b"}'
    elif mutation == "non_finite":
        message["content"] = '{"answer":NaN}'
    elif mutation == "wrong_role":
        message["role"] = "user"
    elif mutation == "empty_choices":
        data["choices"] = []

    with pytest.raises(LocalInferenceRejected):
        invoke(data)


@pytest.mark.parametrize("status", [301, 401, 429, 500])
def test_http_error(status):
    with pytest.raises(LocalInferenceRejected):
        invoke(response_data(), status=status)


def test_oversized_response():
    with pytest.raises(LocalInferenceRejected):
        invoke(response_data(), raw=b"x" * 262145)


def test_timeout():
    with patch(
        "src.providers.local_llm_transport.http.client.HTTPConnection"
    ) as factory:
        conn = factory.return_value
        conn.getresponse.side_effect = TimeoutError()
        with pytest.raises(LocalInferenceRejected):
            infer_local(MESSAGES, SCHEMA, enabled=True)
        conn.close.assert_called_once()
