import json
from unittest.mock import patch

import pytest

from src.sme_workflow import run_workflow
from src.providers.local_llm_transport import LocalInferenceRejected


@pytest.fixture
def cases(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({
        "test_case_id": "TC-1",
        "title": "Synthetic invoice",
        "steps": ["Read total"],
        "expected_result": "20",
    }))
    return [path]


def test_model_selects_verified_fact(cases):
    with patch(
        "src.providers.local_llm_transport.infer_local",
        return_value={
            "output": {"ids": ["2"]},
            "request_sha256": "a" * 64,
            "response_sha256": "b" * 64,
        },
    ):
        r = run_workflow(cases, "TC-1", local_llm=True)
    assert r["status"] == "answered"
    assert r["claims"][0]["quote"] == "20"
    assert r["checks"]["citations_verified"]
    assert r["execution_approved"] is False
    assert r["human_review_required"] is True
    assert r["test_execution"] == "NOT RUN"


@pytest.mark.parametrize("ids", [
    [], ["999"], ["2", "2"]
])
def test_invalid_selection_blocks(cases, ids):
    with patch(
        "src.providers.local_llm_transport.infer_local",
        return_value={"output": {"ids": ids}},
    ):
        r = run_workflow(cases, "TC-1", local_llm=True)
    assert r["status"] == "blocked"
    assert r["claims"] == []
    assert r["execution_approved"] is False


def test_provider_failure_blocks(cases):
    with patch(
        "src.providers.local_llm_transport.infer_local",
        side_effect=LocalInferenceRejected("TEST"),
    ):
        r = run_workflow(cases, "TC-1", local_llm=True)
    assert r["status"] == "blocked"
    assert r["answer"] == ""


def test_no_match_does_not_dispatch(cases):
    with patch(
        "src.providers.local_llm_transport.infer_local"
    ) as infer:
        r = run_workflow(
            cases, "unrelated astronomy", local_llm=True
        )
    infer.assert_not_called()
    assert r["status"] == "no_match"


def test_default_stays_offline(cases):
    with patch(
        "src.providers.local_llm_transport.infer_local"
    ) as infer:
        r = run_workflow(cases, "TC-1")
    infer.assert_not_called()
    assert r["status"] == "answered"
