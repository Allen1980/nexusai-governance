"""SME workflow regressions using synthetic local test cases."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import sme_workflow as sme
from src.providers.bedrock_converse_offline import MockConverseTransport


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "fixtures/browser_requests").glob("*.json"))


def response(text, stop="end_turn"):
    fixture = MockConverseTransport().converse()
    fixture["output"]["message"]["content"] = [{"text": text}]
    fixture["stopReason"] = stop
    return fixture


class SMEWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "cases.json"

    def write_cases(self, cases):
        self.path.write_text(json.dumps(cases), encoding="utf-8")
        return [self.path]

    def test_existing_regressions_normalize_without_executing_actions(self):
        evidence = sme.run_workflow(FIXTURES, "What happens when reviewer approval is missing?")
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(len(evidence["knowledge"]), 3)
        self.assertEqual(evidence["sources"][0]["test_case_id"], "P2-CASE-002")
        self.assertIn("HOLD_FOR_MISSING_APPROVAL", evidence["answer"])
        self.assertIn("[P2-CASE-002]", evidence["answer"])
        self.assertEqual(evidence["test_execution"], "NOT RUN")
        self.assertEqual(evidence["external_api_calls"], 0)
        self.assertEqual(evidence["provider"]["name"], "bedrock_converse_offline")
        self.assertEqual(evidence["provider"]["calls"], 1)
        self.assertTrue(evidence["checks"]["citations_verified"])
        source = evidence["sources"][0]
        self.assertEqual(source["sha256"], hashlib.sha256(FIXTURES[1].read_bytes()).hexdigest())
        for claim in evidence["claims"]:
            item = next(k for k in evidence["knowledge"] if k["test_case_id"] == claim["test_case_id"])
            self.assertEqual(claim["quote"], item[claim["field"]])

    def test_case_list_preserves_steps_and_json_pointer(self):
        paths = self.write_cases({"test_cases": [
            {"test_case_id": "TC-1", "title": " Invoice total ", "steps": ["Add two items", "Read total"],
             "preconditions": "A synthetic cart", "expected_result": "Total is 20."},
            {"test_case_id": "TC-2", "title": "Shipping", "steps": "Select delivery",
             "expected_result": "Delivery is free."}]})
        result = sme.run_workflow(paths, "What is the invoice total?", limit=1)
        item = result["knowledge"][0]
        self.assertEqual(item["title"], "Invoice total")
        self.assertEqual(item["steps"], ["Add two items", "Read total"])
        self.assertEqual(item["preconditions"], "A synthetic cart")
        self.assertEqual(result["sources"][0]["pointer"], "/test_cases/0")
        self.assertIn("Total is 20.", result["answer"])
        self.assertNotIn("Delivery is free", result["answer"])

    def test_case_id_query_and_input_order_are_deterministic(self):
        first = sme.run_workflow(FIXTURES, "Explain P2-CASE-003", limit=1)
        self.assertEqual(first["sources"][0]["test_case_id"], "P2-CASE-003")
        self.assertIn("KILL_EXTERNAL_SIDE_EFFECT_ATTEMPT", first["answer"])
        self.assertEqual(first, sme.run_workflow(list(reversed(FIXTURES)), "Explain P2-CASE-003", limit=1))

    def test_unrelated_or_stopword_only_query_does_not_call_provider(self):
        for query in ("Explain lunar geology", "What is the?"):
            with self.subTest(query=query):
                transport = MockConverseTransport(error_code="must_not_dispatch")
                result = sme.run_workflow(FIXTURES, query, transport=transport)
                self.assertEqual(result["status"], "no_match")
                self.assertEqual(result["sources"], [])
                self.assertEqual(result["claims"], [])
                self.assertEqual(transport.requests, [])

    def test_offline_deterministic_without_network_or_environment(self):
        with patch("socket.socket", side_effect=AssertionError("network forbidden")), patch.dict("os.environ", {}, clear=True):
            first = sme.run_workflow(FIXTURES, "prohibited form submission")
            second = sme.run_workflow(FIXTURES, "prohibited form submission")
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "answered")

    def test_invalid_inputs_and_duplicate_ids_fail_before_dispatch(self):
        valid = {"test_case_id": "TC-1", "title": "Invoice", "steps": ["Read"], "expected_result": "20"}
        for data in ([], {}, [valid, valid], [dict(valid, expected_result=" ")],
                     [dict(valid, steps=[42])], [dict(valid, title=False)], [dict(valid, preconditions=42)]):
            with self.subTest(data=data):
                transport = MockConverseTransport()
                with self.assertRaises(ValueError):
                    sme.run_workflow(self.write_cases(data), "invoice", transport=transport)
                self.assertEqual(transport.requests, [])
        for query, limit in ((" ", 3), (None, 3), ("invoice", 0), ("invoice", True)):
            with self.assertRaises(ValueError):
                sme.run_workflow(FIXTURES, query, limit=limit)

    def test_provider_failures_or_unverifiable_claims_block_answer(self):
        invalid = [
            response("not JSON"), response('{"claims": []}'),
            response(json.dumps({"claims": [{"test_case_id": "invented", "field": "expected_result", "quote": "fake"}]})),
            response(json.dumps({"claims": [{"test_case_id": "P2-CASE-003", "field": "expected_result", "quote": "fake"}]})),
            response("{}", "max_tokens"), {},  # Mock incomplete and malformed Converse responses.
            response('{"claims": [], "answer": "unverified prose"}'),
        ]
        transports = [MockConverseTransport(response=x) for x in invalid]
        transports.append(MockConverseTransport(error_code="ThrottlingException"))
        for transport in transports:
            with self.subTest(transport=transport):
                result = sme.run_workflow(FIXTURES, "prohibited form", transport=transport)
                self.assertEqual(result["status"], "blocked")
                self.assertEqual(result["answer"], "")
                self.assertEqual(result["claims"], [])
                self.assertFalse(result["checks"]["citations_verified"])

    def test_valid_replay_uses_converse_and_only_retrieved_sources(self):
        quote = "The request is held because reviewer_decision is intentionally omitted."
        payload = {"claims": [{"test_case_id": "P2-CASE-002", "field": "expected_result", "quote": quote}]}
        transport = MockConverseTransport(response=response(json.dumps(payload)))
        result = sme.run_workflow(FIXTURES, "missing reviewer", transport=transport, limit=1)
        self.assertEqual(result["status"], "answered")
        self.assertIn(quote, result["answer"])
        request = transport.requests[0]
        self.assertEqual(request["modelId"], "synthetic-model")
        self.assertEqual(request["messages"][0]["role"], "user")
        context = json.loads(request["messages"][0]["content"][0]["text"])
        self.assertEqual([x["test_case_id"] for x in context["knowledge"]], ["P2-CASE-002"])
        excluded = MockConverseTransport(response=response(json.dumps(payload)))
        self.assertEqual(sme.run_workflow(FIXTURES, "prohibited form", transport=excluded, limit=1)["status"], "blocked")

    def test_source_edit_changes_evidence_identity(self):
        data = {"test_case_id": "TC-1", "title": "Invoice", "steps": ["Read"], "expected_result": "20"}
        first = sme.run_workflow(self.write_cases(data), "invoice")
        data["expected_result"] = "30"
        second = sme.run_workflow(self.write_cases(data), "invoice")
        self.assertNotEqual(first["evidence_id"], second["evidence_id"])
        self.assertNotEqual(first["corpus_sha256"], second["corpus_sha256"])

    def test_cli_emits_json_and_preserves_existing_output(self):
        output = Path(self.temp.name) / "evidence.json"
        command = [sys.executable, "-m", "src.sme_workflow", "--cases", *map(str, FIXTURES),
                   "--query", "missing reviewer", "--output", str(output)]
        run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        evidence = json.loads(output.read_text())
        self.assertEqual(evidence["status"], "answered")
        original = output.read_bytes()
        again = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(again.returncode, 2)
        self.assertEqual(output.read_bytes(), original)
        self.path.write_text("invalid JSON")
        invalid = subprocess.run([sys.executable, "-m", "src.sme_workflow", "--cases", str(self.path),
                                  "--query", "invoice"], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(json.loads(invalid.stderr)["status"], "invalid_input")


if __name__ == "__main__":
    unittest.main()
