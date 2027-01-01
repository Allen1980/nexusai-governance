"""Responses API wire adapter; live transport requires explicit opt-in and authorization.

The caller must first verify evidence against its independently retained digest.
The offline console only constructs FakeHTTPTransport; no credential is needed.
"""
import http.client
import hashlib
import os
import socket
from dataclasses import asdict
from pathlib import Path

from jsonschema import Draft202012Validator

from src.execution_json import canonical, strict_json
from src.observed_claims import VERSION, fixture_claims, validate_claims
from src.providers.base import ProviderRequest, ProviderResponse

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


_string = {'type': 'string'}
CLAIMS_SCHEMA = _object({
    'schema_version': {'type': 'string', 'enum': [VERSION]},
    'claims': {'type': 'array', 'items': _object({
        'schema_version': {'type': 'string', 'enum': [VERSION]},
        'claim_id': _string,
        'claim_type': {'type': 'string', 'enum': ['OBSERVED_VALUE', 'EXPECTED_VALUE', 'STEP_OUTCOME', 'INFERENCE']},
        'evidence_refs': {'type': 'array', 'items': _object({
            'evidence_id': _string, 'evidence_sha256': _string, 'workflow_id': _string,
            'scenario_id': {'type': ['string', 'null']}, 'run_id': _string, 'case_id': _string,
            'step': {'type': 'integer'}, 'pointer': _string,
        })},
        'value': {'anyOf': [{'type': 'integer'}, {'type': 'string'}]},
    })},
})


def build_request(model, request, references):
    """Build the exact stateless wire body from a bounded provider request."""
    manifest = [{k: v for k, v in claim.items() if k != 'value'} for claim in references['claims']]
    return {'model': model, 'store': False, 'max_output_tokens': 2048,
            'input': [{'role': 'developer', 'content': 'Return JSON claims only. Cite the supplied evidence; never assert approval.'},
                      {'role': 'user', 'content': canonical({'request': asdict(request),
                                                             'reference_manifest': manifest})}],
            'text': {'format': {'type': 'json_schema', 'name': 'observed_claims',
                                'strict': True, 'schema': CLAIMS_SCHEMA}}}


class FakeHTTPTransport:
    """In-memory HTTP-shaped transport. It never creates a socket or reads keys."""
    def __init__(self, status=200, body='', error=None):
        self.status, self.body, self.error = status, body, error
        self.requests = []

    def post(self, body, timeout):
        self.requests.append({'path': '/v1/responses', 'body': body, 'timeout': timeout})
        if self.error:
            raise self.error
        return self.status, self.body


class LiveHTTPTransport:
    """Disabled until an authenticated approval and trusted registry are wired."""
    def __init__(self, enabled=False, human_authorized=False):
        self.enabled, self.human_authorized = enabled, human_authorized

    def post(self, body, timeout):
        raise ValueError('Live execution disabled: trusted authorization unavailable')


def _live_authorization_is_valid():
    # No authenticated approval or independent evidence registry is wired yet.
    return False


def _http_post_after_authorization(body, timeout):
    """Unwired HTTPS implementation for a future explicitly authorized pilot."""
    if not _live_authorization_is_valid():
        raise ValueError('Live execution disabled: trusted authorization unavailable')
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise ValueError('Credential unavailable')
    connection = http.client.HTTPSConnection('api.openai.com', 443, timeout=timeout)
    try:
        connection.request('POST', '/v1/responses', canonical(body).encode('utf-8'),
                           {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
        response = connection.getresponse()
        data = response.read(262145)
        if len(data) > 262144:
            raise ValueError('Response too large')
        return response.status, data
    finally:
        connection.close()


class OpenAIResponsesProvider:
    """ProviderRequest to Responses API to P3.3-validated claims.

    Instances are single-use; uncertain outcomes cannot automatically retry.
    """
    provider_name = 'openai_responses'

    def __init__(self, evidence, run, model, transport=None, timeout=15):
        if type(model) is not str or not model.strip() or len(model) > 128:
            raise ValueError('Configured model required')
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError('Invalid timeout')
        self.evidence, self.run, self.model = evidence, run, model
        self.transport = transport
        self.timeout = timeout
        self.provider_mode = 'dry_run' if type(transport) is FakeHTTPTransport else 'live'
        self.claims = self.claims_text = None
        self.used = False

    def review(self, request):
        if self.used:
            raise ValueError('Provider request already attempted')
        self.used = True
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError('Adapter source changed')
        if type(request) is not ProviderRequest or request.case_id != self.run.get('case_id'):
            raise ValueError('Invalid provider request')
        # Validate observation completeness and PASS semantics before any transport.
        try:
            references = fixture_claims(self.evidence, self.run)
            validate_claims(canonical(references), self.evidence, self.run)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('Evidence gate blocked') from exc
        if type(self.transport) is not FakeHTTPTransport:
            raise ValueError('Live execution disabled')
        body = build_request(self.model, request, references)
        try:
            status, raw = self.transport.post(body, timeout=self.timeout)
            if status != 200:
                raise ValueError('HTTP response rejected')
            if type(raw) not in (str, bytes) or len(raw) > 262144:
                raise ValueError('Invalid response size')
            response = strict_json(raw)
            if (type(response) is not dict or response.get('object') != 'response'
                    or type(response.get('id')) is not str or not response['id']
                    or response.get('model') != self.model
                    or response.get('status') != 'completed'
                    or response.get('error') is not None or response.get('incomplete_details') is not None):
                raise ValueError('Response incomplete or failed')
            output = response.get('output')
            if type(output) is not list or not output or any(type(item) is not dict for item in output):
                raise ValueError('Invalid response output')
            if any(item.get('type') not in ('message', 'reasoning') for item in output):
                raise ValueError('Unsupported response output')
            messages = [item for item in output if item.get('type') == 'message']
            if len(messages) != 1:
                raise ValueError('Invalid response message count')
            message = messages[0]
            if (message.get('type') != 'message' or message.get('role') != 'assistant'
                    or message.get('status') != 'completed'):
                raise ValueError('Invalid response message')
            content = message.get('content')
            if (type(content) is not list or len(content) != 1 or type(content[0]) is not dict
                    or content[0].get('type') != 'output_text' or type(content[0].get('text')) is not str):
                raise ValueError('Refusal or invalid response content')
            text = content[0]['text']
            parsed = strict_json(text)
            if not Draft202012Validator(CLAIMS_SCHEMA).is_valid(parsed):
                raise ValueError('Invalid claims schema')
            checked = validate_claims(text, self.evidence, self.run)
        except (ValueError, TypeError, KeyError, OSError, socket.timeout, RecursionError) as exc:
            raise ValueError('OpenAI response blocked') from exc
        self.claims_text, self.claims = text, checked
        return ProviderResponse(self.provider_name, self.provider_mode, 'completed', 'submit_for_human_review',
                                'Claims validated against synthetic evidence; human review required.',
                                external_api_calls=0 if self.provider_mode == 'dry_run' else 1,
                                adapter_send_status='not_sent' if self.provider_mode == 'dry_run' else 'sent',
                                boundary_notes=('Provider does not grant human approval.',))
