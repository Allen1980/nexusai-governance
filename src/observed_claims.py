"""Validate versioned offline claims against already-validated observed runs.

The provider supplies claims, not validation decisions or human approvals.
The caller must first revalidate evidence against its trusted local digest.
"""
import re
import hashlib
from dataclasses import asdict
from pathlib import Path

from src.execution_json import canonical, digest, strict_json
from src.providers.bedrock_converse_offline import BedrockConverseOfflineProvider, MockConverseTransport

VERSION = 'p33-observed-claims-v1'
FACT_FIELDS = {'OBSERVED_VALUE': 'actual', 'EXPECTED_VALUE': 'expected', 'STEP_OUTCOME': 'status'}
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _run_index(evidence, run, diagnostic=False):
    required_status = 'FAIL' if diagnostic else 'PASS'
    if type(evidence) is not dict or evidence.get('status') != required_status or type(run) is not dict or run.get('status') != required_status:
        raise ValueError('Risk gate blocked claims')
    runs = evidence.get('runs')
    if type(runs) is not list or type(run.get('run_id')) is not str:
        raise ValueError('Invalid run')
    indices = [i for i, candidate in enumerate(runs)
               if type(candidate) is dict and candidate.get('run_id') == run['run_id']]
    if len(indices) != 1 or runs[indices[0]] != run:
        raise ValueError('Unknown or duplicate run')
    sha = evidence.get('evidence_sha256')
    if type(sha) is not str or not re.fullmatch(r'[a-f0-9]{64}', sha):
        raise ValueError('Invalid evidence ID')
    return indices[0]


def _reference(evidence, run, index, step, field):
    return {'evidence_id': evidence['evidence_sha256'], 'evidence_sha256': evidence['evidence_sha256'],
            'workflow_id': evidence['workflow_id'], 'scenario_id': evidence.get('scenario_id'),
            'run_id': run['run_id'], 'case_id': run['case_id'],
            'step': step['step'], 'pointer': f'/runs/{index}/steps/{step["step"] - 1}/{field}'}


def fixture_claims(evidence, run, diagnostic=False):
    index = _run_index(evidence, run, diagnostic)
    claims = []
    for step in run['steps']:
        if diagnostic and step.get('status') == 'NOT_RUN':
            continue
        for kind, field in FACT_FIELDS.items():
            claims.append({'schema_version': VERSION, 'claim_id': f'claim-{run["run_id"]}-{step["step"]}-{kind.lower()}',
                           'claim_type': kind, 'evidence_refs': [_reference(evidence, run, index, step, field)],
                           'value': step[field]})
    return {'schema_version': VERSION, 'claims': claims}


def validate_claims(text, evidence, run, diagnostic=False):
    index = _run_index(evidence, run, diagnostic)
    if type(text) is not str or len(text.encode('utf-8')) > 65536:
        raise ValueError('Invalid claims response')
    try:
        payload = strict_json(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid claims JSON') from exc
    if (type(payload) is not dict or set(payload) != {'schema_version', 'claims'}
            or payload['schema_version'] != VERSION or type(payload['claims']) is not list
            or not 1 <= len(payload['claims']) <= 80):
        raise ValueError('Invalid claims envelope')
    steps = run.get('steps')
    if type(steps) is not list or not steps or len(steps) > 20:
        raise ValueError('Invalid observed steps')
    for i, step in enumerate(steps, 1):
        if diagnostic and type(step) is dict and step.get('status') == 'NOT_RUN':
            if type(step.get('step')) is not int or step['step'] != i or step.get('actual') is not None or step.get('observed') is not None:
                raise ValueError('Invalid not-run observation')
            continue
        if (type(step) is not dict or type(step.get('step')) is not int or step['step'] != i
                or type(step.get('actual')) not in (int, str) or type(step.get('expected')) is not type(step.get('actual'))
                or (type(step['actual']) is str and (step['actual'] not in ('PENDING', 'ACTIVE', 'SUSPENDED', 'CANCELLED')))
                or step.get('status') != ('PASS' if step['actual'] == step['expected'] else 'FAIL')
                or (not diagnostic and step['status'] != 'PASS')):
            raise ValueError('Missing, blocked or contradictory observation')
    if diagnostic and not any(step['status'] == 'FAIL' for step in steps):
        raise ValueError('Missing diagnostic failure')
    required = {(s['step'], kind) for s in steps if s.get('status') != 'NOT_RUN' for kind in FACT_FIELDS}
    seen_ids, seen_facts, results = set(), set(), []
    for claim in payload['claims']:
        if (type(claim) is not dict or set(claim) != {'schema_version', 'claim_id', 'claim_type', 'evidence_refs', 'value'}
                or claim['schema_version'] != VERSION or type(claim['claim_id']) is not str
                or not re.fullmatch(r'[A-Za-z0-9._-]{1,120}', claim['claim_id']) or claim['claim_id'] in seen_ids
                or type(claim['claim_type']) is not str or type(claim['evidence_refs']) is not list
                or len(claim['evidence_refs']) != 1 or type(claim['evidence_refs'][0]) is not dict):
            raise ValueError('Invalid claim structure')
        seen_ids.add(claim['claim_id'])
        ref = claim['evidence_refs'][0]
        n = ref.get('step')
        if type(n) is not int or not 1 <= n <= len(steps):
            raise ValueError('Unknown evidence step')
        if steps[n - 1].get('status') == 'NOT_RUN':
            raise ValueError('Claim references an unexecuted step')
        kind = claim['claim_type']
        field = FACT_FIELDS.get(kind, 'actual' if kind == 'INFERENCE' else None)
        if field is None or canonical(ref) != canonical(_reference(evidence, run, index, steps[n - 1], field)):
            raise ValueError('Evidence reference mismatch')
        if kind == 'INFERENCE':
            value = claim['value']
            if value != 'FURTHER_REVIEW_RECOMMENDED' or type(value) is not str:
                raise ValueError('Unsupported inference or approval assertion')
            state = 'NEEDS_HUMAN_REVIEW'
        else:
            expected = steps[n - 1][field]
            expected_id = f'claim-{run["run_id"]}-{n}-{kind.lower()}'
            if (claim['claim_id'] != expected_id or (n, kind) in seen_facts
                    or type(claim['value']) is not type(expected) or claim['value'] != expected):
                raise ValueError('Claim contradicts observation')
            seen_facts.add((n, kind))
            state = {'OBSERVED_VALUE': 'VERIFIED_OBSERVATION', 'EXPECTED_VALUE': 'VERIFIED_EXPECTATION',
                     'STEP_OUTCOME': 'VERIFIED_DERIVED_OUTCOME'}[kind]
        results.append({**claim, 'validation': state})
    if seen_facts != required:
        raise ValueError('Missing factual claims')
    return {'schema_version': VERSION, 'claims': results, 'human_review_required': True}


def run_claim_replay(evidence, run, request):
    """Replay a locally constructed single-text-block response, never real inference."""
    payload = fixture_claims(evidence, run)
    wire = {'output': {'message': {'role': 'assistant', 'content': [{'text': canonical(payload)}]}},
            'stopReason': 'end_turn', 'usage': {'inputTokens': 0, 'outputTokens': 0, 'totalTokens': 0},
            'metrics': {'latencyMs': 0}}
    provider = BedrockConverseOfflineProvider(transport=MockConverseTransport(response=wire))
    result = provider.converse(modelId='synthetic-model',
                               messages=[{'role': 'user', 'content': [{'text': canonical(asdict(request))}]}],
                               system=[{'text': 'Return synthetic claims only; human review is required.'}],
                               inferenceConfig={'maxTokens': 256, 'temperature': 0})
    if result.stop_reason != 'end_turn':
        raise ValueError('Incomplete claims response')
    return result.text


def claims_record(evidence, provider_record, texts, provider_mode='OFFLINE_MOCK'):
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Claims source changed')
    if provider_mode not in ('OFFLINE_MOCK', 'OPENAI_DRY_RUN'):
        raise ValueError('Invalid claims provider mode')
    if len(texts) != len(evidence['runs']):
        raise ValueError('Incomplete claims responses')
    runs = []
    for run, text in zip(evidence['runs'], texts):
        checked = validate_claims(text, evidence, run)
        runs.append({'run_id': run['run_id'], 'case_id': run['case_id'], 'claims': checked['claims']})
    record = {'schema_version': 'p33-claims-review-v1', 'workflow_id': evidence['workflow_id'],
              'source_evidence_sha256': evidence['evidence_sha256'],
              'provider_review_sha256': provider_record['review_sha256'], 'claims_source_sha256': SOURCE_SHA256,
              'provider_mode': provider_mode, 'human_decision': 'NOT_RECORDED',
              'human_review_required': True, 'runs': runs}
    if provider_mode == 'OPENAI_DRY_RUN':
        from src.providers import openai_responses
        from src.observed_provider_review import requests_for
        if hashlib.sha256(Path(openai_responses.__file__).read_bytes()).hexdigest() != openai_responses.SOURCE_SHA256:
            raise ValueError('Adapter source changed')
        record['dry_run_provenance'] = {
            'adapter_source_sha256': openai_responses.SOURCE_SHA256,
            'model_id': 'synthetic-configured-model',
            'provider_requests_sha256': [digest(asdict(request)) for request in requests_for(evidence)],
            'responses_requests_sha256': [digest(openai_responses.build_request(
                'synthetic-configured-model', request, fixture_claims(evidence, run)))
                for run, request in zip(evidence['runs'], requests_for(evidence))],
            'claims_payloads_sha256': [digest(strict_json(text)) for text in texts],
            'network': 'NOT_SENT',
        }
    record['claims_review_sha256'] = digest(record)
    return record


def validate_claims_record(evidence, provider_record, record, trusted_hash):
    if type(record) is not dict or type(record.get('runs')) is not list:
        raise ValueError('Invalid claims record')
    texts = []
    for entry in record['runs']:
        if type(entry) is not dict or set(entry) != {'run_id', 'case_id', 'claims'} or type(entry['claims']) is not list:
            raise ValueError('Invalid claims record run')
        claims = []
        for claim in entry['claims']:
            if type(claim) is not dict or 'validation' not in claim:
                raise ValueError('Invalid stored claim')
            claims.append({k: v for k, v in claim.items() if k != 'validation'})
        texts.append(canonical({'schema_version': VERSION, 'claims': claims}))
    reconstructed = claims_record(evidence, provider_record, texts, record.get('provider_mode'))
    if record.get('claims_review_sha256') != trusted_hash or canonical(record) != canonical(reconstructed):
        raise ValueError('Claims record mismatch')
    return record
