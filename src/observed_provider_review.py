"""Strict, deterministic mapping from validated synthetic runs to the existing provider contract."""
from dataclasses import asdict
import hashlib
from pathlib import Path

from src.execution_json import canonical, digest
from src.providers import ProviderRequest, ProviderResponse
from src.providers import bedrock_converse_offline


VERSION = 'p32-observed-provider-v1'
SUMMARY = 'Synthetic offline review: submit this change for human review.'
NOTES = ('Deterministic synthetic Converse transport only.', 'No external provider was called.',
         'Human review remains required before downstream action.')


def _source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PROVIDER_SOURCE_SHA256 = _source_hash(bedrock_converse_offline.__file__)
MAPPING_SOURCE_SHA256 = _source_hash(__file__)


def requests_for(evidence):
    """Project only bounded validated fields; no source text, paths or caller prompt."""
    requests = []
    for run in evidence['runs']:
        facts = {'evidence_sha256': evidence['evidence_sha256'], 'workflow_id': evidence['workflow_id'],
                 'run_id': run['run_id'], 'case_id': run['case_id'], 'source_ref': run['source_ref'],
                 'source_sha256': run['source_sha256'], 'sut_source_sha256': run['sut_source_sha256'],
                 'sut_version': run['sut_version'], 'timestamp': run['timestamp'],
                 'status': run['status'], 'steps': [
                     {'step': s['step'], **({'input': s['input']} if evidence.get('scope') == 'synthetic-banking'
                                           else {'subtotal': s['subtotal']}), 'expected': s['expected'],
                      'actual': s['actual'], 'status': s['status']} for s in run['steps']]}
        case = {'case_id': run['case_id'], 'title': 'Observed synthetic execution',
                'proposed_action': {'summary': 'Submit this observed synthetic run for human review.'},
                'evidence_inputs': [{'name': 'validated observed execution', 'classification': 'synthetic',
                                     'summary': canonical(facts)}],
                'risk_flags': [{'name': 'human_review_required', 'severity': 'high',
                                'mitigation': 'A separate simulated human decision is required.'}],
                'reviewer_role': 'governance_reviewer', 'ai_recommendation': {}}
        requests.append(ProviderRequest.from_case(case))
    return requests


def checked_response(value):
    """Accept only the known synthetic replay, never untrusted approval text."""
    if type(value) is not ProviderResponse:
        raise ValueError('Invalid provider response')
    if (value.provider_name != 'bedrock_converse_offline' or value.provider_mode != 'local_mock'
            or value.status != 'completed' or value.recommendation != 'submit_for_human_review'
            or value.summary != SUMMARY or type(value.external_api_calls) is not int or value.external_api_calls != 0
            or type(value.cloud_resources_created) is not int or value.cloud_resources_created != 0
            or value.adapter_send_status != 'not_sent' or value.boundary_notes != NOTES):
        raise ValueError('Invalid provider response')
    return value.to_dict()


def record_for(evidence, responses):
    if (_source_hash(bedrock_converse_offline.__file__) != PROVIDER_SOURCE_SHA256
            or _source_hash(__file__) != MAPPING_SOURCE_SHA256):
        raise ValueError('Provider or mapping source changed')
    requests = requests_for(evidence)
    if len(responses) != len(requests):
        raise ValueError('Incomplete provider responses')
    reviews = [{'case_id': request.case_id, 'run_id': run['run_id'],
                'request_sha256': digest(asdict(request)), 'response': checked_response(response)}
               for request, run, response in zip(requests, evidence['runs'], responses)]
    record = {'schema_version': VERSION, 'workflow_id': evidence['workflow_id'],
              'source_evidence_sha256': evidence['evidence_sha256'], 'provider_mode': 'OFFLINE_MOCK',
              'provider_name': 'bedrock_converse_offline', 'model_id': 'synthetic-model',
              'provider_source_sha256': PROVIDER_SOURCE_SHA256,
              'mapping_source_sha256': MAPPING_SOURCE_SHA256, 'decision': 'HUMAN_REVIEW_REQUIRED',
              'human_decision': 'NOT_RECORDED', 'external_api_calls': 0, 'reviews': reviews}
    record['review_sha256'] = digest(record)
    return record


def validate_record(evidence, record, trusted_hash):
    """Reconstruct the fixed replay and mapping without invoking a provider again."""
    expected_response = ProviderResponse('bedrock_converse_offline', 'local_mock', 'completed',
                                         'submit_for_human_review', SUMMARY, boundary_notes=NOTES)
    expected = record_for(evidence, [expected_response for _ in evidence['runs']])
    if type(record) is not dict or record.get('review_sha256') != trusted_hash or canonical(record) != canonical(expected):
        raise ValueError('Provider review evidence mismatch')
    return record
