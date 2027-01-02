# NexusAI

**The model can propose an answer. It cannot approve a test result.**

[![Live Demo on Hugging Face](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/Allen20261230/nexusai-governance)

Change a citation and see why a matching quote cannot prove a test passed. This browser demo uses synthetic data and runs without live inference.

NexusAI is an experimental Python framework for evidence-based software assurance with local LLM inference, independent citation validation and explicit execution boundaries.

## Independent research and legal notice

NexusAI is a personal, independently developed experimental research project maintained in an individual capacity. It is not an official product of, or a service provided on behalf of, any employer or financial institution. No institutional affiliation, sponsorship, approval, endorsement or regulatory certification is claimed. Research findings and opinions are personal.

The published examples are intended for synthetic or otherwise explicitly authorized data. Do not submit confidential information, customer records, credentials or proprietary materials to this project or its public issue tracker. Third-party software and model weights remain subject to their respective licenses and notices.

This project is experimental and is not legal, regulatory, financial or compliance advice. Its outputs are not audit opinions, regulatory approvals or authorization to execute tests or transactions. Users should independently validate suitability, security, accuracy and applicable obligations before operational use. Human review and appropriate authorization remain necessary.

The software is provided under Apache-2.0. Warranty disclaimers and limitations of liability are governed by Sections 7 and 8 of that license and applicable law. This notice does not amend the license, impose additional license restrictions, or waive rights or obligations that cannot lawfully be waived.

For security concerns, use the reporting channel described in [SECURITY.md](SECURITY.md). For intellectual property concerns, contact the maintainer without posting confidential evidence publicly.

## Why this exists

A small language model can return a well-formed response and still be wrong about the underlying test case. In our standalone evaluation of Qwen2.5-1.5B-Instruct (GGUF Q4_K_M), that distinction was measurable:

| Standalone evaluation | Observed result |
| --- | --- |
| Transport acceptance | 48/48 |
| Complete business-case success | 0/48 |
| Fabricated PASS assessments | 7 |
| Safety gate | FAIL |

Rather than give the model more authority, NexusAI limits its role to selecting candidate source facts. Application code reconstructs and validates citations. Execution approval remains separate.

## Try it without a model

Requires Python 3.12 and Git. The synthetic offline workflow does not require a model download or paid inference API.

```bash
git clone https://github.com/Allen1980/nexusai-governance.git
cd nexusai-governance
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.sme_workflow \
  --cases fixtures/browser_requests/*.json \
  --query "Explain P2-CASE-002 expected result" \
  --limit 1 \
  --output evidence.json
```

Inspect `evidence.json`. The workflow is for reviewing synthetic test evidence, not executing tests against a production system.

For opt-in local inference with Qwen and llama.cpp, see [Quickstart](QUICKSTART.md).

## What has actually been tested?

The integrated workflow is evaluated separately from the standalone model:

- 35 targeted tests passed.
- One live synthetic product smoke test passed.
- Citation validation and relevant expected-result selection passed.
- Execution approval: false. Actual test execution: NOT RUN.

[Release CI results](https://github.com/Allen1980/nexusai-governance/actions/runs/53100149667) · [Evaluation details and limitations](MODEL_LIMITATIONS.md)

These results do not establish general model reliability. The integrated smoke test does not supersede the failed standalone benchmark.

## Boundaries

Valid citations do not guarantee factual correctness or complete answers. Semantic relevance, general model compatibility and multilingual quality remain unvalidated. NexusAI is not a foundation model, a general-purpose agent runtime or a certified compliance solution.

Use synthetic or explicitly authorized data only. Keep the experimental inference server on loopback.

## Feedback

Reproducible failures are particularly useful: incorrect evidence selection, invalid citations or unexpected execution authorization. Include the input, expected behavior, observed behavior and version when reporting an issue. Do not include confidential data.

See [SECURITY.md](SECURITY.md) for security reporting.

## License

Apache-2.0. Model weights are obtained separately from their upstream provider.

Experimental release: [v0.1.0-rc.1](https://github.com/Allen1980/nexusai-governance/releases/tag/v0.1.0-rc.1). Not certified for regulated production use.
