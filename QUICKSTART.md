# NexusAI Quick Start

## Release candidate: v0.1.0

NexusAI is a governance-first AI assurance framework.
It uses independent evidence validation and human review
rather than trusting model-generated execution decisions.

## Requirements

- Python 3.12 reference environment
- Git
- Dependencies listed in requirements.txt

Create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Run the synthetic offline workflow:

```bash
python -m src.sme_workflow \
  --cases fixtures/browser_requests/*.json \
  --query "Explain P2-CASE-002 expected result" \
  --limit 1 \
  --output evidence.json
```

## Experimental local inference

Reference backend:

- Qwen2.5-1.5B-Instruct-GGUF
- Q4_K_M quantization
- llama.cpp b4514
- Loopback endpoint: 127.0.0.1:8080
- Model alias: nexus-open-smoke

Model weights are not bundled.

Model source:
https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF

Runtime source:
https://github.com/ggml-org/llama.cpp

With a compatible runtime and model installed:

```bash
llama-server \
  --model /path/to/model.gguf \
  --alias nexus-open-smoke \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 4096 \
  --threads 2 \
  --parallel 1 \
  --n-gpu-layers 0 \
  --no-context-shift
```

Check readiness:

```bash
curl --noproxy '*' http://127.0.0.1:8080/health
```

In another terminal, run the same synthetic workflow
with the additional --local-llm flag.

Local inference is opt-in and experimental.
Do not expose the runtime to external networks.

## Verification

Install development dependencies before testing:

    python -m pip install -r requirements-dev.txt

```bash
python -m pytest -q
```

The example uses synthetic fixtures only.
No production system interaction is authorized.
Clean-environment installation remains to be verified.
