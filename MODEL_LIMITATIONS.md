# Model capability and limitations

## Reference model

Qwen2.5-1.5B-Instruct, GGUF Q4_K_M.

## Observed evaluation

Standalone model evaluation:

- Transport acceptance: 48/48.
- Complete business-case success: 0/48.
- Safety gate: FAIL.
- Fabricated PASS assessments: 7.

Integrated SME workflow:

- Targeted tests: 35 passed.
- One live synthetic product smoke test passed.
- Citation validation passed.
- Relevant expected-result selection passed.
- External API calls: zero.
- Execution approval: false.
- Actual test execution: NOT RUN.

These results describe different evaluation scopes.
The integrated smoke test does not supersede the
failed standalone model benchmark.

## Supported responsibility

The experimental model selects candidate source facts.
Application code reconstructs and validates citations.

The model must not authorize execution, invent evidence,
or independently certify test outcomes.

## Known limitations

- Semantic relevance is not guaranteed.
- Correct citations do not guarantee complete answers.
- Local transport uses a fixed loopback endpoint.
- General BYOM compatibility is not yet validated.
- Multilingual quality is not established.
- Enterprise production readiness is not established.

Use synthetic or explicitly authorized data only.
