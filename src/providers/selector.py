"""Local-only provider selection for the Agentic Assurance workflow.

Provider selection is intentionally configuration-limited. It does not read
environment files, does not read credentials, does not read API keys, does not
read tokens, and does not read external provider state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.providers.bedrock_provider_stub import BedrockProviderStub
from src.providers.bedrock_converse_offline import BedrockConverseOfflineProvider
from src.providers.mock_provider import MockProvider
from src.providers.openai_provider_stub import OpenAIProviderStub

DEFAULT_PROVIDER_CONFIG = {
    "provider": "mock_provider",
    "mode": "local_only",
    "external_api_calls_allowed": False,
    "cloud_resources_allowed": False,
    "credential_required": False,
}

ALLOWED_PROVIDERS = {
    "bedrock_converse_offline": BedrockConverseOfflineProvider,
    "mock_provider": MockProvider,
    "openai_provider_stub": OpenAIProviderStub,
    "bedrock_provider_stub": BedrockProviderStub,
}


def validate_provider_config(config: dict[str, Any]) -> list[str]:
    """Return validation findings for a local provider selection config."""
    findings: list[str] = []

    provider = config.get("provider")
    if provider not in ALLOWED_PROVIDERS:
        allowed = ", ".join(sorted(ALLOWED_PROVIDERS))
        findings.append(f"provider must be one of: {allowed}")

    if config.get("mode") != "local_only":
        findings.append("mode must be local_only")

    if config.get("external_api_calls_allowed") is not False:
        findings.append("external_api_calls_allowed must be false")

    if config.get("cloud_resources_allowed") is not False:
        findings.append("cloud_resources_allowed must be false")

    if config.get("credential_required") is not False:
        findings.append("credential_required must be false")

    return findings


def load_provider_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate a local provider config.

    If no path is provided, return the built-in safe default. This preserves
    local mock behavior without requiring a config file.
    """
    if config_path is None:
        config = dict(DEFAULT_PROVIDER_CONFIG)
        config["_config_source"] = "built_in_default"
        return config

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)

    if not isinstance(loaded, dict):
        raise ValueError("Provider config must be a JSON object.")

    findings = validate_provider_config(loaded)
    if findings:
        formatted = "\n".join(f"- {finding}" for finding in findings)
        raise ValueError(f"Provider config failed validation:\n{formatted}")

    config = dict(loaded)
    config["_config_source"] = str(config_path)
    return config


def select_provider(config: dict[str, Any]):
    """Return a provider adapter instance for a validated config."""
    findings = validate_provider_config(config)
    if findings:
        formatted = "\n".join(f"- {finding}" for finding in findings)
        raise ValueError(f"Provider config failed validation:\n{formatted}")

    provider_name = str(config["provider"])
    provider_class = ALLOWED_PROVIDERS[provider_name]
    return provider_class()


def provider_selection_evidence(config: dict[str, Any]) -> dict[str, Any]:
    """Return public audit evidence for provider selection."""
    return {
        "provider": config["provider"],
        "mode": config["mode"],
        "external_api_calls_allowed": config["external_api_calls_allowed"],
        "cloud_resources_allowed": config["cloud_resources_allowed"],
        "credential_required": config["credential_required"],
        "config_source": config.get("_config_source", "unknown"),
    }
