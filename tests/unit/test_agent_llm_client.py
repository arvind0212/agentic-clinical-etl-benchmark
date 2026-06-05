from __future__ import annotations

from src.agent.llm_client import create_client, resolve_model_deployment


def test_resolve_model_deployment_prefers_explicit_argument(monkeypatch) -> None:
    monkeypatch.setenv("AZURE_FOUNDRY_DEPLOYMENT", "kimi-k2.6")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4")

    assert resolve_model_deployment("deepseek-r1") == "deepseek-r1"


def test_resolve_model_deployment_prefers_foundry_env_alias(monkeypatch) -> None:
    monkeypatch.setenv("AZURE_FOUNDRY_DEPLOYMENT", "kimi-k2.6")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4")

    assert resolve_model_deployment(None) == "kimi-k2.6"


def test_resolve_model_deployment_falls_back_to_openai_env(monkeypatch) -> None:
    monkeypatch.delenv("AZURE_FOUNDRY_DEPLOYMENT", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4")

    assert resolve_model_deployment(None) == "gpt-5.4"


def test_create_client_accepts_foundry_env_aliases(monkeypatch) -> None:
    captured: dict[str, str] = {}

    class DummyAzureOpenAI:
        def __init__(self, *, azure_endpoint: str, api_key: str, api_version: str) -> None:
            captured["azure_endpoint"] = azure_endpoint
            captured["api_key"] = api_key
            captured["api_version"] = api_version

    monkeypatch.setattr("openai.AzureOpenAI", DummyAzureOpenAI)
    monkeypatch.setenv("AZURE_FOUNDRY_ENDPOINT", "https://example.services.ai.azure.com/openai/")
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_FOUNDRY_API_VERSION", "2025-04-01-preview")
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)

    create_client()

    assert captured == {
        "azure_endpoint": "https://example.services.ai.azure.com",
        "api_key": "test-key",
        "api_version": "2025-04-01-preview",
    }
