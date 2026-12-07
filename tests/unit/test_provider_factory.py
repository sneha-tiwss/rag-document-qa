"""Unit tests for the LLM provider factory."""

from unittest.mock import patch

import pytest

from app.core.config import get_settings
from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
)
from app.llm.provider_factory import create_llm_provider


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_default_configuration_selects_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    get_settings.cache_clear()

    with patch("app.llm.provider_factory.OllamaProvider") as constructor:
        provider = constructor.return_value
        provider.generate.return_value = None
        result = create_llm_provider()

    assert result is provider
    constructor.assert_called_once_with()


def test_default_configuration_selects_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()

    with patch("app.llm.provider_factory.GeminiProvider") as constructor:
        provider = constructor.return_value
        result = create_llm_provider()

    assert result is provider
    constructor.assert_called_once_with()


def test_explicit_ollama_overrides_gemini_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()

    with patch("app.llm.provider_factory.OllamaProvider") as ollama_constructor:
        with patch("app.llm.provider_factory.GeminiProvider") as gemini_constructor:
            result = create_llm_provider("ollama")

    assert result is ollama_constructor.return_value
    ollama_constructor.assert_called_once_with()
    gemini_constructor.assert_not_called()


def test_explicit_gemini_overrides_ollama_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()

    with patch("app.llm.provider_factory.OllamaProvider") as ollama_constructor:
        with patch("app.llm.provider_factory.GeminiProvider") as gemini_constructor:
            result = create_llm_provider("gemini")

    assert result is gemini_constructor.return_value
    gemini_constructor.assert_called_once_with()
    ollama_constructor.assert_not_called()


@pytest.mark.parametrize("provider_name", ["unknown", "openai", "", "   "])
def test_unsupported_provider_names_are_rejected(provider_name: str) -> None:
    with pytest.raises(LLMConfigurationError):
        create_llm_provider(provider_name)


def test_non_string_provider_name_is_rejected() -> None:
    with pytest.raises(LLMConfigurationError, match="string"):
        create_llm_provider(123)  # type: ignore[arg-type]


def test_factory_returns_base_llm_provider_subclass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    get_settings.cache_clear()

    with patch("app.llm.provider_factory.OllamaProvider") as constructor:
        constructor.return_value = MockBaseProvider()
        result = create_llm_provider()

    assert isinstance(result, BaseLLMProvider)


class MockBaseProvider(BaseLLMProvider):
    def _generate(self, prompt: str, system_prompt: str | None):
        from app.llm.base.base_provider import LLMResponse

        return LLMResponse(content="mock", provider="mock", model="mock")


def test_factory_built_ollama_provider_uses_the_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)
    get_settings.cache_clear()
    assert create_llm_provider().timeout == 120.0

    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "200")
    get_settings.cache_clear()
    assert create_llm_provider().timeout == 200.0
