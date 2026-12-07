"""Factory for constructing configured LLM providers."""

from app.core.config import get_settings
from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
)
from app.llm.gemini.gemini_provider import GeminiProvider
from app.llm.ollama.ollama_provider import OllamaProvider


def create_llm_provider(provider: str | None = None) -> BaseLLMProvider:
    """Create an Ollama or Gemini provider.

    Args:
        provider: Optional provider name. When omitted, the configured
            ``default_llm_provider`` setting is used.

    Returns:
        A provider implementation derived from ``BaseLLMProvider``.

    Raises:
        LLMConfigurationError: If the provider name is unsupported or Gemini
            configuration is missing.
    """

    if provider is None:
        provider_name = get_settings().default_llm_provider
    else:
        if not isinstance(provider, str):
            raise LLMConfigurationError("LLM provider name must be a string")
        provider_name = provider.strip().lower()

    if not provider_name:
        raise LLMConfigurationError("LLM provider name must not be empty")

    if provider_name == "ollama":
        return OllamaProvider()
    if provider_name == "gemini":
        return GeminiProvider()

    raise LLMConfigurationError(
        f"Unsupported LLM provider: {provider_name}"
    )
