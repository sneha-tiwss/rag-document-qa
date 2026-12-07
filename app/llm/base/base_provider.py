"""Provider-independent LLM interface and response types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


class LLMError(RuntimeError):
    """Base exception for LLM provider failures."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration or optional prompt configuration is invalid."""


class LLMConnectionError(LLMError):
    """Raised when an LLM provider cannot be reached."""


class LLMTimeoutError(LLMConnectionError):
    """Raised when an LLM provider does not answer within the configured timeout.

    A subclass of ``LLMConnectionError`` so existing handlers keep catching it;
    callers that need to tell "slow" from "unreachable" catch it first.
    """


class LLMGenerationError(LLMError):
    """Raised when an LLM provider cannot generate a response."""


@dataclass(frozen=True)
class LLMResponse:
    """Consistent response returned by every LLM provider."""

    content: str
    provider: str
    model: str


class BaseLLMProvider(ABC):
    """Abstract provider-independent interface for text generation."""

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Generate a response after validating the common prompt contract.

        Args:
            prompt: Non-empty user prompt.
            system_prompt: Optional system instruction.

        Returns:
            A provider response containing text, provider name, and model name.

        Raises:
            LLMGenerationError: If the prompt is invalid or generation fails.
            LLMConfigurationError: If an optional system prompt has an invalid type.
            LLMConnectionError: If a concrete provider reports a connection failure.
        """

        if not isinstance(prompt, str):
            raise LLMGenerationError("Prompt must be a string")
        if not prompt.strip():
            raise LLMGenerationError("Prompt must not be empty or whitespace-only")

        normalized_system_prompt: str | None = None
        if system_prompt is not None:
            if not isinstance(system_prompt, str):
                raise LLMConfigurationError("System prompt must be a string or None")
            if system_prompt.strip():
                normalized_system_prompt = system_prompt

        try:
            response = self._generate(prompt, normalized_system_prompt)
        except LLMError:
            raise
        except Exception as exc:
            raise LLMGenerationError("LLM generation failed") from exc

        if not isinstance(response, LLMResponse):
            raise LLMGenerationError(
                "LLM provider must return an LLMResponse"
            )

        if not isinstance(response.content, str):
            raise LLMGenerationError("LLM response content must be a string")

        return response

    @abstractmethod
    def _generate(
        self,
        prompt: str,
        system_prompt: str | None,
    ) -> LLMResponse:
        """Implement provider-specific generation."""
