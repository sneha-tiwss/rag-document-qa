"""Unit tests for the provider-independent LLM interface."""

import pytest

from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMGenerationError,
    LLMResponse,
)


class FakeLLMProvider(BaseLLMProvider):
    """Concrete in-memory provider used only by unit tests."""

    def __init__(self) -> None:
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def _generate(
        self,
        prompt: str,
        system_prompt: str | None,
    ) -> LLMResponse:
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        content = f"Response to: {prompt}"
        if system_prompt:
            content = f"[{system_prompt}] {content}"
        return LLMResponse(
            content=content,
            provider="fake",
            model="fake-model",
        )


def test_concrete_provider_can_inherit_and_generate() -> None:
    provider = FakeLLMProvider()

    response = provider.generate("Hello")

    assert isinstance(response, LLMResponse)
    assert response.content == "Response to: Hello"
    assert response.provider == "fake"
    assert response.model == "fake-model"


def test_abstract_base_class_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BaseLLMProvider()  # type: ignore[abstract]


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t"])
def test_empty_or_whitespace_prompts_are_rejected(prompt: str) -> None:
    with pytest.raises(LLMGenerationError, match="Prompt"):
        FakeLLMProvider().generate(prompt)


def test_non_string_prompt_is_rejected() -> None:
    with pytest.raises(LLMGenerationError, match="string"):
        FakeLLMProvider().generate(123)  # type: ignore[arg-type]


def test_optional_system_prompt_is_handled() -> None:
    provider = FakeLLMProvider()

    response = provider.generate("Question", system_prompt="Be concise")

    assert provider.last_prompt == "Question"
    assert provider.last_system_prompt == "Be concise"
    assert response.content == "[Be concise] Response to: Question"


def test_whitespace_system_prompt_is_normalized_to_none() -> None:
    provider = FakeLLMProvider()

    provider.generate("Question", system_prompt="  \n  ")

    assert provider.last_system_prompt is None


def test_non_string_system_prompt_is_rejected() -> None:
    with pytest.raises(LLMConfigurationError, match="System prompt"):
        FakeLLMProvider().generate("Question", system_prompt=123)  # type: ignore[arg-type]


def test_llm_response_fields_are_preserved() -> None:
    response = LLMResponse(
        content="Generated answer",
        provider="fake",
        model="test-model",
    )

    assert response.content == "Generated answer"
    assert response.provider == "fake"
    assert response.model == "test-model"


def test_provider_must_return_llm_response() -> None:
    class InvalidProvider(BaseLLMProvider):
        def _generate(self, prompt: str, system_prompt: str | None) -> object:
            return {"content": "wrong response type"}

    with pytest.raises(LLMGenerationError, match="LLMResponse"):
        InvalidProvider().generate("Question")


def test_unexpected_generation_exception_is_wrapped() -> None:
    class FailingProvider(BaseLLMProvider):
        def _generate(self, prompt: str, system_prompt: str | None) -> LLMResponse:
            raise RuntimeError("unexpected failure")

    with pytest.raises(LLMGenerationError, match="generation failed") as caught:
        FailingProvider().generate("Question")

    assert isinstance(caught.value.__cause__, RuntimeError)


def test_llm_exception_hierarchy() -> None:
    assert issubclass(LLMConfigurationError, LLMError)
    assert issubclass(LLMConnectionError, LLMError)
    assert issubclass(LLMGenerationError, LLMError)


def test_specific_llm_errors_are_preserved() -> None:
    class ConnectionProvider(BaseLLMProvider):
        def _generate(self, prompt: str, system_prompt: str | None) -> LLMResponse:
            raise LLMConnectionError("provider unavailable")

    with pytest.raises(LLMConnectionError, match="provider unavailable"):
        ConnectionProvider().generate("Question")
