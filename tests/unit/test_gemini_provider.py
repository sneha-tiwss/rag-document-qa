"""Unit tests for the Gemini HTTPX provider."""

from unittest.mock import Mock, patch

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import get_settings
from app.llm.base.base_provider import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMGenerationError,
)
from app.llm.gemini.gemini_provider import GeminiProvider


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_response(payload: dict | None = None, status_error: Exception | None = None):
    response = Mock(spec=httpx.Response)
    response.json.return_value = payload
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    return response


def test_provider_construction_uses_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL_NAME", "gemini-test")
    get_settings.cache_clear()

    provider = GeminiProvider()

    assert provider.model == "gemini-test"
    assert provider.endpoint == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-test:generateContent"
    )


def test_missing_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_settings.cache_clear()

    with pytest.raises(LLMConfigurationError, match="missing"):
        GeminiProvider()


def test_empty_api_key_is_rejected() -> None:
    with pytest.raises(LLMConfigurationError, match="missing"):
        GeminiProvider(api_key="")


def test_secret_api_key_is_accepted() -> None:
    provider = GeminiProvider(api_key=SecretStr("secret-key"), model="gemini-test")

    assert isinstance(provider._api_key, SecretStr)
    assert provider._api_key.get_secret_value() == "secret-key"
    assert not hasattr(provider, "api_key")
    assert "secret-key" not in repr(provider)


def test_model_configuration_rejects_empty_model() -> None:
    with pytest.raises(LLMConfigurationError, match="model"):
        GeminiProvider(api_key="secret-key", model="")


def test_timeout_configuration_is_validated() -> None:
    with pytest.raises(LLMConfigurationError):
        GeminiProvider(api_key="secret-key", timeout=0)
    with pytest.raises(LLMConfigurationError):
        GeminiProvider(api_key="secret-key", timeout=True)


def test_correct_endpoint_header_payload_and_successful_response() -> None:
    client = Mock(spec=httpx.Client)
    response = make_response({
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Generated "}, {"text": "answer"}],
                }
            }
        ]
    })
    client.post.return_value = response

    provider = GeminiProvider(
        api_key="secret-key",
        model="gemini-test",
        timeout=12,
        http_client=client,
    )
    result = provider.generate("Explain RAG", system_prompt="Be concise")

    client.post.assert_called_once()
    call = client.post.call_args
    assert call.args[0] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-test:generateContent"
    )
    assert call.kwargs["headers"] == {"x-goog-api-key": "secret-key"}
    assert "?" not in call.args[0]
    assert "secret-key" not in call.args[0]
    assert call.kwargs["json"] == {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": "Explain RAG"}],
            }
        ],
        "systemInstruction": {
            "parts": [{"text": "Be concise"}],
        },
    }
    assert call.kwargs["timeout"] == 12.0
    assert result.content == "Generated answer"
    assert result.provider == "gemini"
    assert result.model == "gemini-test"


def test_optional_system_prompt_is_omitted_when_empty() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({
        "candidates": [{"content": {"parts": [{"text": "Answer"}]}}]
    })

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)
    provider.generate("Question", system_prompt="  \n")

    payload = client.post.call_args.kwargs["json"]
    assert "systemInstruction" not in payload


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"candidates": []},
        {"candidates": [None]},
        {"candidates": [{}]},
        {"candidates": [{"content": None}]},
        {"candidates": [{"content": {"parts": None}}]},
        {"candidates": [{"content": {"parts": []}}]},
        {"candidates": [{"content": {"parts": [{"text": ""}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "  "}]}}]},
        {"candidates": [{"content": {"parts": [{"text": 123}]}}]},
    ),
)
def test_empty_missing_and_malformed_responses(payload: dict) -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response(payload)

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError):
        provider.generate("Question")


def test_blocked_response_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({
        "promptFeedback": {"blockReason": "SAFETY"}
    })

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="blocked"):
        provider.generate("Question")


def test_blocked_candidate_finish_reason_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({
        "candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "bad"}]}}]
    })

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="blocked"):
        provider.generate("Question")


def test_non_object_json_response_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response([{"candidates": []}])

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="JSON object"):
        provider.generate("Question")


def test_invalid_json_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    response = make_response()
    response.json.side_effect = httpx.DecodingError("bad json")
    client.post.return_value = response

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="invalid JSON") as caught:
        provider.generate("Question")

    assert isinstance(caught.value.__cause__, httpx.DecodingError)


def test_connection_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com")
    original = httpx.ConnectError("connection refused", request=request)
    client.post.side_effect = original

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMConnectionError, match="Unable to connect") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_timeout_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com")
    original = httpx.ReadTimeout("timed out", request=request)
    client.post.side_effect = original

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMConnectionError, match="timed out") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original

@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 429])
def test_http_error_responses_are_generation_errors(status_code: int) -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com")
    http_response = httpx.Response(status_code, request=request)
    original = httpx.HTTPStatusError("http error", request=request, response=http_response)
    client.post.return_value = make_response(status_error=original)

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="HTTP error") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_http_post_status_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com")
    http_response = httpx.Response(429, request=request)
    original = httpx.HTTPStatusError("429", request=request, response=http_response)
    client.post.side_effect = original

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="HTTP error") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_other_http_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com")
    original = httpx.RequestError("transport error", request=request)
    client.post.side_effect = original

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError, match="HTTP request failed") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_internal_http_client_is_closed_after_success() -> None:
    mock_client = Mock(spec=httpx.Client)
    mock_client.post.return_value = make_response({
        "candidates": [{"content": {"parts": [{"text": "Answer"}]}}]
    })

    with patch("app.llm.gemini.gemini_provider.httpx.Client", return_value=mock_client):
        provider = GeminiProvider(api_key="secret-key", model="gemini-test")
        result = provider.generate("Question")

    mock_client.close.assert_called_once_with()
    assert result.content == "Answer"


def test_internal_http_client_is_closed_after_error() -> None:
    mock_client = Mock(spec=httpx.Client)
    mock_client.post.side_effect = httpx.ConnectError(
        "connection refused",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com"),
    )

    with patch("app.llm.gemini.gemini_provider.httpx.Client", return_value=mock_client):
        provider = GeminiProvider(api_key="secret-key", model="gemini-test")
        with pytest.raises(LLMConnectionError):
            provider.generate("Question")

    mock_client.close.assert_called_once_with()


def test_injected_http_client_is_not_closed_by_provider() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({
        "candidates": [{"content": {"parts": [{"text": "Answer"}]}}]
    })

    provider = GeminiProvider(api_key="secret-key", model="gemini-test", http_client=client)
    provider.generate("Question")
    provider.close()

    client.close.assert_not_called()


def test_api_key_not_present_in_exception_messages() -> None:
    client = Mock(spec=httpx.Client)
    original = httpx.RequestError(
        "transport failure",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com"),
    )
    client.post.side_effect = original

    provider = GeminiProvider(api_key="super-secret-key", model="gemini-test", http_client=client)

    with pytest.raises(LLMGenerationError) as caught:
        provider.generate("Question")

    assert "super-secret-key" not in str(caught.value)
    assert "super-secret-key" not in repr(provider)
