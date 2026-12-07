"""Unit tests for the Ollama LLM provider."""

from unittest.mock import Mock, patch

import httpx
import pytest

from app.core.config import get_settings
from app.llm.base.base_provider import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMGenerationError,
    LLMTimeoutError,
)
from app.llm.ollama.ollama_provider import GENERATION_OPTIONS, OllamaProvider


def make_response(payload: dict | None = None, status_error: Exception | None = None):
    response = Mock(spec=httpx.Response)
    response.json.return_value = payload
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    return response


def test_provider_uses_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.internal:11434/")
    monkeypatch.setenv("OLLAMA_MODEL_NAME", "qwen-test")

    provider = OllamaProvider()

    assert provider.base_url == "http://ollama.internal:11434"
    assert provider.model == "qwen-test"
    assert provider.endpoint == "http://ollama.internal:11434/api/chat"

    get_settings.cache_clear()


def test_timeout_defaults_to_the_configured_120_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)
    get_settings.cache_clear()
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({"message": {"content": "ok"}})

    provider = OllamaProvider(base_url="http://localhost:11434", model="m", http_client=client)
    provider.generate("Question")

    assert provider.timeout == 120.0
    assert client.post.call_args.kwargs["timeout"] == 120.0
    get_settings.cache_clear()


def test_timeout_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "75")
    get_settings.cache_clear()

    assert OllamaProvider().timeout == 75.0
    assert OllamaProvider(timeout=5).timeout == 5.0  # an explicit argument still wins
    get_settings.cache_clear()


def test_internal_http_client_uses_the_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "90")
    get_settings.cache_clear()
    with patch("app.llm.ollama.ollama_provider.httpx.Client") as client_class:
        client_class.return_value.post.return_value = make_response({"message": {"content": "ok"}})
        OllamaProvider(base_url="http://localhost:11434", model="m").generate("Question")

    client_class.assert_called_once_with(timeout=90.0)
    assert client_class.return_value.post.call_args.kwargs["timeout"] == 90.0
    get_settings.cache_clear()


def test_requests_use_temperature_zero_and_no_other_options() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({"message": {"content": "ok"}})
    provider = OllamaProvider(base_url="http://localhost:11434", model="m", http_client=client)

    provider.generate("First")
    provider.generate("Second", system_prompt="System")

    for call in client.post.call_args_list:
        assert call.kwargs["json"]["options"] == {"temperature": 0}
    first, second = (call.kwargs["json"]["options"] for call in client.post.call_args_list)
    assert first is not second and first is not GENERATION_OPTIONS  # a fresh copy per request
    assert GENERATION_OPTIONS == {"temperature": 0}


def test_configuration_rejects_invalid_values() -> None:
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(base_url="")
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(base_url="ollama.local:11434")
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(model="")
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(timeout=0)
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(timeout=True)
    with pytest.raises(LLMConfigurationError):
        OllamaProvider(http_client=object())  # type: ignore[arg-type]


def test_correct_endpoint_payload_and_successful_response() -> None:
    client = Mock(spec=httpx.Client)
    response = make_response({"message": {"content": "Generated answer"}})
    client.post.return_value = response

    provider = OllamaProvider(
        base_url="http://localhost:11434/",
        model="llama-test",
        timeout=12,
        http_client=client,
    )
    result = provider.generate("Explain RAG", system_prompt="Be concise")

    client.post.assert_called_once_with(
        "http://localhost:11434/api/chat",
        json={
            "model": "llama-test",
            "messages": [
                {"role": "system", "content": "Be concise"},
                {"role": "user", "content": "Explain RAG"},
            ],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=12.0,
    )
    assert result.content == "Generated answer"
    assert result.provider == "ollama"
    assert result.model == "llama-test"


def test_system_prompt_is_omitted_when_empty() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({"message": {"content": "Answer"}})

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)
    provider.generate("Question", system_prompt="  \n ")

    payload = client.post.call_args.kwargs["json"]
    assert payload["messages"] == [{"role": "user", "content": "Question"}]


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"message": None},
        {"message": {}},
        {"message": {"content": ""}},
        {"message": {"content": "  "}},
        {"message": {"content": 123}},
    ),
)
def test_empty_or_malformed_response_content(payload: dict) -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response(payload)

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMGenerationError):
        provider.generate("Question")


def test_non_object_json_response_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response([{"message": {"content": "bad"}}])

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMGenerationError, match="JSON object"):
        provider.generate("Question")


def test_invalid_json_is_rejected() -> None:
    client = Mock(spec=httpx.Client)
    response = make_response()
    response.json.side_effect = httpx.DecodingError("bad json")
    client.post.return_value = response

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMGenerationError, match="invalid JSON") as caught:
        provider.generate("Question")

    assert isinstance(caught.value.__cause__, httpx.DecodingError)


def test_connection_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    original = httpx.ConnectError("connection refused", request=request)
    client.post.side_effect = original

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMConnectionError, match="Unable to connect") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original
    assert not isinstance(caught.value, LLMTimeoutError)  # unreachable, not slow


def test_timeout_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    original = httpx.ReadTimeout("timed out", request=request)
    client.post.side_effect = original

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMTimeoutError, match="timed out") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original
    assert isinstance(caught.value, LLMConnectionError)  # existing handlers still catch it


def test_http_status_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    http_response = httpx.Response(500, request=request)
    original = httpx.HTTPStatusError("server error", request=request, response=http_response)
    client.post.return_value = make_response(status_error=original)

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMGenerationError, match="HTTP error") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_other_http_error_is_preserved() -> None:
    client = Mock(spec=httpx.Client)
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    original = httpx.RequestError("transport error", request=request)
    client.post.side_effect = original

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)

    with pytest.raises(LLMGenerationError, match="HTTP request failed") as caught:
        provider.generate("Question")

    assert caught.value.__cause__ is original


def test_internal_http_client_is_closed_after_success() -> None:
    mock_client = Mock(spec=httpx.Client)
    mock_client.post.return_value = make_response({"message": {"content": "Answer"}})

    with patch("app.llm.ollama.ollama_provider.httpx.Client", return_value=mock_client):
        provider = OllamaProvider(base_url="http://localhost:11434", model="test")
        result = provider.generate("Question")

    mock_client.close.assert_called_once_with()
    assert result.content == "Answer"


def test_internal_http_client_is_closed_after_error() -> None:
    mock_client = Mock(spec=httpx.Client)
    mock_client.post.side_effect = httpx.ConnectError(
        "connection refused",
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("app.llm.ollama.ollama_provider.httpx.Client", return_value=mock_client):
        provider = OllamaProvider(base_url="http://localhost:11434", model="test")
        with pytest.raises(LLMConnectionError):
            provider.generate("Question")

    mock_client.close.assert_called_once_with()


def test_injected_http_client_is_not_closed_by_provider() -> None:
    client = Mock(spec=httpx.Client)
    client.post.return_value = make_response({"message": {"content": "Answer"}})

    provider = OllamaProvider(base_url="http://localhost:11434", model="test", http_client=client)
    provider.generate("Question")
    provider.close()

    client.close.assert_not_called()
