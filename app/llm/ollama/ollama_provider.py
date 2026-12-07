"""Local Ollama provider implementation."""

import math
from typing import Any

import httpx

from app.core.config import get_settings
from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMConnectionError,
    LLMGenerationError,
    LLMResponse,
    LLMTimeoutError,
)

# Ollama "options" sent with every request. Temperature 0 reduces variation
# between runs but does not guarantee identical output for the same prompt.
# Other model parameters keep Ollama's defaults.
GENERATION_OPTIONS: dict[str, Any] = {"temperature": 0}


class OllamaProvider(BaseLLMProvider):
    """Generate text using an Ollama server through its chat API."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        configured_base_url = settings.ollama_base_url if base_url is None else base_url
        configured_model = settings.ollama_model_name if model is None else model
        if timeout is None:
            timeout = settings.ollama_timeout_seconds

        if not isinstance(configured_base_url, str) or not configured_base_url.strip():
            raise LLMConfigurationError("Ollama base URL must be a non-empty string")

        normalized_base_url = configured_base_url.strip().rstrip("/")
        if not normalized_base_url.startswith(("http://", "https://")):
            raise LLMConfigurationError("Ollama base URL must use HTTP or HTTPS")

        if not isinstance(configured_model, str) or not configured_model.strip():
            raise LLMConfigurationError("Ollama model name must be a non-empty string")

        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise LLMConfigurationError("Ollama timeout must be numeric")
        if timeout <= 0 or not math.isfinite(float(timeout)):
            raise LLMConfigurationError("Ollama timeout must be positive and finite")

        if http_client is not None and not isinstance(http_client, httpx.Client):
            raise LLMConfigurationError("http_client must be an httpx.Client instance")

        self.base_url = normalized_base_url
        self.model = configured_model.strip()
        self.timeout = float(timeout)
        self._http_client = http_client
        self._owns_http_client = http_client is None

    @property
    def endpoint(self) -> str:
        """Return the Ollama chat endpoint."""

        return f"{self.base_url}/api/chat"

    def close(self) -> None:
        """Close provider-owned resources. Injected HTTP clients remain caller-owned."""

        return None

    def _generate(
        self,
        prompt: str,
        system_prompt: str | None,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": dict(GENERATION_OPTIONS),
        }

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout)

        try:
            response = client.post(
                self.endpoint,
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Ollama request timed out") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError("Unable to connect to Ollama") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMGenerationError("Ollama returned an HTTP error") from exc
        except httpx.HTTPError as exc:
            raise LLMGenerationError("Ollama HTTP request failed") from exc
        finally:
            if owns_client:
                client.close()

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMGenerationError("Ollama returned an HTTP error") from exc

        try:
            response_data = response.json()
        except Exception as exc:
            raise LLMGenerationError("Ollama returned invalid JSON") from exc

        if not isinstance(response_data, dict):
            raise LLMGenerationError("Ollama response must be a JSON object")

        message = response_data.get("message")
        if not isinstance(message, dict):
            raise LLMGenerationError("Ollama response is missing message data")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMGenerationError("Ollama response contains empty or invalid content")

        return LLMResponse(
            content=content,
            provider="ollama",
            model=self.model,
        )
