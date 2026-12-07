"""Google Gemini provider implementation using the HTTPX REST API."""

import math
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.config import get_settings
from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMConnectionError,
    LLMGenerationError,
    LLMResponse,
)


class GeminiProvider(BaseLLMProvider):
    """Generate text using Google's Gemini Developer API."""

    def __init__(
        self,
        api_key: str | SecretStr | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()

        configured_key = settings.gemini_api_key if api_key is None else api_key
        configured_model = settings.gemini_model_name if model is None else model

        if isinstance(configured_key, SecretStr):
            try:
                key_value = configured_key.get_secret_value()
            except Exception:
                raise LLMConfigurationError("Gemini API key is invalid")
        elif isinstance(configured_key, str):
            key_value = configured_key
        else:
            key_value = ""

        if not key_value or not isinstance(key_value, str) or not key_value.strip():
            raise LLMConfigurationError("Gemini API key is missing or empty")

        protected_api_key = SecretStr(key_value.strip())

        if not isinstance(configured_model, str) or not configured_model.strip():
            raise LLMConfigurationError("Gemini model name must be a non-empty string")

        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise LLMConfigurationError("Gemini timeout must be numeric")
        if timeout <= 0 or not math.isfinite(float(timeout)):
            raise LLMConfigurationError("Gemini timeout must be positive and finite")

        if http_client is not None:
            try:
                is_httpx_client = isinstance(http_client, httpx.Client)
            except Exception:
                is_httpx_client = False
            if not is_httpx_client:
                raise LLMConfigurationError("http_client must be an httpx.Client instance")

        self._api_key = protected_api_key
        self.model = configured_model.strip()
        self.timeout = float(timeout)
        self._http_client = http_client

    def __repr__(self) -> str:
        """Return a representation that never includes the API key."""

        return f"GeminiProvider(model={self.model!r}, timeout={self.timeout!r})"

    @property
    def endpoint(self) -> str:
        """Return the Gemini generateContent REST endpoint."""

        return (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    def close(self) -> None:
        """Close only provider-owned HTTP resources, if future persistent resources are added."""

    def _generate(
        self,
        prompt: str,
        system_prompt: str | None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ]
        }

        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}],
            }

        headers = {"x-goog-api-key": self._api_key.get_secret_value()}
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout)

        try:
            response = client.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMConnectionError("Gemini request timed out") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError("Unable to connect to Gemini") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMGenerationError("Gemini returned an HTTP error") from exc
        except httpx.HTTPError as exc:
            raise LLMGenerationError("Gemini HTTP request failed") from exc
        finally:
            if owns_client:
                client.close()

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMGenerationError("Gemini returned an HTTP error") from exc

        try:
            response_data = response.json()
        except Exception as exc:
            raise LLMGenerationError("Gemini returned invalid JSON") from exc

        if not isinstance(response_data, dict):
            raise LLMGenerationError("Gemini response must be a JSON object")

        prompt_feedback = response_data.get("promptFeedback")
        if isinstance(prompt_feedback, dict):
            block_reason = prompt_feedback.get("blockReason")
            if block_reason:
                raise LLMGenerationError("Gemini response was blocked")

        candidates = response_data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMGenerationError("Gemini response has no usable candidates")

        first_candidate = candidates[0]
        if not isinstance(first_candidate, dict):
            raise LLMGenerationError("Gemini candidate is malformed")

        finish_reason = first_candidate.get("finishReason")
        if finish_reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"):
            raise LLMGenerationError("Gemini response was blocked")

        content = first_candidate.get("content")
        if not isinstance(content, dict):
            raise LLMGenerationError("Gemini candidate content is malformed")

        parts = content.get("parts")
        if not isinstance(parts, list):
            raise LLMGenerationError("Gemini candidate parts are malformed")

        text_parts: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                raise LLMGenerationError("Gemini candidate part is malformed")
            if "text" not in part:
                raise LLMGenerationError("Gemini candidate part is missing text")
            text = part["text"]
            if not isinstance(text, str):
                raise LLMGenerationError("Gemini generated text is malformed")
            if text:
                text_parts.append(text)

        generated_text = "".join(text_parts)
        if not generated_text.strip():
            raise LLMGenerationError("Gemini returned empty generated content")

        return LLMResponse(
            content=generated_text,
            provider="gemini",
            model=self.model,
        )
