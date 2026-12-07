"""Deterministic test doubles shared by the evaluation tests.

No real embedding model is loaded and no LLM is contacted.
"""

from __future__ import annotations

from collections.abc import Callable
import re
import zlib

import numpy as np

from app.llm.base.base_provider import BaseLLMProvider, LLMResponse


class HashingEmbeddingModel:
    """Bag-of-words vectors hashed with CRC32, so results are identical across runs."""

    dimension = 384

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        vectors = np.zeros((len(texts), self.dimension))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) > 2:
                    vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            vectors[row, 0] += 0.01
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class ScriptedLLM(BaseLLMProvider):
    """Returns ``reply(prompt, system_prompt)`` and records every call."""

    calls: list[tuple[str, str | None]] = []

    def __init__(self, reply: Callable[[str, str | None], str], provider: str = "fake", model: str = "fake-1"):
        self.reply = reply
        self.provider = provider
        self.model = model
        self.closed = False

    def _generate(self, prompt: str, system_prompt: str | None) -> LLMResponse:
        ScriptedLLM.calls.append((prompt, system_prompt))
        return LLMResponse(content=self.reply(prompt, system_prompt), provider=self.provider, model=self.model)

    def close(self) -> None:
        self.closed = True


def first_excerpt(prompt: str) -> str:
    """The text of the first ``<document_excerpt>`` in an answer prompt."""

    match = re.search(r'<document_excerpt index="1">\n(.*?)\n</document_excerpt>', prompt, re.DOTALL)
    return match.group(1) if match else ""
