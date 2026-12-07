"""CPU-based embedding generation for text chunks."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings, is_local_model_path
from app.services.document_processing.text_chunker import TextChunk


class EmbeddingServiceError(RuntimeError):
    """Base exception for embedding service failures."""


class InvalidEmbeddingInputError(ValueError):
    """Raised when embedding input or configuration is invalid."""


class EmbeddingModelLoadError(EmbeddingServiceError):
    """Raised when the configured embedding model cannot be loaded."""


class EmbeddingEncodingError(EmbeddingServiceError):
    """Raised when embedding generation fails or returns invalid output."""


@dataclass(frozen=True)
class EmbeddedChunk:
    """A text chunk associated with its generated embedding vector."""

    chunk: TextChunk
    vector: list[float]


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the configured embedding model, at its pinned revision, on CPU.

    For a Hugging Face model ID the revision is always passed explicitly, so
    the model is never resolved from the repository's mutable default branch.
    A local model folder is loaded as it is, with no revision, because
    Sentence Transformers ignores revisions for local folders.
    """

    settings = get_settings()
    model_name = settings.embedding_model_name
    revision = None if is_local_model_path(model_name) else settings.embedding_model_revision
    source = "from its local folder" if revision is None else f"at revision '{revision}'"
    try:
        return SentenceTransformer(model_name, device="cpu", revision=revision)
    except Exception as exc:
        raise EmbeddingModelLoadError(
            f"Failed to load embedding model '{model_name}' {source} on CPU"
        ) from exc


def clear_embedding_model_cache() -> None:
    """Clear the cached model, primarily for tests and model reconfiguration."""

    get_embedding_model.cache_clear()


class EmbeddingService:
    """Generate normalized CPU embeddings for TextChunk objects."""

    def __init__(self, batch_size: int = 32) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise InvalidEmbeddingInputError("batch_size must be an integer")
        if batch_size <= 0:
            raise InvalidEmbeddingInputError("batch_size must be positive")
        self.batch_size = batch_size

    def generate_embeddings(
        self,
        chunks: Iterable[TextChunk],
    ) -> list[EmbeddedChunk]:
        """Generate one embedding per chunk while preserving order and metadata."""

        if chunks is None:
            raise InvalidEmbeddingInputError("chunks must not be None")

        if isinstance(chunks, (str, bytes, TextChunk)):
            raise InvalidEmbeddingInputError(
                "chunks must be an iterable of TextChunk objects"
            )

        try:
            chunk_list = list(chunks)
        except TypeError as exc:
            raise InvalidEmbeddingInputError(
                "chunks must be an iterable of TextChunk objects"
            ) from exc

        if any(not isinstance(chunk, TextChunk) for chunk in chunk_list):
            raise InvalidEmbeddingInputError(
                "Every item must be a TextChunk object"
            )

        if not chunk_list:
            return []

        for chunk in chunk_list:
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise InvalidEmbeddingInputError(
                    "Every TextChunk must contain non-empty text"
                )

        texts = [chunk.text for chunk in chunk_list]
        array = self._encode_texts(texts, expected_count=len(chunk_list))

        vectors = array.tolist()
        return [
            EmbeddedChunk(chunk=chunk, vector=[float(value) for value in vector])
            for chunk, vector in zip(chunk_list, vectors)
        ]

    def _encode_texts(self, texts: list[str], expected_count: int) -> np.ndarray:
        """Encode text with batch settings and validate the returned array."""

        model = get_embedding_model()

        try:
            encoded = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingEncodingError("Failed to encode text chunks") from exc

        try:
            array = np.asarray(encoded)
        except Exception as exc:
            raise EmbeddingEncodingError("Embedding output is not array-like") from exc

        if array.ndim != 2:
            raise EmbeddingEncodingError(
                f"Embedding output must be a 2D array, got shape {array.shape}"
            )
        if array.shape[0] != expected_count:
            raise EmbeddingEncodingError(
                f"Embedding count mismatch: expected {expected_count}, got {array.shape[0]}"
            )

        dimensions = array.shape[1]
        if dimensions <= 0:
            raise EmbeddingEncodingError("Embedding vectors must have a positive dimension")

        if not np.issubdtype(array.dtype, np.number):
            raise EmbeddingEncodingError("Embedding vectors must contain numeric values")
        if np.iscomplexobj(array):
            raise EmbeddingEncodingError("Embedding vectors must contain real-valued numbers")
        if not np.all(np.isfinite(array)):
            raise EmbeddingEncodingError("Embedding vectors contain non-finite values")

        return array

    def generate_query_embedding(self, query: str) -> list[float]:
        """Generate a normalized CPU embedding for one retrieval query."""

        if not isinstance(query, str):
            raise InvalidEmbeddingInputError("query must be a string")
        if not query.strip():
            raise InvalidEmbeddingInputError("query must not be empty")

        array = self._encode_texts([query.strip()], expected_count=1)
        return [float(value) for value in array[0].tolist()]
