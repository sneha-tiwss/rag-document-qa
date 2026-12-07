"""Semantic retrieval over locally stored Qdrant document chunks."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from qdrant_client import models

from app.core.config import get_settings
from app.services.embeddings.embedding_service import EmbeddingService
from app.vector_store.qdrant_vector_store import QdrantVectorStore


class RetrievalError(RuntimeError):
    """Base exception for semantic retrieval failures."""


class InvalidRetrievalInputError(ValueError):
    """Raised when retrieval input or configuration is invalid."""


class RetrievalOperationError(RetrievalError):
    """Raised when Qdrant retrieval fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved Qdrant chunk and its similarity score."""

    text: str
    document_id: str
    chunk_index: int
    page_number: int
    similarity_score: float
    metadata: dict[str, object]


def _validate_query_text(query: object) -> str:
    if not isinstance(query, str):
        raise InvalidRetrievalInputError("query must be a string")
    if not query.strip():
        raise InvalidRetrievalInputError("query must not be empty")
    return query


def _validate_query_vector(query_vector: Iterable[float] | None) -> list[float]:
    if query_vector is None:
        raise InvalidRetrievalInputError("query_vector must not be None")

    try:
        values = list(query_vector)
    except TypeError as exc:
        raise InvalidRetrievalInputError("query_vector must be iterable") from exc

    if not values:
        raise InvalidRetrievalInputError("query_vector must not be empty")

    try:
        array = np.asarray(values)
    except Exception as exc:
        raise InvalidRetrievalInputError("query_vector is not array-like") from exc

    if array.ndim != 1:
        raise InvalidRetrievalInputError("query_vector must be one-dimensional")
    if not np.issubdtype(array.dtype, np.number):
        raise InvalidRetrievalInputError("query_vector must contain numeric values")
    if np.iscomplexobj(array):
        raise InvalidRetrievalInputError("query_vector must contain real-valued numbers")
    if not np.all(np.isfinite(array)):
        raise InvalidRetrievalInputError("query_vector must contain finite values")

    return [float(value) for value in values]


def embed_query(embedding_service: EmbeddingService, query: str) -> list[float]:
    """Validate a query and turn it into a validated query vector.

    Uses only the embedding service, never Qdrant, so callers can run model
    loading and inference without holding any vector store lock.
    """

    _validate_query_text(query)
    return _validate_query_vector(embedding_service.generate_query_embedding(query))


class SemanticRetriever:
    """Generate query embeddings and retrieve relevant chunks from Qdrant."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_service: EmbeddingService | None = None,
        top_k: int | None = None,
    ) -> None:
        if not isinstance(vector_store, QdrantVectorStore):
            raise InvalidRetrievalInputError("vector_store must be a QdrantVectorStore")

        settings = get_settings()
        effective_top_k = settings.retrieval_top_k if top_k is None else top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int):
            raise InvalidRetrievalInputError("top_k must be an integer")
        if effective_top_k <= 0:
            raise InvalidRetrievalInputError("top_k must be positive")

        self.vector_store = vector_store
        self.embedding_service = embedding_service or EmbeddingService()
        self.top_k = effective_top_k

    @staticmethod
    def _validate_query_vector(query_vector: Iterable[float] | None) -> list[float]:
        return _validate_query_vector(query_vector)

    @staticmethod
    def _validate_document_id(document_id: str | None) -> None:
        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise InvalidRetrievalInputError("document_id must be a non-empty string")

    def _effective_top_k(self, top_k: int | None) -> int:
        effective_top_k = self.top_k if top_k is None else top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int):
            raise InvalidRetrievalInputError("top_k must be an integer")
        if effective_top_k <= 0:
            raise InvalidRetrievalInputError("top_k must be positive")
        return effective_top_k

    def _collection_has_points(self) -> bool:
        try:
            if not self.vector_store._collection_exists():
                return False
            return self.vector_store.client.count(
                self.vector_store.collection_name,
                exact=True,
            ).count > 0
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalOperationError("Failed to inspect the Qdrant collection") from exc

    def embed_query(self, query: str) -> list[float]:
        """Embed a query with this retriever's embedding service; no Qdrant access."""

        return embed_query(self.embedding_service, query)

    def search(
        self,
        query_vector: Iterable[float],
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Search Qdrant with a precomputed query vector; no model access.

        Together with ``embed_query`` this lets callers embed the query outside
        a vector store lock and hold the lock only for the Qdrant search.
        """

        vector = _validate_query_vector(query_vector)
        self._validate_document_id(document_id)
        effective_top_k = self._effective_top_k(top_k)

        if not self._collection_has_points():
            return []
        return self._query_points(vector, document_id, effective_top_k)

    def retrieve(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query and retrieve relevant chunks from the local collection."""

        _validate_query_text(query)
        self._validate_document_id(document_id)
        effective_top_k = self._effective_top_k(top_k)

        if not self._collection_has_points():
            return []

        query_vector = self.embed_query(query)
        return self._query_points(query_vector, document_id, effective_top_k)

    def _query_points(
        self,
        query_vector: list[float],
        document_id: str | None,
        effective_top_k: int,
    ) -> list[RetrievedChunk]:
        query_filter = None
        if document_id is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )

        try:
            response = self.vector_store.client.query_points(
                collection_name=self.vector_store.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=effective_top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalOperationError("Failed to retrieve chunks from Qdrant") from exc

        points = getattr(response, "points", [])
        retrieved: list[RetrievedChunk] = []

        for point in points:
            payload = getattr(point, "payload", None)
            if not isinstance(payload, dict):
                continue

            try:
                text = payload["text"]
                result_document_id = payload["document_id"]
                chunk_index = payload["chunk_index"]
                page_number = payload["page_number"]
                metadata = payload.get("metadata", {})
                score = float(getattr(point, "score"))

                if not isinstance(text, str):
                    continue
                if not isinstance(result_document_id, str):
                    continue
                if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
                    continue
                if isinstance(page_number, bool) or not isinstance(page_number, int):
                    continue
                if not isinstance(metadata, dict):
                    continue
            except (KeyError, TypeError, ValueError, AttributeError):
                continue

            retrieved.append(
                RetrievedChunk(
                    text=text,
                    document_id=result_document_id,
                    chunk_index=chunk_index,
                    page_number=page_number,
                    similarity_score=score,
                    metadata=dict(metadata),
                )
            )

        retrieved.sort(key=lambda item: item.similarity_score, reverse=True)
        return retrieved
