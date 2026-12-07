"""Hybrid retrieval: semantic search plus BM25 keyword search, fused with RRF.

Hybrid retrieval always works on one document. It is split into two steps so
callers can hold a vector store lock only while Qdrant is used:

1. ``fetch_candidates`` (Qdrant only): run the existing
   ``SemanticRetriever.search`` for the document, read all of the document's
   stored chunks with their vectors, and check that the number of chunks equals
   the document's completion-record ``chunk_count``.
2. ``fuse`` (no Qdrant, no model): BM25-score the document's chunks, rank
   them, fuse the semantic and keyword rankings with Reciprocal Rank Fusion
   (semantic first, so ties keep the semantic order) and keep ``top_k``.

``search`` runs both steps. Results are the existing ``RetrievedChunk``
objects in fused order. ``similarity_score`` is always the cosine similarity
between the query and the chunk: Qdrant's score for semantic hits, and the
cosine with the stored vector for chunks found only by keyword search. Results
are therefore not sorted by ``similarity_score``. Fusion details (ranks, fused
and keyword scores) are returned only by the ``*_with_details`` methods and are
never added to chunk metadata.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from app.services.embeddings.embedding_service import EmbeddingService
from app.services.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.services.retrieval.keyword_search import bm25_scores, rank_by_score
from app.services.retrieval.semantic_retriever import (
    InvalidRetrievalInputError,
    RetrievalError,
    RetrievalOperationError,
    RetrievedChunk,
    SemanticRetriever,
    _validate_query_text,
    _validate_query_vector,
)
from app.vector_store.qdrant_vector_store import (
    QdrantVectorStore,
    StoredChunk,
    VectorStoreError,
    VectorStoreInputError,
)


DEFAULT_CANDIDATE_K = 20


class HybridRetrievalError(RetrievalError):
    """Base exception for hybrid retrieval failures (a server-side problem)."""


class DocumentChunkCountMismatchError(HybridRetrievalError):
    """The stored chunks do not match the document's completion record.

    Raised instead of returning results that could be incomplete.
    """


@dataclass(frozen=True)
class HybridCandidates:
    """Everything ``fuse`` needs, gathered while the vector store is in use."""

    document_id: str
    query_vector: list[float]
    semantic_results: list[RetrievedChunk]
    document_chunks: list[StoredChunk]
    top_k: int


@dataclass(frozen=True)
class HybridResult:
    """One fused result with internal fusion details (never part of chunk metadata)."""

    chunk: RetrievedChunk
    fused_score: float
    semantic_rank: int | None
    keyword_rank: int | None
    keyword_score: float


def _cosine_similarity(query: np.ndarray, vector: Sequence[float]) -> float:
    stored = np.asarray(vector, dtype=float)
    if stored.shape != query.shape:
        raise HybridRetrievalError("Stored vector dimension does not match the query vector")
    denominator = float(np.linalg.norm(query) * np.linalg.norm(stored))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(query, stored) / denominator)


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidRetrievalInputError(f"{name} must be a positive integer")
    return value


def fuse_candidates(
    query: str,
    candidates: HybridCandidates,
    *,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[HybridResult]:
    """BM25-score the candidates' chunks and fuse with the semantic ranking.

    Needs no vector store or model, so callers can run it after releasing the
    vector store lock.
    """

    _validate_query_text(query)
    candidate_k = _validate_positive_int("candidate_k", candidate_k)
    rrf_k = _validate_positive_int("rrf_k", rrf_k)
    chunks_by_index = {chunk.chunk_index: chunk for chunk in candidates.document_chunks}
    semantic_by_index = {result.chunk_index: result for result in candidates.semantic_results}

    texts = [chunk.text for chunk in candidates.document_chunks]
    scores = bm25_scores(query, texts)
    keyword_positions = rank_by_score(scores)[: candidate_k]
    keyword_ranking = [candidates.document_chunks[position].chunk_index for position in keyword_positions]
    keyword_score_by_index = {
        chunk.chunk_index: score for chunk, score in zip(candidates.document_chunks, scores)
    }
    semantic_ranking = [result.chunk_index for result in candidates.semantic_results]

    if not semantic_ranking and not keyword_ranking:
        return []

    fused = reciprocal_rank_fusion([semantic_ranking, keyword_ranking], k=rrf_k)
    query_array = np.asarray(candidates.query_vector, dtype=float)

    results: list[HybridResult] = []
    for item in fused[: candidates.top_k]:
        chunk_index = item.item
        semantic_hit = semantic_by_index.get(chunk_index)
        if semantic_hit is not None:
            chunk = semantic_hit
        else:
            stored = chunks_by_index[chunk_index]
            if stored.vector is None:
                raise HybridRetrievalError("Stored chunk has no vector")
            chunk = RetrievedChunk(
                text=stored.text,
                document_id=stored.document_id,
                chunk_index=stored.chunk_index,
                page_number=stored.page_number,
                similarity_score=_cosine_similarity(query_array, stored.vector),
                metadata=dict(stored.metadata),
            )
        semantic_rank, keyword_rank = item.ranks
        results.append(
            HybridResult(
                chunk=chunk,
                fused_score=item.score,
                semantic_rank=semantic_rank,
                keyword_rank=keyword_rank,
                keyword_score=keyword_score_by_index.get(chunk_index, 0.0),
            )
        )
    return results


class HybridRetriever:
    """Fuse semantic and keyword rankings for one document."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_service: EmbeddingService | None = None,
        top_k: int | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.semantic_retriever = SemanticRetriever(vector_store, embedding_service, top_k)
        self.vector_store = vector_store
        self.candidate_k = _validate_positive_int("candidate_k", candidate_k)
        self.rrf_k = _validate_positive_int("rrf_k", rrf_k)

    @property
    def top_k(self) -> int:
        return self.semantic_retriever.top_k

    def embed_query(self, query: str) -> list[float]:
        """Embed a query with the semantic retriever's embedding service; no Qdrant access."""

        return self.semantic_retriever.embed_query(query)

    # ------------------------------------------------------------ step 1

    def fetch_candidates(
        self,
        query_vector: Iterable[float],
        document_id: str,
        expected_chunk_count: int,
        top_k: int | None = None,
    ) -> HybridCandidates:
        """Gather semantic candidates and all document chunks (Qdrant access only).

        Args:
            query_vector: The query embedding, computed beforehand.
            document_id: The document to search; required.
            expected_chunk_count: ``chunk_count`` from the document's
                completion record.
            top_k: Number of final results; defaults to the retriever's top_k.

        Raises:
            InvalidRetrievalInputError: For invalid arguments.
            DocumentChunkCountMismatchError: If the stored chunks do not match
                the record, or semantic results are not among them.
            RetrievalOperationError: If Qdrant cannot be read.
        """

        vector = _validate_query_vector(query_vector)
        if not isinstance(document_id, str) or not document_id.strip():
            raise InvalidRetrievalInputError("document_id is required for hybrid retrieval")
        if (
            isinstance(expected_chunk_count, bool)
            or not isinstance(expected_chunk_count, int)
            or expected_chunk_count < 0
        ):
            raise InvalidRetrievalInputError("expected_chunk_count must be a non-negative integer")
        effective_top_k = self.semantic_retriever._effective_top_k(top_k)
        depth = max(effective_top_k, self.candidate_k)

        semantic_results = self.semantic_retriever.search(vector, document_id=document_id, top_k=depth)

        try:
            stored = self.vector_store.get_document_chunks(document_id, with_vectors=True)
        except VectorStoreInputError as exc:
            raise InvalidRetrievalInputError("document_id is invalid") from exc
        except VectorStoreError as exc:
            raise RetrievalOperationError("Failed to read the document's chunks from Qdrant") from exc

        chunks = stored.chunks
        indexes = [chunk.chunk_index for chunk in chunks]
        if len(chunks) != expected_chunk_count or len(set(indexes)) != len(indexes):
            raise DocumentChunkCountMismatchError(
                f"Document '{document_id}' has {len(chunks)} readable chunks "
                f"({stored.skipped_points} malformed) but its record expects {expected_chunk_count}"
            )

        known = set(indexes)
        for result in semantic_results:
            if result.document_id != document_id or result.chunk_index not in known:
                raise DocumentChunkCountMismatchError(
                    f"Semantic search returned a chunk that is not among the stored chunks of '{document_id}'"
                )

        return HybridCandidates(
            document_id=document_id,
            query_vector=vector,
            semantic_results=semantic_results,
            document_chunks=chunks,
            top_k=effective_top_k,
        )

    # ------------------------------------------------------------ step 2

    def fuse_with_details(self, query: str, candidates: HybridCandidates) -> list[HybridResult]:
        """Score the document's chunks with BM25 and fuse with the semantic ranking (no Qdrant)."""

        return fuse_candidates(query, candidates, candidate_k=self.candidate_k, rrf_k=self.rrf_k)

    def fuse(self, query: str, candidates: HybridCandidates) -> list[RetrievedChunk]:
        return [result.chunk for result in self.fuse_with_details(query, candidates)]

    # ------------------------------------------------------------ both steps

    def search_with_details(
        self,
        query: str,
        query_vector: Iterable[float],
        document_id: str,
        expected_chunk_count: int,
        top_k: int | None = None,
    ) -> list[HybridResult]:
        _validate_query_text(query)
        candidates = self.fetch_candidates(query_vector, document_id, expected_chunk_count, top_k)
        return self.fuse_with_details(query, candidates)

    def search(
        self,
        query: str,
        query_vector: Iterable[float],
        document_id: str,
        expected_chunk_count: int,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid search of one document with a precomputed query vector."""

        return [
            result.chunk
            for result in self.search_with_details(query, query_vector, document_id, expected_chunk_count, top_k)
        ]
