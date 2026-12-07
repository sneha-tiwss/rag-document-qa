"""Tests for HybridRetriever over in-memory Qdrant with hand-made vectors."""

import ast
from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import EmbeddedChunk
from app.services.retrieval import hybrid_retriever
from app.services.retrieval.hybrid_retriever import (
    DEFAULT_CANDIDATE_K,
    DocumentChunkCountMismatchError,
    HybridCandidates,
    HybridRetrievalError,
    HybridRetriever,
)
from app.services.retrieval.semantic_retriever import (
    InvalidRetrievalInputError,
    RetrievalError,
    RetrievalOperationError,
    RetrievedChunk,
    SemanticRetriever,
)
from app.vector_store.qdrant_vector_store import DocumentChunks, QdrantVectorStore, VectorStoreOperationError


COLLECTION = "hybrid-test"
QUERY_VECTOR = [1.0, 0.2, 0.5, 0.1]  # semantic order for doc-a: 0, 2, 1, 3
IP_QUERY = "What is the default management IP address 192.168.50.1?"

DOC_A = [
    ("Network interfaces: two Ethernet ports and a serial port.", [1.0, 0.0, 0.0, 0.0], 1),
    ("The default management IP address is 192.168.50.1 on port 8443.", [0.0, 1.0, 0.0, 0.0], 2),
    ("The warranty lasts three years from purchase.", [0.0, 0.0, 1.0, 0.0], 2),
    ("Firmware images are signed and verified.", [0.0, 0.0, 0.0, 1.0], 3),
]


def embedded(document_id: str, index: int, text: str, vector, page: int = 1) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=TextChunk(
            text=text,
            chunk_index=index,
            page_number=page,
            document_id=document_id,
            metadata={"original_filename": f"{document_id}.pdf", "page_number": page},
        ),
        vector=list(vector),
    )


@pytest.fixture
def client():
    qdrant = QdrantClient(":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def store(client):
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    store.add_embeddings([embedded("doc-a", i, text, vector, page) for i, (text, vector, page) in enumerate(DOC_A)])
    return store


def retriever(store, **kwargs) -> HybridRetriever:
    return HybridRetriever(store, embedding_service=MagicMock(), **kwargs)


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def indexes(chunks) -> list[int]:
    return [chunk.chunk_index for chunk in chunks]


# ---------------------------------------------------------------- ranking


def test_keyword_match_is_fused_into_semantic_results(store) -> None:
    results = retriever(store, top_k=3).search_with_details(IP_QUERY, QUERY_VECTOR, "doc-a", 4)

    # semantic ranks: 0->1, 2->2, 1->3, 3->4; keyword: only chunk 1 matches -> rank 1.
    # fused: 1 = 1/63 + 1/61 beats 0 = 1/61 and 2 = 1/62.
    assert [result.chunk.chunk_index for result in results] == [1, 0, 2]
    top = results[0]
    assert (top.semantic_rank, top.keyword_rank) == (3, 1)
    assert top.fused_score == pytest.approx(1 / 63 + 1 / 61)
    assert top.keyword_score > 0
    assert results[1].keyword_rank is None and results[1].keyword_score == 0.0


def test_keyword_only_result_gets_its_true_cosine_similarity(store) -> None:
    # candidate_k=1 keeps chunk 1 out of the semantic candidates, so it is keyword-only.
    hybrid = retriever(store, top_k=2, candidate_k=1)

    results = hybrid.search_with_details(IP_QUERY, QUERY_VECTOR, "doc-a", 4)

    assert [result.chunk.chunk_index for result in results] == [0, 1]  # tie at 1/61, semantic wins
    keyword_only = results[1]
    assert (keyword_only.semantic_rank, keyword_only.keyword_rank) == (None, 1)
    assert keyword_only.chunk.similarity_score == pytest.approx(cosine(QUERY_VECTOR, DOC_A[1][1]))
    # Same value Qdrant reports for that chunk in a full semantic search.
    qdrant_scores = {
        chunk.chunk_index: chunk.similarity_score
        for chunk in SemanticRetriever(store, MagicMock()).search(QUERY_VECTOR, document_id="doc-a", top_k=4)
    }
    assert keyword_only.chunk.similarity_score == pytest.approx(qdrant_scores[1], abs=1e-6)
    assert results[0].chunk.similarity_score == pytest.approx(qdrant_scores[0], abs=1e-6)


def test_results_are_ordered_by_fusion_not_similarity(store) -> None:
    chunks = retriever(store, top_k=3).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)
    scores = [chunk.similarity_score for chunk in chunks]

    assert scores != sorted(scores, reverse=True)


def test_no_keyword_matches_keeps_the_semantic_order_and_objects(store) -> None:
    hybrid = retriever(store, top_k=4)
    semantic = SemanticRetriever(store, MagicMock()).search(QUERY_VECTOR, document_id="doc-a", top_k=4)

    results = hybrid.search_with_details("zebra quokka", QUERY_VECTOR, "doc-a", 4)

    assert [result.chunk for result in results] == semantic
    assert indexes(semantic) == [0, 2, 1, 3]
    assert all(result.keyword_rank is None for result in results)


def test_returned_chunks_keep_their_original_metadata(store) -> None:
    chunks = retriever(store, top_k=4, candidate_k=1).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)

    for chunk in chunks:
        assert isinstance(chunk, RetrievedChunk)
        assert chunk.metadata == {"original_filename": "doc-a.pdf", "page_number": chunk.page_number}
    by_index = {chunk.chunk_index: chunk for chunk in chunks}
    assert by_index[1].page_number == 2 and by_index[1].text == DOC_A[1][0]


def test_identical_ties_are_deterministic(client) -> None:
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    store.add_embeddings([embedded("doc-t", i, "port 8443 settings", [1.0, 0.0]) for i in range(4)])
    hybrid = HybridRetriever(store, MagicMock(), top_k=4)

    first = hybrid.search("port 8443", [1.0, 0.0], "doc-t", 4)
    second = hybrid.search("port 8443", [1.0, 0.0], "doc-t", 4)

    assert first == second
    assert sorted(indexes(first)) == [0, 1, 2, 3]


# ---------------------------------------------------------------- depth and top_k


def test_semantic_candidate_depth_is_max_of_top_k_and_candidate_k(store) -> None:
    hybrid = retriever(store, top_k=2, candidate_k=3)
    with patch.object(hybrid.semantic_retriever, "search", wraps=hybrid.semantic_retriever.search) as spy:
        results = hybrid.search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)
        assert spy.call_args.kwargs["top_k"] == 3
        hybrid.search(IP_QUERY, QUERY_VECTOR, "doc-a", 4, top_k=4)
        assert spy.call_args.kwargs["top_k"] == 4
        assert spy.call_args.kwargs["document_id"] == "doc-a"
    assert len(results) == 2


@pytest.mark.parametrize("top_k", [1, 2, 3, 4])
def test_final_result_count_is_top_k(store, top_k) -> None:
    assert len(retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4, top_k=top_k)) == top_k


def test_top_k_larger_than_the_document_returns_every_chunk_once(store) -> None:
    chunks = retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4, top_k=50)

    assert sorted(indexes(chunks)) == [0, 1, 2, 3]


def test_keyword_ranking_is_capped_at_candidate_k(client) -> None:
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    texts = ["alpha port"] * 3 + ["beta"]
    store.add_embeddings([embedded("doc-k", i, text, [1.0, float(i)]) for i, text in enumerate(texts)])

    results = HybridRetriever(store, MagicMock(), top_k=4, candidate_k=1).search_with_details(
        "port", [1.0, 0.0], "doc-k", 4
    )

    assert sum(result.keyword_rank is not None for result in results) == 1


def test_default_parameters() -> None:
    store = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name=COLLECTION)
    hybrid = HybridRetriever(store, MagicMock())

    assert (hybrid.candidate_k, hybrid.rrf_k, DEFAULT_CANDIDATE_K) == (20, 60, 20)


# ---------------------------------------------------------------- isolation and completeness


def test_documents_with_identical_identifiers_stay_isolated(client, store) -> None:
    # doc-b repeats the IP text with a vector closer to the query.
    store.add_embeddings(
        [embedded("doc-b", i, "Default management IP address 192.168.50.1.", QUERY_VECTOR) for i in range(3)]
    )

    a_results = retriever(store, top_k=4).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)
    b_results = retriever(store, top_k=4).search(IP_QUERY, QUERY_VECTOR, "doc-b", 3)

    assert {chunk.document_id for chunk in a_results} == {"doc-a"}
    assert {chunk.document_id for chunk in b_results} == {"doc-b"}
    assert indexes(a_results)[0] == 1
    # doc-b's chunks are not counted towards doc-a's record.
    with pytest.raises(DocumentChunkCountMismatchError):
        retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 7)


@pytest.mark.parametrize("expected", [3, 5])
def test_chunk_count_mismatch_raises_instead_of_returning_partial_results(store, expected) -> None:
    with pytest.raises(DocumentChunkCountMismatchError, match=f"has 4 readable chunks .* expects {expected}"):
        retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", expected)


def test_mismatch_error_is_a_retrieval_error_for_http_503_mapping() -> None:
    assert issubclass(DocumentChunkCountMismatchError, HybridRetrievalError)
    assert issubclass(HybridRetrievalError, RetrievalError)


def test_malformed_point_counted_by_the_record_causes_a_mismatch(store, client) -> None:
    client.upsert(
        collection_name=COLLECTION,
        points=[models.PointStruct(id=999, vector=[0.0, 1.0, 0.0, 0.0], payload={"document_id": "doc-a", "chunk_index": 4})],
        wait=True,
    )

    with pytest.raises(DocumentChunkCountMismatchError, match="1 malformed"):
        retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 5)


def test_extra_malformed_point_is_ignored_when_the_record_matches(store, client) -> None:
    client.upsert(
        collection_name=COLLECTION,
        points=[models.PointStruct(id=999, vector=QUERY_VECTOR, payload={"document_id": "doc-a", "text": 7})],
        wait=True,
    )

    chunks = retriever(store, top_k=5).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)

    assert sorted(indexes(chunks)) == [0, 1, 2, 3]


def test_duplicate_chunk_indexes_are_a_mismatch(store) -> None:
    stored = store.get_document_chunks("doc-a")
    duplicated = DocumentChunks(chunks=stored.chunks[:3] + [stored.chunks[0]], skipped_points=0)

    with patch.object(store, "get_document_chunks", return_value=duplicated):
        with pytest.raises(DocumentChunkCountMismatchError):
            retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)


def test_semantic_hit_missing_from_the_scroll_is_a_mismatch(store) -> None:
    # Right count (4), but chunk 0, the top semantic hit, is replaced by an unknown chunk 9.
    stored = store.get_document_chunks("doc-a").chunks
    renumbered = DocumentChunks(chunks=[replace(stored[0], chunk_index=9), *stored[1:]], skipped_points=0)

    with patch.object(store, "get_document_chunks", return_value=renumbered):
        with pytest.raises(DocumentChunkCountMismatchError, match="not among the stored chunks"):
            retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)


def test_empty_document_returns_nothing(client, store) -> None:
    assert retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-empty", 0) == []
    empty_store = QdrantVectorStore(client=client, collection_name="never-created")
    assert HybridRetriever(empty_store, MagicMock()).search(IP_QUERY, QUERY_VECTOR, "doc-a", 0) == []


def test_unknown_document_with_positive_expected_count_is_a_mismatch(store) -> None:
    with pytest.raises(DocumentChunkCountMismatchError):
        retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-missing", 2)


def test_scroll_failure_becomes_a_retrieval_operation_error(store) -> None:
    with patch.object(store, "get_document_chunks", side_effect=VectorStoreOperationError("boom")):
        with pytest.raises(RetrievalOperationError):
            retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)


def test_stored_vector_with_wrong_dimension_is_an_error(store) -> None:
    stored = store.get_document_chunks("doc-a")
    broken = [replace(chunk, vector=[1.0, 0.0]) if chunk.chunk_index == 1 else chunk for chunk in stored.chunks]
    hybrid = retriever(store, top_k=2, candidate_k=1)

    with patch.object(store, "get_document_chunks", return_value=DocumentChunks(chunks=broken, skipped_points=0)):
        with pytest.raises(HybridRetrievalError, match="dimension"):
            hybrid.search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)


# ---------------------------------------------------------------- two-step use


def test_fetch_then_fuse_equals_search_and_fuse_does_not_touch_qdrant(store) -> None:
    hybrid = retriever(store, top_k=3)
    expected = hybrid.search(IP_QUERY, QUERY_VECTOR, "doc-a", 4)

    candidates = hybrid.fetch_candidates(QUERY_VECTOR, "doc-a", 4)
    assert isinstance(candidates, HybridCandidates)
    assert (candidates.top_k, len(candidates.document_chunks)) == (3, 4)
    real_client = store.client
    store.client = MagicMock(side_effect=AssertionError("Qdrant used during fuse"))
    try:
        fused = hybrid.fuse(IP_QUERY, candidates)
    finally:
        store.client = real_client

    assert fused == expected
    assert store.client is real_client


def test_embed_query_uses_the_embedding_service_only() -> None:
    service = MagicMock()
    service.generate_query_embedding.return_value = [0.1, 0.2]
    store = MagicMock(spec=QdrantVectorStore)

    assert HybridRetriever(store, service).embed_query("port?") == [0.1, 0.2]
    assert store.method_calls == []


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("", QUERY_VECTOR, "doc-a", 4), InvalidRetrievalInputError),
        (("   ", QUERY_VECTOR, "doc-a", 4), InvalidRetrievalInputError),
        ((IP_QUERY, [], "doc-a", 4), InvalidRetrievalInputError),
        ((IP_QUERY, [math.nan, 0, 0, 0], "doc-a", 4), InvalidRetrievalInputError),
        ((IP_QUERY, QUERY_VECTOR, None, 4), InvalidRetrievalInputError),
        ((IP_QUERY, QUERY_VECTOR, "  ", 4), InvalidRetrievalInputError),
        ((IP_QUERY, QUERY_VECTOR, "doc-a", -1), InvalidRetrievalInputError),
        ((IP_QUERY, QUERY_VECTOR, "doc-a", True), InvalidRetrievalInputError),
        ((IP_QUERY, QUERY_VECTOR, "doc-a", "4"), InvalidRetrievalInputError),
    ],
)
def test_invalid_search_arguments_are_rejected(store, args, error) -> None:
    with pytest.raises(error):
        retriever(store).search(*args)


@pytest.mark.parametrize("top_k", [0, -2, True])
def test_invalid_top_k_is_rejected(store, top_k) -> None:
    with pytest.raises(InvalidRetrievalInputError):
        retriever(store).search(IP_QUERY, QUERY_VECTOR, "doc-a", 4, top_k=top_k)


@pytest.mark.parametrize("kwargs", [{"candidate_k": 0}, {"candidate_k": True}, {"rrf_k": 0}, {"rrf_k": 1.5}, {"top_k": 0}])
def test_invalid_constructor_arguments_are_rejected(store, kwargs) -> None:
    with pytest.raises(InvalidRetrievalInputError):
        retriever(store, **kwargs)


def test_hybrid_module_does_not_depend_on_fastapi_or_evaluation() -> None:
    tree = ast.parse(Path(hybrid_retriever.__file__).read_text(encoding="utf-8"))
    modules = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}

    assert not any(name.startswith(("fastapi", "starlette", "evaluation", "app.api")) for name in modules)
