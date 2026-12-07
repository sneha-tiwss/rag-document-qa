"""Unit tests for semantic retrieval without downloading a model."""

from unittest.mock import Mock, patch

import pytest
from qdrant_client import QdrantClient, models

from app.services.embeddings.embedding_service import EmbeddingService
from app.services.retrieval.semantic_retriever import (
    InvalidRetrievalInputError,
    RetrievalOperationError,
    SemanticRetriever,
)
from app.vector_store.qdrant_vector_store import QdrantVectorStore


@pytest.fixture
def memory_store():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="retrieval_test")
    yield store
    store.close()
    client.close()


def mock_embedding_service(vector=None):
    service = Mock(spec=EmbeddingService)
    service.generate_query_embedding.return_value = [1.0, 0.0] if vector is None else vector
    return service


def add_point(store, document_id, chunk_index, text, vector, page_number=1, metadata=None):
    store.client.upsert(
        collection_name=store.collection_name,
        points=[
            models.PointStruct(
                id=store.point_id(document_id, chunk_index),
                vector=vector,
                payload={
                    "text": text,
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "page_number": page_number,
                    "metadata": metadata or {"original_filename": "sample.pdf"},
                },
            )
        ],
        wait=True,
    )


def test_retrieves_chunks_in_similarity_order(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "doc-1", 0, "Least", [0.8, 0.6], metadata={"rank": "low"})
    add_point(memory_store, "doc-1", 1, "Relevant", [1.0, 0.0], metadata={"rank": "high"})

    retriever = SemanticRetriever(memory_store, mock_embedding_service([1.0, 0.0]))
    results = retriever.retrieve("query", top_k=2)

    assert [item.text for item in results] == ["Relevant", "Least"]
    assert results == sorted(results, key=lambda item: item.similarity_score, reverse=True)


def test_top_k_configuration_is_respected(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "doc-1", 0, "One", [1.0, 0.0])
    add_point(memory_store, "doc-1", 1, "Two", [0.9, 0.1])
    add_point(memory_store, "doc-1", 2, "Three", [0.8, 0.2])

    results = SemanticRetriever(memory_store, mock_embedding_service(), top_k=2).retrieve("query")

    assert len(results) == 2


def test_per_request_top_k_override_is_respected(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "doc-1", 0, "One", [1.0, 0.0])
    add_point(memory_store, "doc-1", 1, "Two", [0.9, 0.1])
    add_point(memory_store, "doc-1", 2, "Three", [0.8, 0.2])

    results = SemanticRetriever(
        memory_store,
        mock_embedding_service(),
        top_k=3,
    ).retrieve("query", top_k=1)

    assert len(results) == 1


def test_document_id_filter_restricts_results(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "keep", 0, "Keep", [1.0, 0.0])
    add_point(memory_store, "other", 0, "Other", [1.0, 0.0])

    results = SemanticRetriever(memory_store, mock_embedding_service()).retrieve(
        "query", document_id="keep"
    )

    assert len(results) == 1
    assert results[0].document_id == "keep"


def test_empty_collection_returns_empty_result(memory_store) -> None:
    results = SemanticRetriever(memory_store, mock_embedding_service()).retrieve("query")

    assert results == []


def test_invalid_queries_and_document_ids_are_rejected(memory_store) -> None:
    retriever = SemanticRetriever(memory_store, mock_embedding_service())

    with pytest.raises(InvalidRetrievalInputError):
        retriever.retrieve("")
    with pytest.raises(InvalidRetrievalInputError):
        retriever.retrieve("query", document_id=" ")


@pytest.mark.parametrize("query_vector", [[], ["bad", 0.0], [float("nan"), 0.0], [float("inf"), 0.0], [1.0 + 2.0j, 0.0]])
def test_invalid_query_vectors_are_rejected(memory_store, query_vector) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "doc-1", 0, "Text", [1.0, 0.0])
    retriever = SemanticRetriever(memory_store, mock_embedding_service(query_vector))

    with pytest.raises(InvalidRetrievalInputError):
        retriever.retrieve("query")


def test_retrieval_errors_are_wrapped_with_original_cause(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(memory_store, "doc-1", 0, "Text", [1.0, 0.0])

    original = RuntimeError("mock retrieval failure")
    retriever = SemanticRetriever(memory_store, mock_embedding_service())

    with patch.object(memory_store.client, "query_points", side_effect=original):
        with pytest.raises(RetrievalOperationError, match="Failed to retrieve") as caught:
            retriever.retrieve("query")

    assert caught.value.__cause__ is original


def test_payload_fields_and_similarity_score_are_preserved(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    add_point(
        memory_store,
        "doc-42",
        7,
        "Preserved text",
        [1.0, 0.0],
        page_number=9,
        metadata={"original_filename": "notes.pdf", "section": "intro"},
    )

    result = SemanticRetriever(memory_store, mock_embedding_service()).retrieve("query", top_k=1)[0]

    assert result.text == "Preserved text"
    assert result.document_id == "doc-42"
    assert result.chunk_index == 7
    assert result.page_number == 9
    assert isinstance(result.similarity_score, float)
    assert result.metadata["original_filename"] == "notes.pdf"


def test_top_k_must_be_positive(memory_store) -> None:
    with pytest.raises(InvalidRetrievalInputError):
        SemanticRetriever(memory_store, mock_embedding_service(), top_k=0)


def test_missing_collection_does_not_generate_query_embedding(memory_store) -> None:
    embedding_service = mock_embedding_service()

    results = SemanticRetriever(memory_store, embedding_service).retrieve("query")

    assert results == []
    embedding_service.generate_query_embedding.assert_not_called()


def test_empty_collection_does_not_generate_query_embedding(memory_store) -> None:
    memory_store.client.create_collection(
        "retrieval_test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    embedding_service = mock_embedding_service()

    results = SemanticRetriever(memory_store, embedding_service).retrieve("query")

    assert results == []
    embedding_service.generate_query_embedding.assert_not_called()


# --- Split embed / search steps ------------------------------------------------


def make_collection(store) -> None:
    store.client.create_collection(
        store.collection_name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )


def test_embed_query_uses_only_the_embedding_service() -> None:
    from app.services.retrieval.semantic_retriever import embed_query

    service = mock_embedding_service([0.6, 0.8])

    assert embed_query(service, "question") == [0.6, 0.8]
    service.generate_query_embedding.assert_called_once_with("question")


@pytest.mark.parametrize("query", ["", "   ", None, 5])
def test_embed_query_rejects_invalid_queries_without_calling_the_model(query) -> None:
    from app.services.retrieval.semantic_retriever import embed_query

    service = mock_embedding_service()

    with pytest.raises(InvalidRetrievalInputError):
        embed_query(service, query)
    service.generate_query_embedding.assert_not_called()


def test_embed_query_rejects_invalid_vectors() -> None:
    from app.services.retrieval.semantic_retriever import embed_query

    with pytest.raises(InvalidRetrievalInputError):
        embed_query(mock_embedding_service([float("nan"), 0.0]), "question")


def test_retriever_embed_query_does_not_touch_qdrant(memory_store) -> None:
    retriever = SemanticRetriever(memory_store, mock_embedding_service([0.6, 0.8]))

    with patch.object(memory_store, "_collection_exists") as exists, patch.object(
        memory_store.client, "query_points"
    ) as query_points:
        assert retriever.embed_query("question") == [0.6, 0.8]

    exists.assert_not_called()
    query_points.assert_not_called()


def test_search_uses_precomputed_vector_without_the_model(memory_store) -> None:
    make_collection(memory_store)
    add_point(memory_store, "doc-1", 0, "Near", [1.0, 0.0])
    add_point(memory_store, "doc-1", 1, "Far", [0.0, 1.0])
    add_point(memory_store, "doc-2", 0, "Other doc", [1.0, 0.0])
    service = mock_embedding_service()

    results = SemanticRetriever(memory_store, service).search([1.0, 0.0], document_id="doc-1")

    assert [result.text for result in results] == ["Near", "Far"]
    assert all(result.document_id == "doc-1" for result in results)
    service.generate_query_embedding.assert_not_called()


def test_search_matches_retrieve_for_the_same_vector(memory_store) -> None:
    make_collection(memory_store)
    for index, vector in enumerate(([1.0, 0.0], [0.7, 0.7], [0.0, 1.0])):
        add_point(memory_store, "doc-1", index, f"t{index}", vector)
    retriever = SemanticRetriever(memory_store, mock_embedding_service([0.9, 0.1]))

    assert retriever.search([0.9, 0.1], document_id="doc-1", top_k=2) == retriever.retrieve(
        "question", document_id="doc-1", top_k=2
    )


def test_search_validates_inputs(memory_store) -> None:
    retriever = SemanticRetriever(memory_store, mock_embedding_service())

    with pytest.raises(InvalidRetrievalInputError):
        retriever.search([], document_id="doc-1")
    with pytest.raises(InvalidRetrievalInputError):
        retriever.search([1.0, 0.0], document_id=" ")
    with pytest.raises(InvalidRetrievalInputError):
        retriever.search([1.0, 0.0], top_k=0)


def test_search_on_missing_collection_returns_empty(memory_store) -> None:
    assert SemanticRetriever(memory_store, mock_embedding_service()).search([1.0, 0.0]) == []


def test_search_wraps_qdrant_errors(memory_store) -> None:
    make_collection(memory_store)
    add_point(memory_store, "doc-1", 0, "Text", [1.0, 0.0])
    original = RuntimeError("boom")

    with patch.object(memory_store.client, "query_points", side_effect=original):
        with pytest.raises(RetrievalOperationError) as caught:
            SemanticRetriever(memory_store, mock_embedding_service()).search([1.0, 0.0])

    assert caught.value.__cause__ is original
