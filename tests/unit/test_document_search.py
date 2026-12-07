"""Unit tests for the document search endpoint (route logic in isolation)."""

import inspect
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import get_embedding_service, get_vector_store_provider
from app.core.config import get_settings
from app.main import app
from app.services.embeddings.embedding_service import (
    EmbeddingEncodingError,
    EmbeddingModelLoadError,
    EmbeddingService,
    InvalidEmbeddingInputError,
)
from app.services.retrieval.semantic_retriever import (
    InvalidRetrievalInputError,
    RetrievedChunk,
    RetrievalOperationError,
)
from app.vector_store.provider import (
    VectorStoreConfigurationError,
    VectorStoreProvider,
    VectorStoreUnavailableError,
)
from app.vector_store.qdrant_vector_store import (
    DocumentRecord,
    QdrantVectorStore,
    VectorStoreOperationError,
)


DOCUMENT_ID = "doc-1"
SEARCH_URL = f"/api/v1/documents/{DOCUMENT_ID}/search"


def retrieved(index: int, score: float, document_id: str = DOCUMENT_ID) -> RetrievedChunk:
    return RetrievedChunk(
        text=f"chunk {index}",
        document_id=document_id,
        chunk_index=index,
        page_number=index + 1,
        similarity_score=score,
        metadata={"original_filename": "a.pdf", "page_number": index + 1},
    )


@pytest.fixture(autouse=True)
def clear_settings_cache(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "qdrant"))
    # These tests cover the semantic retrieval path (they fake SemanticRetriever),
    # so pin it explicitly now that hybrid is the default. Hybrid mode has its own
    # API tests in test_hybrid_retrieval_api.py.
    monkeypatch.setenv("RETRIEVAL_MODE", "semantic")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def forbid_real_model_loading():
    with patch(
        "app.services.embeddings.embedding_service.get_embedding_model",
        side_effect=AssertionError("The embedding model must not load in tests"),
    ):
        yield


@pytest.fixture(autouse=True)
def embedding_service():
    service = Mock(spec=EmbeddingService)
    app.dependency_overrides[get_embedding_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_embedding_service, None)


@pytest.fixture
def store():
    return Mock(spec=QdrantVectorStore)


@pytest.fixture(autouse=True)
def provider(store):
    provider = Mock(spec=VectorStoreProvider)
    provider.get_document_record.return_value = DocumentRecord(DOCUMENT_ID, 3, "a.pdf")
    provider.run.side_effect = lambda operation: operation(store)
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    yield provider
    app.dependency_overrides.pop(get_vector_store_provider, None)


QUERY_VECTOR = [0.6, 0.8]


@pytest.fixture(autouse=True)
def query_embedder():
    with patch(
        "app.api.routes.documents.embed_query",
        return_value=QUERY_VECTOR,
    ) as embedder:
        yield embedder


@pytest.fixture(autouse=True)
def retriever_class():
    with patch("app.api.routes.documents.SemanticRetriever") as retriever_class:
        retriever_class.return_value.search.return_value = [
            retrieved(2, 0.91),
            retrieved(0, 0.55),
        ]
        yield retriever_class


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def search(client: TestClient, body: dict, url: str = SEARCH_URL):
    return client.post(url, json=body)


# --- Success ---------------------------------------------------------------------


def test_valid_search_returns_results_in_retriever_order(
    client: TestClient,
    retriever_class: Mock,
    query_embedder: Mock,
    store: Mock,
    embedding_service: Mock,
) -> None:
    response = search(client, {"query": "What is chunk two?"})

    assert response.status_code == 200
    assert response.json() == {
        "document_id": DOCUMENT_ID,
        "query": "What is chunk two?",
        "result_count": 2,
        "results": [
            {
                "text": "chunk 2",
                "chunk_index": 2,
                "page_number": 3,
                "similarity_score": 0.91,
                "metadata": {"original_filename": "a.pdf", "page_number": 3},
            },
            {
                "text": "chunk 0",
                "chunk_index": 0,
                "page_number": 1,
                "similarity_score": 0.55,
                "metadata": {"original_filename": "a.pdf", "page_number": 1},
            },
        ],
    }
    query_embedder.assert_called_once_with(embedding_service, "What is chunk two?")
    retriever_class.assert_called_once_with(store, embedding_service=embedding_service)
    retriever_class.return_value.search.assert_called_once_with(
        QUERY_VECTOR,
        document_id=DOCUMENT_ID,
        top_k=None,
    )


def test_route_does_not_reorder_retriever_results(
    client: TestClient,
    retriever_class: Mock,
) -> None:
    retriever_class.return_value.search.return_value = [
        retrieved(0, 0.2),
        retrieved(1, 0.9),
        retrieved(2, 0.5),
    ]

    body = search(client, {"query": "q"}).json()

    assert [result["chunk_index"] for result in body["results"]] == [0, 1, 2]


def test_omitted_top_k_uses_retriever_default(client: TestClient, retriever_class: Mock) -> None:
    search(client, {"query": "q"})

    assert retriever_class.return_value.search.call_args.kwargs["top_k"] is None


@pytest.mark.parametrize("top_k", (1, 7, 50))
def test_custom_top_k_is_passed_to_retriever(
    client: TestClient,
    retriever_class: Mock,
    top_k: int,
) -> None:
    response = search(client, {"query": "q", "top_k": top_k})

    assert response.status_code == 200
    assert retriever_class.return_value.search.call_args.kwargs["top_k"] == top_k


def test_empty_results_are_a_successful_response(
    client: TestClient,
    retriever_class: Mock,
) -> None:
    retriever_class.return_value.search.return_value = []

    response = search(client, {"query": "q"})

    assert response.status_code == 200
    assert response.json()["result_count"] == 0
    assert response.json()["results"] == []


def test_extra_metadata_keys_are_preserved(client: TestClient, retriever_class: Mock) -> None:
    chunk = RetrievedChunk(
        text="t",
        document_id=DOCUMENT_ID,
        chunk_index=0,
        page_number=1,
        similarity_score=0.5,
        metadata={"original_filename": "a.pdf", "page_number": 1, "section": "Intro"},
    )
    retriever_class.return_value.search.return_value = [chunk]

    body = search(client, {"query": "q"}).json()

    assert body["results"][0]["metadata"]["section"] == "Intro"


def test_response_contains_no_vectors_or_point_ids(client: TestClient) -> None:
    response = search(client, {"query": "q"})

    assert set(response.json()) == {"document_id", "query", "result_count", "results"}
    for result in response.json()["results"]:
        assert set(result) == {"text", "chunk_index", "page_number", "similarity_score", "metadata"}
    assert "vector" not in response.text
    assert QdrantVectorStore.point_id(DOCUMENT_ID, 0) not in response.text


# --- Request validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    (
        pytest.param({"query": "   \n\t "}, id="whitespace-query"),
        pytest.param({"query": ""}, id="empty-query"),
        pytest.param({}, id="missing-query"),
        pytest.param({"query": 5}, id="non-string-query"),
        pytest.param({"query": "q", "top_k": 0}, id="zero-top-k"),
        pytest.param({"query": "q", "top_k": -3}, id="negative-top-k"),
        pytest.param({"query": "q", "top_k": 51}, id="top-k-above-max"),
        pytest.param({"query": "q", "top_k": "five"}, id="non-integer-top-k"),
        pytest.param({"query": "x" * 1001}, id="query-too-long"),
    ),
)
def test_invalid_requests_are_rejected_before_any_work(
    client: TestClient,
    provider: Mock,
    retriever_class: Mock,
    query_embedder: Mock,
    body: dict,
) -> None:
    response = search(client, body)

    assert response.status_code == 422
    provider.get_document_record.assert_not_called()
    query_embedder.assert_not_called()
    retriever_class.assert_not_called()


def test_limits_follow_configuration(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_QUERY_LENGTH", "10")
    monkeypatch.setenv("MAX_RETRIEVAL_TOP_K", "5")
    get_settings.cache_clear()

    assert search(client, {"query": "x" * 10, "top_k": 5}).status_code == 200
    assert search(client, {"query": "x" * 11}).status_code == 422
    assert search(client, {"query": "q", "top_k": 6}).status_code == 422


# --- Document existence and completion -----------------------------------------------


def test_unknown_or_incomplete_document_returns_404_without_embedding(
    client: TestClient,
    provider: Mock,
    retriever_class: Mock,
    query_embedder: Mock,
    embedding_service: Mock,
) -> None:
    provider.get_document_record.return_value = None

    response = search(client, {"query": "q"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}
    provider.get_document_record.assert_called_once_with(DOCUMENT_ID)
    provider.run.assert_not_called()
    retriever_class.assert_not_called()
    query_embedder.assert_not_called()
    embedding_service.generate_query_embedding.assert_not_called()


def test_whitespace_document_id_returns_404(client: TestClient, provider: Mock) -> None:
    response = search(client, {"query": "q"}, url="/api/v1/documents/%20%20/search")

    assert response.status_code == 404
    provider.get_document_record.assert_not_called()


def test_completed_document_with_zero_chunks_returns_empty_results_without_retrieval(
    client: TestClient,
    provider: Mock,
    retriever_class: Mock,
    query_embedder: Mock,
) -> None:
    provider.get_document_record.return_value = DocumentRecord(DOCUMENT_ID, 0, "blank.pdf")

    response = search(client, {"query": "q"})

    assert response.status_code == 200
    assert response.json()["result_count"] == 0
    provider.run.assert_not_called()
    query_embedder.assert_not_called()
    retriever_class.assert_not_called()


def test_results_from_another_document_are_never_returned(
    client: TestClient,
    retriever_class: Mock,
) -> None:
    retriever_class.return_value.search.return_value = [
        retrieved(0, 0.9),
        retrieved(1, 0.8, document_id="doc-other"),
    ]

    response = search(client, {"query": "q"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Unexpected retrieval failure"}
    assert "doc-other" not in response.text


# --- Error mapping ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(VectorStoreOperationError("Qdrant /data/x failed"), 503, "Vector store is currently unavailable", id="operation"),
        pytest.param(VectorStoreUnavailableError("locked"), 503, "Vector store is currently unavailable", id="unavailable"),
        pytest.param(VectorStoreConfigurationError("bad name"), 500, "Vector store is misconfigured on the server", id="configuration"),
        pytest.param(RuntimeError("secret internals"), 500, "Unexpected retrieval failure", id="unexpected"),
    ),
)
def test_record_lookup_errors_return_safe_responses(
    client: TestClient,
    provider: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    provider.get_document_record.side_effect = error

    response = search(client, {"query": "q"})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(
            EmbeddingModelLoadError("Failed to load embedding model 'private/model' on CPU"),
            503, "Embedding model is currently unavailable", id="model-load",
        ),
        pytest.param(
            EmbeddingEncodingError("encode exploded"),
            500, "Failed to generate query embedding", id="encoding",
        ),
        pytest.param(
            InvalidRetrievalInputError("query_vector must contain finite values"),
            500, "Failed to generate query embedding", id="invalid-vector",
        ),
        pytest.param(
            InvalidEmbeddingInputError("query must not be empty"),
            500, "Query could not be prepared for embedding", id="embedding-input",
        ),
        pytest.param(
            RuntimeError("unexpected secret"),
            500, "Unexpected retrieval failure", id="unexpected",
        ),
    ),
)
def test_query_embedding_errors_return_safe_responses(
    client: TestClient,
    query_embedder: Mock,
    provider: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    query_embedder.side_effect = error

    response = search(client, {"query": "q"})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}
    provider.run.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(
            InvalidRetrievalInputError("top_k must be positive"),
            500, "Retrieval is misconfigured on the server", id="retrieval-config",
        ),
        pytest.param(
            RetrievalOperationError("Failed to retrieve chunks from Qdrant"),
            503, "Vector store is currently unavailable", id="qdrant-query",
        ),
        pytest.param(
            VectorStoreUnavailableError("Vector store provider has been closed"),
            503, "Vector store is currently unavailable", id="provider-closed",
        ),
        pytest.param(
            VectorStoreConfigurationError("bad"),
            500, "Vector store is misconfigured on the server", id="store-config",
        ),
        pytest.param(
            RuntimeError("unexpected secret"),
            500, "Unexpected retrieval failure", id="unexpected",
        ),
    ),
)
def test_search_errors_return_safe_responses(
    client: TestClient,
    retriever_class: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    retriever_class.return_value.search.side_effect = error

    response = search(client, {"query": "q"})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


# --- Async behaviour -----------------------------------------------------------------


def test_endpoint_is_async_and_offloads_blocking_work_to_threadpool(
    client: TestClient,
    provider: Mock,
) -> None:
    from app.api.routes.documents import search_document

    assert inspect.iscoroutinefunction(search_document)

    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    threadpool = AsyncMock(side_effect=run_inline)
    with patch("app.api.routes.documents.run_in_threadpool", threadpool):
        response = search(client, {"query": "q"})

    assert response.status_code == 200
    from app.api.routes import documents

    assert [call.args[0] for call in threadpool.await_args_list] == [
        provider.get_document_record,
        documents.embed_query,
        provider.run,
    ]


# --- Lock scope ------------------------------------------------------------------------


@pytest.fixture
def real_provider(store: Mock):
    """A real VectorStoreProvider (real lock) around a mock store."""

    store.get_document_record.return_value = DocumentRecord(DOCUMENT_ID, 3, "a.pdf")
    provider = VectorStoreProvider(store=store)
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    yield provider
    provider.close()


def test_lock_is_held_for_record_lookup_and_search_but_not_for_embedding(
    client: TestClient,
    real_provider: VectorStoreProvider,
    store: Mock,
    query_embedder: Mock,
    retriever_class: Mock,
) -> None:
    lock_held: dict[str, bool] = {}

    def lookup(document_id):
        lock_held["record"] = real_provider._lock.locked()
        return DocumentRecord(DOCUMENT_ID, 3, "a.pdf")

    def embed(service, query):
        lock_held["embedding"] = real_provider._lock.locked()
        return QUERY_VECTOR

    def search_points(*args, **kwargs):
        lock_held["search"] = real_provider._lock.locked()
        return [retrieved(0, 0.9)]

    store.get_document_record.side_effect = lookup
    query_embedder.side_effect = embed
    retriever_class.return_value.search.side_effect = search_points

    response = search(client, {"query": "q"})

    assert response.status_code == 200
    assert lock_held == {"record": True, "embedding": False, "search": True}


def test_storage_can_proceed_while_a_search_is_embedding(
    client: TestClient,
    real_provider: VectorStoreProvider,
    store: Mock,
    query_embedder: Mock,
) -> None:
    import threading

    from app.vector_store.qdrant_vector_store import StoredChunksResult

    embedding_started = threading.Event()
    release_embedding = threading.Event()
    store.add_embeddings.return_value = StoredChunksResult(points_stored=0)

    def slow_embed(service, query):
        embedding_started.set()
        assert release_embedding.wait(timeout=5)
        return QUERY_VECTOR

    query_embedder.side_effect = slow_embed
    results: dict[str, int] = {}
    searcher = threading.Thread(
        target=lambda: results.update(status=search(client, {"query": "q"}).status_code)
    )
    searcher.start()
    assert embedding_started.wait(timeout=5)

    storer = threading.Thread(target=real_provider.add_embeddings, args=([],))
    storer.start()
    storer.join(timeout=2)
    stored_while_embedding = not storer.is_alive()

    release_embedding.set()
    searcher.join(timeout=5)
    storer.join(timeout=5)

    assert stored_while_embedding
    assert results["status"] == 200
