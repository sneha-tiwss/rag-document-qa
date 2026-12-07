"""Integration tests: upload real PDFs, then search them through the real retriever.

Only the SentenceTransformer model is replaced, by a keyword-based fake that
produces normalized vectors. Qdrant runs in memory behind the real
QdrantVectorStore, VectorStoreProvider and SemanticRetriever.
"""

from unittest.mock import patch

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.routes.documents import get_vector_store_provider
from app.core.config import get_settings
from app.main import app
from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import EmbeddedChunk, EmbeddingModelLoadError
from app.vector_store.provider import VectorStoreProvider
from app.vector_store.qdrant_vector_store import QdrantVectorStore


UPLOAD_URL = "/api/v1/documents/upload"
TEST_COLLECTION = "search-integration-chunks"
KEYWORDS = ("apple", "banana", "cherry")


class KeywordEmbeddingModel:
    """Fake model: one dimension per keyword plus a small constant, normalized."""

    def __init__(self) -> None:
        self.encoded: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.encoded.append(list(texts))
        vectors = np.array(
            [[text.lower().count(word) for word in KEYWORDS] + [0.1] for text in texts],
            dtype=float,
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", TEST_COLLECTION)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def model():
    fake = KeywordEmbeddingModel()
    with patch("app.services.embeddings.embedding_service.get_embedding_model", return_value=fake):
        yield fake


@pytest.fixture(autouse=True)
def qdrant_client():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name=TEST_COLLECTION)
    provider = VectorStoreProvider(store=store)
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    yield client
    app.dependency_overrides.pop(get_vector_store_provider, None)
    provider.close()
    store.close()
    client.close()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def build_pdf(page_texts: tuple[str, ...]) -> bytes:
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return document.tobytes()
    finally:
        document.close()


def upload(client: TestClient, page_texts: tuple[str, ...], filename: str = "fruit.pdf") -> str:
    response = client.post(
        UPLOAD_URL,
        files={"file": (filename, build_pdf(page_texts), "application/pdf")},
    )
    assert response.status_code == 201, response.text
    return response.json()["document_id"]


def search(client: TestClient, document_id: str, body: dict):
    return client.post(f"/api/v1/documents/{document_id}/search", json=body)


FRUIT_PAGES = ("apple apple apple", "banana banana", "cherry tart")


def test_search_returns_most_relevant_chunk_first_with_scores(client: TestClient) -> None:
    document_id = upload(client, FRUIT_PAGES)

    response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document_id
    assert body["query"] == "banana"
    assert body["result_count"] == 3
    assert body["results"][0]["text"] == "banana banana"
    assert body["results"][0]["page_number"] == 2
    assert body["results"][0]["chunk_index"] == 1
    scores = [result["similarity_score"] for result in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0, abs=0.01)


def test_default_top_k_comes_from_configuration(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "2")
    get_settings.cache_clear()
    document_id = upload(client, FRUIT_PAGES)

    body = search(client, document_id, {"query": "cherry"}).json()

    assert body["result_count"] == 2
    assert body["results"][0]["text"] == "cherry tart"


def test_custom_top_k_limits_results(client: TestClient) -> None:
    document_id = upload(client, FRUIT_PAGES)

    body = search(client, document_id, {"query": "apple", "top_k": 1}).json()

    assert body["result_count"] == 1
    assert body["results"][0]["text"] == "apple apple apple"


def test_metadata_is_preserved_and_no_vectors_or_point_ids_are_returned(
    client: TestClient,
) -> None:
    document_id = upload(client, FRUIT_PAGES, filename="fruits.pdf")

    response = search(client, document_id, {"query": "apple"})

    for result in response.json()["results"]:
        assert set(result) == {"text", "chunk_index", "page_number", "similarity_score", "metadata"}
        assert result["metadata"] == {
            "original_filename": "fruits.pdf",
            "page_number": result["page_number"],
        }
    assert "vector" not in response.text
    for index in range(3):
        assert QdrantVectorStore.point_id(document_id, index) not in response.text


def test_results_never_leak_across_documents(client: TestClient) -> None:
    fruit_id = upload(client, FRUIT_PAGES, filename="fruit.pdf")
    bread_id = upload(client, ("banana bread banana banana", "plain flour"), filename="bread.pdf")

    fruit = search(client, fruit_id, {"query": "banana", "top_k": 50}).json()
    bread = search(client, bread_id, {"query": "banana", "top_k": 50}).json()

    assert {result["text"] for result in fruit["results"]} == set(FRUIT_PAGES)
    assert {result["text"] for result in bread["results"]} == {
        "banana bread banana banana",
        "plain flour",
    }
    assert all(r["metadata"]["original_filename"] == "fruit.pdf" for r in fruit["results"])
    assert all(r["metadata"]["original_filename"] == "bread.pdf" for r in bread["results"])


def test_unknown_document_returns_404_without_embedding_the_query(
    client: TestClient,
    model: KeywordEmbeddingModel,
) -> None:
    upload(client, FRUIT_PAGES)
    encoded_before = len(model.encoded)

    response = search(client, "no-such-document", {"query": "banana"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}
    assert len(model.encoded) == encoded_before


def test_leftover_chunks_of_failed_upload_are_not_searchable(
    client: TestClient,
    qdrant_client: QdrantClient,
    model: KeywordEmbeddingModel,
) -> None:
    upload(client, FRUIT_PAGES)  # a completed document exists in the collection
    # Simulate a failed upload: chunks were written but no completion record.
    store = QdrantVectorStore(client=qdrant_client, collection_name=TEST_COLLECTION)
    leftover = TextChunk("banana leftovers", 0, 1, "doc-failed", {"original_filename": "x.pdf", "page_number": 1})
    store.add_embeddings([EmbeddedChunk(leftover, [0.0, 1.0, 0.0, 0.1])])
    encoded_before = len(model.encoded)

    response = search(client, "doc-failed", {"query": "banana"})

    assert response.status_code == 404
    assert len(model.encoded) == encoded_before


def test_failed_completion_record_makes_upload_unsearchable(
    client: TestClient,
    qdrant_client: QdrantClient,
) -> None:
    with patch.object(QdrantVectorStore, "mark_document_complete", side_effect=RuntimeError("boom")):
        response = client.post(
            UPLOAD_URL,
            files={"file": ("f.pdf", build_pdf(FRUIT_PAGES), "application/pdf")},
        )
    assert response.status_code == 500

    points, _ = qdrant_client.scroll(TEST_COLLECTION, limit=10, with_payload=True)
    orphan_id = points[0].payload["document_id"]

    assert search(client, orphan_id, {"query": "banana"}).status_code == 404


def test_deleted_document_is_no_longer_searchable(
    client: TestClient,
    qdrant_client: QdrantClient,
) -> None:
    document_id = upload(client, FRUIT_PAGES)
    QdrantVectorStore(client=qdrant_client, collection_name=TEST_COLLECTION).delete_document(document_id)

    assert search(client, document_id, {"query": "banana"}).status_code == 404


def test_document_with_no_text_is_searchable_but_empty(
    client: TestClient,
    model: KeywordEmbeddingModel,
) -> None:
    document_id = upload(client, ("", ""), filename="blank.pdf")

    response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 200
    assert response.json() == {
        "document_id": document_id,
        "query": "banana",
        "result_count": 0,
        "results": [],
    }
    assert model.encoded == []


def test_whitespace_query_is_rejected(client: TestClient) -> None:
    document_id = upload(client, FRUIT_PAGES)

    assert search(client, document_id, {"query": "  \t "}).status_code == 422


def test_embedding_model_unavailable_returns_503(client: TestClient) -> None:
    document_id = upload(client, FRUIT_PAGES)

    with patch(
        "app.services.embeddings.embedding_service.get_embedding_model",
        side_effect=EmbeddingModelLoadError("Failed to load embedding model 'private/model' on CPU"),
    ):
        response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Embedding model is currently unavailable"}


def test_qdrant_unavailable_returns_503(client: TestClient, qdrant_client: QdrantClient) -> None:
    document_id = upload(client, FRUIT_PAGES)
    qdrant_client.close()

    response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Vector store is currently unavailable"}


def test_full_app_lifecycle_upload_and_search_on_persistent_storage(tmp_path) -> None:
    """No overrides: the app's own provider stores and searches temporary persistent storage."""

    app.dependency_overrides.pop(get_vector_store_provider, None)

    with TestClient(app) as test_client:
        document_id = upload(test_client, FRUIT_PAGES)
        response = search(test_client, document_id, {"query": "cherry", "top_k": 1})

    assert response.status_code == 200
    assert response.json()["results"][0]["text"] == "cherry tart"



class CommitThenRaiseClient(QdrantClient):
    """Qdrant client whose record writes commit and then raise, like a lost acknowledgement."""

    def upsert(self, collection_name, *args, **kwargs):
        result = super().upsert(collection_name, *args, **kwargs)
        if collection_name.endswith("_documents"):
            raise TimeoutError("write committed but acknowledgement lost")
        return result


class RaiseWithoutCommitClient(QdrantClient):
    """Qdrant client whose record writes fail before anything is written."""

    def upsert(self, collection_name, *args, **kwargs):
        if collection_name.endswith("_documents"):
            raise TimeoutError("write rejected")
        return super().upsert(collection_name, *args, **kwargs)


def use_client(client: QdrantClient) -> VectorStoreProvider:
    provider = VectorStoreProvider(store=QdrantVectorStore(client=client, collection_name=TEST_COLLECTION))
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    return provider


def test_committed_record_after_write_error_gives_success_and_is_searchable(
    client: TestClient,
) -> None:
    provider = use_client(CommitThenRaiseClient(":memory:"))

    document_id = upload(client, FRUIT_PAGES)  # asserts 201
    response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 200
    assert response.json()["results"][0]["text"] == "banana banana"
    provider.close()


def test_uncommitted_record_write_fails_and_is_not_searchable(
    client: TestClient,
) -> None:
    qdrant = RaiseWithoutCommitClient(":memory:")
    provider = use_client(qdrant)

    response = client.post(
        UPLOAD_URL,
        files={"file": ("f.pdf", build_pdf(FRUIT_PAGES), "application/pdf")},
    )

    assert response.status_code == 503
    points, _ = qdrant.scroll(TEST_COLLECTION, limit=10, with_payload=True)
    orphan_id = points[0].payload["document_id"]
    assert search(client, orphan_id, {"query": "banana"}).status_code == 404
    provider.close()


def test_query_embedding_runs_without_the_store_lock(client: TestClient, model) -> None:
    provider = use_client(QdrantClient(":memory:"))
    document_id = upload(client, FRUIT_PAGES)
    lock_states: list[bool] = []
    original_encode = model.encode

    def recording_encode(texts, **kwargs):
        lock_states.append(provider._lock.locked())
        return original_encode(texts, **kwargs)

    model.encode = recording_encode
    response = search(client, document_id, {"query": "banana"})

    assert response.status_code == 200
    assert lock_states == [False]
    provider.close()
