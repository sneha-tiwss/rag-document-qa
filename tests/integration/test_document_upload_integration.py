"""Integration tests for the PDF document upload HTTP endpoint."""

from unittest.mock import patch
from uuid import UUID

import numpy as np
import pytest
import pymupdf
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.routes.documents import get_vector_store_provider
from app.core.config import get_settings
from app.main import app
from app.services.embeddings.embedding_service import EmbeddingModelLoadError
from app.vector_store.provider import VectorStoreProvider
from app.vector_store.qdrant_vector_store import QdrantVectorStore


UPLOAD_URL = "/api/v1/documents/upload"


TEST_COLLECTION = "integration-test-chunks"


@pytest.fixture(autouse=True)
def clear_settings_cache(tmp_path, monkeypatch: pytest.MonkeyPatch):
    # Any store opened from settings uses a temporary folder, never ./data.
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", TEST_COLLECTION)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def qdrant_client():
    """Real Qdrant (in memory) behind the real QdrantVectorStore and provider."""

    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name=TEST_COLLECTION)
    provider = VectorStoreProvider(store=store)
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    yield client
    app.dependency_overrides.pop(get_vector_store_provider, None)
    provider.close()
    store.close()
    client.close()


def stored_points(client: QdrantClient) -> list:
    if not client.collection_exists(TEST_COLLECTION):
        return []
    points, _ = client.scroll(TEST_COLLECTION, limit=100, with_payload=True, with_vectors=True)
    return sorted(points, key=lambda point: point.payload["chunk_index"])


FAKE_EMBEDDING_DIMENSION = 4


class FakeEmbeddingModel:
    """Stand-in for SentenceTransformer: no download, deterministic unit vectors."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict]] = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        vectors = np.zeros((len(texts), FAKE_EMBEDDING_DIMENSION))
        vectors[:, 0] = 1.0
        return vectors


@pytest.fixture(autouse=True)
def fake_embedding_model():
    """Patch only the model loader; the real EmbeddingService still runs."""

    model = FakeEmbeddingModel()
    with patch(
        "app.services.embeddings.embedding_service.get_embedding_model",
        return_value=model,
    ):
        yield model


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


PAGE_TEXTS = ("First page of the integration PDF", "Second page content", "")


def build_pdf(page_texts: tuple[str, ...], **save_options) -> bytes:
    """Build a real PDF in memory with one page per entry in ``page_texts``."""

    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return document.tobytes(**save_options)
    finally:
        document.close()


def test_successful_pdf_upload_through_configured_prefix(
    client: TestClient,
    fake_embedding_model: FakeEmbeddingModel,
    qdrant_client: QdrantClient,
) -> None:
    pdf_bytes = build_pdf(PAGE_TEXTS)

    response = client.post(
        UPLOAD_URL,
        files={"file": ("integration.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    document_id = body["document_id"]
    assert UUID(document_id)

    def expected_chunk(index: int, page_number: int) -> dict:
        return {
            "text": PAGE_TEXTS[page_number - 1],
            "chunk_index": index,
            "page_number": page_number,
            "document_id": document_id,
            "metadata": {
                "original_filename": "integration.pdf",
                "page_number": page_number,
            },
        }

    assert body == {
        "document_id": document_id,
        "filename": "integration.pdf",
        "content_type": "application/pdf",
        "size_bytes": len(pdf_bytes),
        "page_count": 3,
        "chunk_count": 2,
        "embedding_count": 2,
        "embedding_dimension": FAKE_EMBEDDING_DIMENSION,
        "stored_chunk_count": 2,
        "pages": [
            {"page_number": 1, "text": PAGE_TEXTS[0]},
            {"page_number": 2, "text": PAGE_TEXTS[1]},
            {"page_number": 3, "text": ""},
        ],
        "chunks": [expected_chunk(0, 1), expected_chunk(1, 2)],
        "message": "PDF uploaded, processed and stored successfully",
    }

    # The chunks really are in Qdrant, with the payload the store defines.
    points = stored_points(qdrant_client)
    assert [point.payload for point in points] == [
        {
            "text": PAGE_TEXTS[0],
            "document_id": document_id,
            "chunk_index": 0,
            "page_number": 1,
            "metadata": {"original_filename": "integration.pdf", "page_number": 1},
        },
        {
            "text": PAGE_TEXTS[1],
            "document_id": document_id,
            "chunk_index": 1,
            "page_number": 2,
            "metadata": {"original_filename": "integration.pdf", "page_number": 2},
        },
    ]
    assert [str(point.id) for point in points] == [
        QdrantVectorStore.point_id(document_id, 0),
        QdrantVectorStore.point_id(document_id, 1),
    ]
    assert all(len(point.vector) == FAKE_EMBEDDING_DIMENSION for point in points)

    # The completion record marks the document as searchable.
    store = QdrantVectorStore(client=qdrant_client, collection_name=TEST_COLLECTION)
    record = store.get_document_record(document_id)
    assert (record.chunk_count, record.original_filename) == (2, "integration.pdf")

    # The real service sent each chunk's text once, with normalization on.
    assert len(fake_embedding_model.calls) == 1
    texts, options = fake_embedding_model.calls[0]
    assert texts == [PAGE_TEXTS[0], PAGE_TEXTS[1]]
    assert options["normalize_embeddings"] is True


def test_repeated_upload_of_same_pdf_gets_new_document_id(
    client: TestClient,
    qdrant_client: QdrantClient,
) -> None:
    pdf_bytes = build_pdf(PAGE_TEXTS)
    files = {"file": ("same.pdf", pdf_bytes, "application/pdf")}

    first = client.post(UPLOAD_URL, files=files).json()
    second = client.post(UPLOAD_URL, files=files).json()

    assert first["document_id"] != second["document_id"]
    assert [chunk["text"] for chunk in first["chunks"]] == [
        chunk["text"] for chunk in second["chunks"]
    ]
    # Both uploads are stored separately; the second does not overwrite the first.
    points = stored_points(qdrant_client)
    assert len(points) == 4
    assert {point.payload["document_id"] for point in points} == {
        first["document_id"],
        second["document_id"],
    }


def test_configured_chunk_size_and_overlap_apply_to_real_pdf(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "10")
    monkeypatch.setenv("CHUNK_OVERLAP", "3")
    get_settings.cache_clear()

    pdf_bytes = build_pdf(("ABCDEFGHIJKLMNOPQRST", "", "short"))

    response = client.post(
        UPLOAD_URL,
        files={"file": ("chunked.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["chunk_count"] == 4
    assert body["embedding_count"] == 4
    assert body["stored_chunk_count"] == 4
    assert [
        (chunk["chunk_index"], chunk["page_number"], chunk["text"])
        for chunk in body["chunks"]
    ] == [
        (0, 1, "ABCDEFGHIJ"),
        (1, 1, "HIJKLMNOPQ"),
        (2, 1, "OPQRST"),
        (3, 3, "short"),
    ]


def test_pdf_with_only_blank_pages_returns_zero_chunks(
    client: TestClient,
    fake_embedding_model: FakeEmbeddingModel,
    qdrant_client: QdrantClient,
) -> None:
    pdf_bytes = build_pdf(("", ""))

    response = client.post(
        UPLOAD_URL,
        files={"file": ("blank.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["page_count"] == 2
    assert body["chunk_count"] == 0
    assert body["chunks"] == []
    assert body["embedding_count"] == 0
    assert body["embedding_dimension"] is None
    assert UUID(body["document_id"])
    assert fake_embedding_model.calls == []
    assert body["stored_chunk_count"] == 0
    assert not qdrant_client.collection_exists(TEST_COLLECTION)


def test_embedding_model_load_failure_returns_service_unavailable(
    client: TestClient,
) -> None:
    with patch(
        "app.services.embeddings.embedding_service.get_embedding_model",
        side_effect=EmbeddingModelLoadError(
            "Failed to load embedding model 'private/model' on CPU"
        ),
    ):
        response = client.post(
            UPLOAD_URL,
            files={"file": ("model.pdf", build_pdf(PAGE_TEXTS), "application/pdf")},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "Embedding model is currently unavailable"}


def test_password_protected_pdf_returns_bad_request(client: TestClient) -> None:
    pdf_bytes = build_pdf(
        ("Secret",),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user-secret",
        owner_pw="owner-secret",
    )

    response = client.post(
        UPLOAD_URL,
        files={"file": ("locked.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert "password-protected" in response.json()["detail"]


def test_pdf_signature_without_valid_structure_returns_bad_request(
    client: TestClient,
) -> None:
    response = client.post(
        UPLOAD_URL,
        files={
            "file": (
                "broken.pdf",
                b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400


def test_missing_file_returns_bad_request(client: TestClient) -> None:
    response = client.post(UPLOAD_URL)

    assert response.status_code == 400
    assert "required" in response.json()["detail"].lower()


def test_empty_file_returns_bad_request(client: TestClient) -> None:
    response = client.post(
        UPLOAD_URL,
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_invalid_pdf_signature_returns_bad_request(client: TestClient) -> None:
    response = client.post(
        UPLOAD_URL,
        files={"file": ("not-pdf.pdf", b"plain text", "application/pdf")},
    )

    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]


def test_incorrect_content_type_returns_unsupported_media_type(client: TestClient) -> None:
    response = client.post(
        UPLOAD_URL,
        files={"file": ("document.pdf", b"%PDF-1.7", "text/plain")},
    )

    assert response.status_code == 415
    assert "PDF" in response.json()["detail"]


def test_file_exceeding_configured_limit_returns_payload_too_large(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "20")
    get_settings.cache_clear()

    response = client.post(
        UPLOAD_URL,
        files={
            "file": (
                "too-large.pdf",
                b"%PDF-" + b"x" * 16,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert "maximum upload size" in response.json()["detail"].lower()


def test_storage_failure_is_not_reported_as_success(
    client: TestClient,
    qdrant_client: QdrantClient,
) -> None:
    # Closing the store's client makes the real Qdrant upsert fail.
    qdrant_client.close()

    response = client.post(
        UPLOAD_URL,
        files={"file": ("fail.pdf", build_pdf(PAGE_TEXTS), "application/pdf")},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Vector store is currently unavailable"}


def test_failed_completion_record_leaves_document_unsearchable(
    client: TestClient,
    qdrant_client: QdrantClient,
) -> None:
    with patch.object(
        QdrantVectorStore,
        "mark_document_complete",
        side_effect=RuntimeError("record write failed"),
    ):
        response = client.post(
            UPLOAD_URL,
            files={"file": ("partial.pdf", build_pdf(PAGE_TEXTS), "application/pdf")},
        )

    assert response.status_code == 500
    points = stored_points(qdrant_client)
    assert len(points) == 2  # chunks were written ...
    store = QdrantVectorStore(client=qdrant_client, collection_name=TEST_COLLECTION)
    leftover_id = points[0].payload["document_id"]
    assert store.get_document_record(leftover_id) is None  # ... but never marked complete


def test_full_app_lifecycle_stores_to_configured_path_and_releases_it(
    tmp_path,
) -> None:
    """No overrides: the app's own provider opens, stores and closes real storage."""

    app.dependency_overrides.pop(get_vector_store_provider, None)
    storage_path = str(tmp_path / "qdrant")

    with TestClient(app) as test_client:
        response = test_client.post(
            UPLOAD_URL,
            files={"file": ("lifecycle.pdf", build_pdf(PAGE_TEXTS), "application/pdf")},
        )
        assert response.status_code == 201
        document_id = response.json()["document_id"]
        assert response.json()["stored_chunk_count"] == 2

    # After shutdown the folder is unlocked and the data persisted.
    with QdrantVectorStore(storage_path=storage_path, collection_name=TEST_COLLECTION) as store:
        points, _ = store.client.scroll(TEST_COLLECTION, limit=10, with_payload=True)
        assert len(points) == 2
        assert {point.payload["document_id"] for point in points} == {document_id}
