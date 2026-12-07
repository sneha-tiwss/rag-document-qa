"""Unit tests for the PDF document upload API."""

import asyncio
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from unittest.mock import AsyncMock, Mock, patch

from app.api.routes.documents import get_embedding_service, get_vector_store_provider
from app.core.config import get_settings
from app.main import app
from app.services.document_processing.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    ExtractedPage,
    InvalidPDFError,
    PasswordProtectedPDFError,
    PDFExtractionError,
)
from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import (
    EmbeddedChunk,
    EmbeddingEncodingError,
    EmbeddingModelLoadError,
    EmbeddingService,
    InvalidEmbeddingInputError,
)
from app.vector_store.provider import (
    VectorStoreConfigurationError,
    VectorStoreProvider,
    VectorStoreUnavailableError,
)
from app.vector_store.qdrant_vector_store import (
    StoredChunksResult,
    VectorDimensionMismatchError,
    VectorStoreError,
    VectorStoreInputError,
    VectorStoreOperationError,
)


EMBEDDING_DIMENSION = 3


def fake_store(embedded_chunks) -> StoredChunksResult:
    """Report every embedded chunk as stored, like the real vector store."""

    return StoredChunksResult(points_stored=len(list(embedded_chunks)))


def fake_embeddings(chunks: list[TextChunk]) -> list[EmbeddedChunk]:
    """Return one deterministic unit vector per chunk, like the real service."""

    return [
        EmbeddedChunk(chunk=chunk, vector=[1.0, 0.0, 0.0]) for chunk in chunks
    ]


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def isolated_qdrant_storage(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Safety net: any accidental real store opens a temporary folder, never ./data."""

    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "qdrant"))
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def vector_store_provider():
    provider = Mock(spec=VectorStoreProvider)
    provider.add_embeddings.side_effect = fake_store
    app.dependency_overrides[get_vector_store_provider] = lambda: provider
    yield provider
    app.dependency_overrides.pop(get_vector_store_provider, None)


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
    service.generate_embeddings.side_effect = fake_embeddings
    app.dependency_overrides[get_embedding_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_embedding_service, None)


@pytest.fixture(autouse=True)
def mock_extraction():
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[
            ExtractedPage(page_number=1, text="Extracted text"),
        ],
    ):
        yield


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


UPLOAD_URL = "/api/v1/documents/upload"


def upload_pdf(client: TestClient, filename: str = "document.pdf"):
    return client.post(
        UPLOAD_URL,
        files={"file": (filename, b"%PDF-1.7", "application/pdf")},
    )


def set_chunking(monkeypatch: pytest.MonkeyPatch, size: int, overlap: int) -> None:
    monkeypatch.setenv("CHUNK_SIZE", str(size))
    monkeypatch.setenv("CHUNK_OVERLAP", str(overlap))
    get_settings.cache_clear()


def test_successful_pdf_upload(client: TestClient) -> None:
    pdf_bytes = b"%PDF-1.7\nvalid in-memory PDF"

    with patch(
        "app.api.routes.documents.generate_document_id",
        return_value="doc-123",
    ):
        response = client.post(
            UPLOAD_URL,
            files={"file": ("document.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 201
    assert response.json() == {
        "document_id": "doc-123",
        "filename": "document.pdf",
        "content_type": "application/pdf",
        "size_bytes": len(pdf_bytes),
        "page_count": 1,
        "chunk_count": 1,
        "embedding_count": 1,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "stored_chunk_count": 1,
        "pages": [{"page_number": 1, "text": "Extracted text"}],
        "chunks": [
            {
                "text": "Extracted text",
                "chunk_index": 0,
                "page_number": 1,
                "document_id": "doc-123",
                "metadata": {
                    "original_filename": "document.pdf",
                    "page_number": 1,
                },
            }
        ],
        "message": "PDF uploaded, processed and stored successfully",
    }
    assert "vector" not in response.text


def test_each_upload_gets_a_unique_document_id(client: TestClient) -> None:
    first = upload_pdf(client).json()
    second = upload_pdf(client).json()

    assert first["document_id"] != second["document_id"]
    assert first["chunks"][0]["document_id"] == first["document_id"]
    assert second["chunks"][0]["document_id"] == second["document_id"]


def test_generate_document_id_returns_distinct_uuid_strings() -> None:
    from uuid import UUID

    from app.api.routes.documents import generate_document_id

    first, second = generate_document_id(), generate_document_id()

    assert first != second
    assert str(UUID(first)) == first


def test_configured_chunk_size_and_overlap_are_applied(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_chunking(monkeypatch, size=4, overlap=1)

    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[ExtractedPage(page_number=1, text="ABCDEFGHIJ")],
    ):
        body = upload_pdf(client).json()

    assert body["chunk_count"] == 3
    assert [chunk["text"] for chunk in body["chunks"]] == ["ABCD", "DEFG", "GHIJ"]
    assert [chunk["chunk_index"] for chunk in body["chunks"]] == [0, 1, 2]


def test_chunks_keep_page_numbers_global_indexes_and_skip_blank_pages(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_chunking(monkeypatch, size=5, overlap=0)

    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[
            ExtractedPage(page_number=1, text="AAAAABBB"),
            ExtractedPage(page_number=2, text=""),
            ExtractedPage(page_number=3, text="CCC"),
        ],
    ):
        body = upload_pdf(client, filename="report.pdf").json()

    assert body["page_count"] == 3
    assert body["chunk_count"] == 3
    assert [
        (chunk["chunk_index"], chunk["page_number"], chunk["text"])
        for chunk in body["chunks"]
    ] == [(0, 1, "AAAAA"), (1, 1, "BBB"), (2, 3, "CCC")]
    for chunk in body["chunks"]:
        assert chunk["document_id"] == body["document_id"]
        assert chunk["metadata"] == {
            "original_filename": "report.pdf",
            "page_number": chunk["page_number"],
        }


def test_document_with_only_blank_pages_returns_zero_chunks(client: TestClient) -> None:
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[
            ExtractedPage(page_number=1, text=""),
            ExtractedPage(page_number=2, text="   "),
        ],
    ):
        response = upload_pdf(client)

    assert response.status_code == 201
    body = response.json()
    assert body["page_count"] == 2
    assert body["chunk_count"] == 0
    assert body["chunks"] == []
    assert body["document_id"]


def test_chunking_configuration_error_returns_safe_server_error(
    client: TestClient,
) -> None:
    from app.services.document_processing.text_chunker import ChunkingConfigError

    with patch(
        "app.api.routes.documents.chunk_extracted_pages",
        side_effect=ChunkingConfigError("Chunk size must be positive"),
    ):
        response = upload_pdf(client)

    assert response.status_code == 500
    assert response.json()["detail"] == "Document chunking is misconfigured on the server"


def test_unexpected_chunking_failure_returns_safe_server_error(
    client: TestClient,
) -> None:
    with patch(
        "app.api.routes.documents.chunk_extracted_pages",
        side_effect=RuntimeError("internal chunker detail"),
    ):
        response = upload_pdf(client)

    assert response.status_code == 500
    assert response.json()["detail"] == "Unexpected document processing failure"


def test_chunker_receives_extracted_pages_document_id_and_filename(
    client: TestClient,
) -> None:
    pages = [ExtractedPage(page_number=1, text="Extracted text")]

    with (
        patch("app.api.routes.documents.extract_pdf_text", return_value=pages),
        patch(
            "app.api.routes.documents.generate_document_id",
            return_value="doc-xyz",
        ),
        patch(
            "app.api.routes.documents.chunk_extracted_pages",
            return_value=[],
        ) as chunker,
    ):
        response = upload_pdf(client, filename="input.pdf")

    assert response.status_code == 201
    chunker.assert_called_once_with(
        pages,
        document_id="doc-xyz",
        original_filename="input.pdf",
    )


def test_additional_chunk_metadata_keys_are_preserved(client: TestClient) -> None:
    from app.services.document_processing.text_chunker import TextChunk

    metadata = {
        "original_filename": "input.pdf",
        "page_number": 2,
        "section": "Introduction",
        "tags": ["overview", "draft"],
    }
    chunk = TextChunk(
        text="Chunk text",
        chunk_index=0,
        page_number=2,
        document_id="doc-meta",
        metadata=metadata,
    )

    with patch(
        "app.api.routes.documents.chunk_extracted_pages",
        return_value=[chunk],
    ):
        response = upload_pdf(client, filename="input.pdf")

    assert response.status_code == 201
    assert response.json()["chunks"] == [
        {
            "text": "Chunk text",
            "chunk_index": 0,
            "page_number": 2,
            "document_id": "doc-meta",
            "metadata": {
                "original_filename": "input.pdf",
                "page_number": 2,
                "section": "Introduction",
                "tags": ["overview", "draft"],
            },
        }
    ]


def test_missing_file_is_rejected(client: TestClient) -> None:
    response = client.post("/api/v1/documents/upload")

    assert response.status_code == 400
    assert "required" in response.json()["detail"].lower()


def test_missing_filename_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("   ", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 400
    assert "filename" in response.json()["detail"].lower()


def test_empty_file_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_incorrect_content_type_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("document.pdf", b"%PDF-1.7", "text/plain")},
    )

    assert response.status_code == 415
    assert "pdf" in response.json()["detail"].lower()


def test_incorrect_pdf_signature_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("document.pdf", b"NOT-A-PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert "pdf" in response.json()["detail"].lower()


def test_file_larger_than_configured_max_is_rejected(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "20")
    get_settings.cache_clear()

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("large.pdf", b"%PDF-" + b"x" * 16, "application/pdf")},
    )

    assert response.status_code == 413
    assert "maximum upload size" in response.json()["detail"].lower()


def test_exact_maximum_size_is_accepted(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "20")
    get_settings.cache_clear()

    pdf_bytes = b"%PDF-" + b"x" * 15
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("boundary.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    assert response.json()["size_bytes"] == 20


def test_app_uses_configured_title_and_prefix(client: TestClient) -> None:
    settings = get_settings()

    assert client.app.title == settings.app_name

    response = client.post(
        f"{settings.api_prefix}/documents/upload",
        files={"file": ("configured-prefix.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 201


@pytest.mark.parametrize(
    "extraction_error",
    (
        InvalidPDFError("Invalid PDF"),
        CorruptedPDFError("Corrupted PDF"),
        EmptyPDFError("Empty PDF"),
        PasswordProtectedPDFError("Password protected PDF"),
        PDFExtractionError("PDF extraction failed"),
    ),
)
def test_extraction_errors_return_bad_request(
    client: TestClient,
    extraction_error: PDFExtractionError,
) -> None:
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        side_effect=extraction_error,
    ):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("document.pdf", b"%PDF-1.7", "application/pdf")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == str(extraction_error)


def test_unexpected_extraction_failure_returns_internal_server_error(
    client: TestClient,
) -> None:
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        side_effect=RuntimeError("unexpected"),
    ):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("document.pdf", b"%PDF-1.7", "application/pdf")},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Unexpected PDF extraction failure"


def make_upload() -> tuple[BytesIO, UploadFile]:
    file_stream = BytesIO(b"%PDF-1.7")
    upload = UploadFile(
        file=file_stream,
        filename="document.pdf",
        headers=Headers({"content-type": "application/pdf"}),
    )
    return file_stream, upload


def test_uploaded_file_is_closed_after_success(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()

    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[ExtractedPage(page_number=1, text="Text")],
    ):
        result = asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert result.embedding_count == 1
    assert result.stored_chunk_count == 1
    assert file_stream.closed


def test_uploaded_file_is_closed_after_extraction_failure(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()

    with patch(
        "app.api.routes.documents.extract_pdf_text",
        side_effect=CorruptedPDFError("Corrupted PDF"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Corrupted PDF"
    assert file_stream.closed


def test_uploaded_file_is_closed_after_chunking_failure(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()

    with patch(
        "app.api.routes.documents.chunk_extracted_pages",
        side_effect=RuntimeError("chunker failed"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert exc_info.value.status_code == 500
    assert file_stream.closed


def test_uploaded_file_is_closed_after_embedding_failure(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()
    embedding_service.generate_embeddings.side_effect = EmbeddingEncodingError("boom")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert exc_info.value.status_code == 500
    assert file_stream.closed


def test_extraction_embedding_and_storage_run_in_threadpool(
    client: TestClient,
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes import documents

    pdf_bytes = b"%PDF-1.7\nthreadpool"

    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    threadpool = AsyncMock(side_effect=run_inline)

    with patch("app.api.routes.documents.run_in_threadpool", threadpool):
        response = client.post(
            UPLOAD_URL,
            files={"file": ("document.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 201
    assert threadpool.await_count == 4
    extraction_call, embedding_call, storage_call, record_call = threadpool.await_args_list
    assert extraction_call.args == (documents.extract_pdf_text, pdf_bytes)
    assert embedding_call.args[0] == embedding_service.generate_embeddings
    assert [chunk.text for chunk in embedding_call.args[1]] == ["Extracted text"]
    assert storage_call.args[0] == vector_store_provider.add_embeddings
    assert [item.chunk.text for item in storage_call.args[1]] == ["Extracted text"]
    assert record_call.args[0] == vector_store_provider.mark_document_complete
    assert record_call.args[2:] == (1, "document.pdf")


# --- Embedding integration -------------------------------------------------


def test_multiple_chunks_are_embedded_with_count_and_dimension(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    embedding_service: Mock,
) -> None:
    set_chunking(monkeypatch, size=5, overlap=0)

    with (
        patch(
            "app.api.routes.documents.extract_pdf_text",
            return_value=[
                ExtractedPage(page_number=1, text="AAAAABBBBB"),
                ExtractedPage(page_number=2, text="CCC"),
            ],
        ),
        patch(
            "app.api.routes.documents.generate_document_id",
            return_value="doc-embed",
        ),
    ):
        response = upload_pdf(client, filename="multi.pdf")

    assert response.status_code == 201
    body = response.json()
    assert body["chunk_count"] == 3
    assert body["embedding_count"] == 3
    assert body["embedding_dimension"] == EMBEDDING_DIMENSION

    embedding_service.generate_embeddings.assert_called_once()
    (sent_chunks,) = embedding_service.generate_embeddings.call_args.args
    assert [
        (chunk.chunk_index, chunk.page_number, chunk.document_id, chunk.text)
        for chunk in sent_chunks
    ] == [
        (0, 1, "doc-embed", "AAAAA"),
        (1, 1, "doc-embed", "BBBBB"),
        (2, 2, "doc-embed", "CCC"),
    ]
    assert all(
        chunk.metadata == {"original_filename": "multi.pdf", "page_number": chunk.page_number}
        for chunk in sent_chunks
    )


def test_embed_chunks_keeps_chunks_associated_with_their_vectors() -> None:
    from app.api.routes.documents import embed_chunks

    chunks = [
        TextChunk(
            text=f"chunk {index}",
            chunk_index=index,
            page_number=1,
            document_id="doc-assoc",
            metadata={"original_filename": "a.pdf", "page_number": 1, "section": "S"},
        )
        for index in range(3)
    ]
    service = Mock(spec=EmbeddingService)
    service.generate_embeddings.side_effect = lambda items: [
        EmbeddedChunk(chunk=chunk, vector=[float(chunk.chunk_index), 1.0])
        for chunk in items
    ]

    embedded = asyncio.run(embed_chunks(service, chunks))

    assert [item.chunk for item in embedded] == chunks
    assert [item.vector for item in embedded] == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    assert all(item.chunk.document_id == "doc-assoc" for item in embedded)
    assert embedded[0].chunk.metadata["section"] == "S"


def test_zero_chunk_document_skips_embedding_service(
    client: TestClient,
    embedding_service: Mock,
) -> None:
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[ExtractedPage(page_number=1, text="  ")],
    ):
        response = upload_pdf(client)

    assert response.status_code == 201
    body = response.json()
    assert body["chunk_count"] == 0
    assert body["embedding_count"] == 0
    assert body["embedding_dimension"] is None
    embedding_service.generate_embeddings.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(
            EmbeddingModelLoadError("Failed to load embedding model 'secret/model' on CPU"),
            503,
            "Embedding model is currently unavailable",
            id="model-load",
        ),
        pytest.param(
            EmbeddingEncodingError("Embedding count mismatch: expected 1, got 2"),
            500,
            "Failed to generate document embeddings",
            id="encoding",
        ),
        pytest.param(
            InvalidEmbeddingInputError("Every TextChunk must contain non-empty text"),
            500,
            "Document chunks could not be prepared for embedding",
            id="invalid-input",
        ),
        pytest.param(
            RuntimeError("internal embedding detail"),
            500,
            "Unexpected embedding generation failure",
            id="unexpected",
        ),
    ),
)
def test_embedding_errors_return_safe_server_errors(
    client: TestClient,
    embedding_service: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    embedding_service.generate_embeddings.side_effect = error

    response = upload_pdf(client)

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


@pytest.mark.parametrize(
    "bad_output",
    (
        pytest.param(lambda chunks: [], id="too-few"),
        pytest.param(lambda chunks: fake_embeddings(chunks) * 2, id="too-many"),
        pytest.param(
            lambda chunks: [
                EmbeddedChunk(chunk=chunk, vector=[1.0] * (index + 1))
                for index, chunk in enumerate(chunks)
            ],
            id="inconsistent-dimension",
        ),
        pytest.param(
            lambda chunks: [
                EmbeddedChunk(chunk=chunk, vector=[1.0]) for chunk in reversed(chunks)
            ],
            id="reordered",
        ),
    ),
)
def test_mismatched_embedding_output_returns_server_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    embedding_service: Mock,
    bad_output,
) -> None:
    set_chunking(monkeypatch, size=3, overlap=0)
    embedding_service.generate_embeddings.side_effect = bad_output

    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[ExtractedPage(page_number=1, text="AAABBB")],
    ):
        response = upload_pdf(client)

    assert response.status_code == 500
    assert response.json() == {"detail": "Unexpected embedding generation failure"}


def test_default_dependency_creates_embedding_service_without_loading_model() -> None:
    service = get_embedding_service()

    assert isinstance(service, EmbeddingService)


def test_uploaded_file_is_closed_after_storage_failure(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()
    vector_store_provider.add_embeddings.side_effect = VectorStoreOperationError("disk")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert exc_info.value.status_code == 503
    assert file_stream.closed


# --- Qdrant storage ----------------------------------------------------------


def test_embedded_chunks_are_stored_with_their_document_and_chunk_data(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    vector_store_provider: Mock,
) -> None:
    set_chunking(monkeypatch, size=5, overlap=0)

    with (
        patch(
            "app.api.routes.documents.extract_pdf_text",
            return_value=[
                ExtractedPage(page_number=1, text="AAAAABBBBB"),
                ExtractedPage(page_number=2, text=""),
                ExtractedPage(page_number=3, text="CCC"),
            ],
        ),
        patch(
            "app.api.routes.documents.generate_document_id",
            return_value="doc-store",
        ),
    ):
        response = upload_pdf(client, filename="stored.pdf")

    assert response.status_code == 201
    body = response.json()
    assert body["chunk_count"] == body["embedding_count"] == body["stored_chunk_count"] == 3
    assert "vector" not in response.text
    assert "point" not in response.text

    vector_store_provider.add_embeddings.assert_called_once()
    (stored,) = vector_store_provider.add_embeddings.call_args.args
    assert all(isinstance(item, EmbeddedChunk) for item in stored)
    assert [
        (item.chunk.chunk_index, item.chunk.page_number, item.chunk.document_id, item.chunk.text)
        for item in stored
    ] == [
        (0, 1, "doc-store", "AAAAA"),
        (1, 1, "doc-store", "BBBBB"),
        (2, 3, "doc-store", "CCC"),
    ]
    assert [item.chunk.metadata for item in stored] == [
        {"original_filename": "stored.pdf", "page_number": 1},
        {"original_filename": "stored.pdf", "page_number": 1},
        {"original_filename": "stored.pdf", "page_number": 3},
    ]
    assert all(len(item.vector) == EMBEDDING_DIMENSION for item in stored)


def test_storage_receives_exact_embedding_service_output(
    client: TestClient,
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    produced: list[list[EmbeddedChunk]] = []

    def record(chunks):
        result = fake_embeddings(chunks)
        produced.append(result)
        return result

    embedding_service.generate_embeddings.side_effect = record

    response = upload_pdf(client)

    assert response.status_code == 201
    (stored,) = vector_store_provider.add_embeddings.call_args.args
    assert stored is produced[0]


def test_zero_chunk_document_skips_embedding_and_storage(
    client: TestClient,
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    with patch(
        "app.api.routes.documents.extract_pdf_text",
        return_value=[ExtractedPage(page_number=1, text=""), ExtractedPage(page_number=2, text=" ")],
    ):
        response = upload_pdf(client)

    assert response.status_code == 201
    body = response.json()
    assert (body["chunk_count"], body["embedding_count"], body["stored_chunk_count"]) == (0, 0, 0)
    embedding_service.generate_embeddings.assert_not_called()
    vector_store_provider.add_embeddings.assert_not_called()


def test_storage_is_not_attempted_when_embedding_fails(
    client: TestClient,
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    embedding_service.generate_embeddings.side_effect = EmbeddingEncodingError("boom")

    response = upload_pdf(client)

    assert response.status_code == 500
    vector_store_provider.add_embeddings.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(
            VectorStoreConfigurationError("Invalid vector store configuration"),
            500,
            "Vector store is misconfigured on the server",
            id="configuration",
        ),
        pytest.param(
            VectorDimensionMismatchError("Collection 'rag_documents' has vector dimension 768"),
            500,
            "Vector store is misconfigured on the server",
            id="dimension-mismatch",
        ),
        pytest.param(
            VectorStoreUnavailableError("Failed to open the vector store"),
            503,
            "Vector store is currently unavailable",
            id="cannot-open",
        ),
        pytest.param(
            VectorStoreOperationError("Failed to store embeddings in collection 'rag_documents'"),
            503,
            "Vector store is currently unavailable",
            id="operation",
        ),
        pytest.param(
            VectorStoreError("Qdrant vector store has been closed"),
            503,
            "Vector store is currently unavailable",
            id="closed",
        ),
        pytest.param(
            VectorStoreInputError("Chunk text must be non-empty"),
            500,
            "Embedded chunks could not be prepared for storage",
            id="invalid-input",
        ),
        pytest.param(
            RuntimeError("/secret/path/qdrant exploded"),
            500,
            "Unexpected vector storage failure",
            id="unexpected",
        ),
    ),
)
def test_storage_errors_return_safe_responses(
    client: TestClient,
    vector_store_provider: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    vector_store_provider.add_embeddings.side_effect = error

    response = upload_pdf(client)

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


@pytest.mark.parametrize(
    "bad_result",
    (
        pytest.param(StoredChunksResult(points_stored=0), id="fewer-stored"),
        pytest.param(StoredChunksResult(points_stored=5), id="more-stored"),
        pytest.param(None, id="none"),
        pytest.param(1, id="wrong-type"),
    ),
)
def test_invalid_storage_result_is_not_reported_as_success(
    client: TestClient,
    vector_store_provider: Mock,
    bad_result,
) -> None:
    vector_store_provider.add_embeddings.side_effect = None
    vector_store_provider.add_embeddings.return_value = bad_result

    response = upload_pdf(client)

    assert response.status_code == 500
    assert response.json() == {"detail": "Unexpected vector storage failure"}


def test_app_lifespan_provides_and_closes_shared_provider() -> None:
    app.dependency_overrides.pop(get_vector_store_provider, None)

    with TestClient(app) as test_client:
        provider = test_client.app.state.vector_store_provider
        assert isinstance(provider, VectorStoreProvider)

    with pytest.raises(VectorStoreUnavailableError):
        provider.add_embeddings([])



# --- Completion record ---------------------------------------------------------


def test_completion_record_is_written_after_storage(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    order: list[str] = []
    vector_store_provider.add_embeddings.side_effect = lambda items: (
        order.append("store") or fake_store(items)
    )
    vector_store_provider.mark_document_complete.side_effect = lambda *args: order.append("record")

    with patch("app.api.routes.documents.generate_document_id", return_value="doc-rec"):
        response = upload_pdf(client, filename="record.pdf")

    assert response.status_code == 201
    assert order == ["store", "record"]
    vector_store_provider.mark_document_complete.assert_called_once_with("doc-rec", 1, "record.pdf")


def test_zero_chunk_document_still_gets_completion_record(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    with (
        patch(
            "app.api.routes.documents.extract_pdf_text",
            return_value=[ExtractedPage(page_number=1, text="")],
        ),
        patch("app.api.routes.documents.generate_document_id", return_value="doc-empty"),
    ):
        response = upload_pdf(client, filename="empty.pdf")

    assert response.status_code == 201
    vector_store_provider.add_embeddings.assert_not_called()
    vector_store_provider.mark_document_complete.assert_called_once_with("doc-empty", 0, "empty.pdf")


def test_completion_record_is_not_written_when_storage_fails(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    vector_store_provider.add_embeddings.side_effect = VectorStoreOperationError("disk")

    response = upload_pdf(client)

    assert response.status_code == 503
    vector_store_provider.mark_document_complete.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    (
        pytest.param(VectorStoreOperationError("write"), 503, "Vector store is currently unavailable", id="operation"),
        pytest.param(VectorStoreInputError("bad"), 500, "Document record could not be prepared for storage", id="input"),
        pytest.param(RuntimeError("/internal"), 500, "Unexpected vector storage failure", id="unexpected"),
    ),
)
def test_completion_record_failure_fails_the_upload(
    client: TestClient,
    vector_store_provider: Mock,
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    vector_store_provider.mark_document_complete.side_effect = error

    response = upload_pdf(client)

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


def test_uploaded_file_is_closed_after_completion_record_failure(
    embedding_service: Mock,
    vector_store_provider: Mock,
) -> None:
    from app.api.routes.documents import upload_document

    file_stream, upload = make_upload()
    vector_store_provider.mark_document_complete.side_effect = VectorStoreOperationError("x")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(upload_document(upload, embedding_service, vector_store_provider))

    assert exc_info.value.status_code == 503
    assert file_stream.closed


# --- Ambiguous completion-record writes ------------------------------------------


def test_record_write_error_with_committed_record_is_a_success(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    from app.vector_store.qdrant_vector_store import DocumentRecord

    vector_store_provider.mark_document_complete.side_effect = VectorStoreOperationError("ack lost")
    vector_store_provider.get_document_record.return_value = DocumentRecord("doc-ok", 1, "a.pdf")

    with patch("app.api.routes.documents.generate_document_id", return_value="doc-ok"):
        response = upload_pdf(client, filename="a.pdf")

    assert response.status_code == 201
    assert response.json()["document_id"] == "doc-ok"
    vector_store_provider.get_document_record.assert_called_once_with("doc-ok")


def test_record_write_error_without_committed_record_fails(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    vector_store_provider.mark_document_complete.side_effect = VectorStoreOperationError("write failed")
    vector_store_provider.get_document_record.return_value = None

    response = upload_pdf(client)

    assert response.status_code == 503
    assert response.json() == {"detail": "Vector store is currently unavailable"}


def test_record_write_error_with_mismatched_record_fails(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    from app.vector_store.qdrant_vector_store import DocumentRecord

    vector_store_provider.mark_document_complete.side_effect = VectorStoreOperationError("x")
    vector_store_provider.get_document_record.return_value = DocumentRecord("doc-m", 99, "other.pdf")

    with patch("app.api.routes.documents.generate_document_id", return_value="doc-m"):
        response = upload_pdf(client)

    assert response.status_code == 503


def test_unverifiable_record_write_fails_and_is_logged_as_critical(
    client: TestClient,
    vector_store_provider: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    vector_store_provider.mark_document_complete.side_effect = RuntimeError("write failed")
    vector_store_provider.get_document_record.side_effect = VectorStoreOperationError("read failed")

    with patch("app.api.routes.documents.generate_document_id", return_value="doc-unknown"):
        with caplog.at_level("CRITICAL", logger="app.api.routes.documents"):
            response = upload_pdf(client)

    assert response.status_code == 500
    assert response.json() == {"detail": "Unexpected vector storage failure"}
    assert any(
        record.levelname == "CRITICAL" and "doc-unknown" in record.getMessage()
        for record in caplog.records
    )


def test_successful_record_write_is_not_read_back(
    client: TestClient,
    vector_store_provider: Mock,
) -> None:
    response = upload_pdf(client)

    assert response.status_code == 201
    vector_store_provider.get_document_record.assert_not_called()
