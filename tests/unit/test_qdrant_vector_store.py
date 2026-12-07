"""Unit tests for the local Qdrant vector store."""

from unittest.mock import Mock, patch

from qdrant_client import QdrantClient
from qdrant_client import models
import pytest

from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import EmbeddedChunk
from app.vector_store.qdrant_vector_store import (
    QdrantVectorStore,
    VectorDimensionMismatchError,
    VectorStoreInputError,
    VectorStoreOperationError,
    VectorStoreError,
)


def make_embedded_chunk(
    document_id: str = "doc-1",
    chunk_index: int = 0,
    page_number: int = 1,
    text: str = "First chunk",
    vector: list[object] | None = None,
) -> EmbeddedChunk:
    chunk = TextChunk(
        text=text,
        chunk_index=chunk_index,
        page_number=page_number,
        document_id=document_id,
        metadata={"original_filename": "sample.pdf", "page_number": page_number},
    )
    if vector is None:
        vector = [1.0, 0.0, 0.0]
    return EmbeddedChunk(chunk=chunk, vector=vector)  # type: ignore[arg-type]


@pytest.fixture
def memory_store():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client=client,
        collection_name="test_documents",
    )
    yield store
    store.close()
    client.close()


def test_collection_creation_uses_configured_name_and_cosine(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk()])

    assert memory_store.client.collection_exists("test_documents")
    info = memory_store.client.get_collection("test_documents")
    vectors = info.config.params.vectors
    assert vectors.size == 3
    assert vectors.distance == models.Distance.COSINE


def test_vector_dimension_is_derived_from_embeddings(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk(vector=[0.1, 0.2])])

    info = memory_store.client.get_collection("test_documents")
    assert info.config.params.vectors.size == 2


def test_add_one_and_multiple_embedded_chunks(memory_store) -> None:
    one = memory_store.add_embeddings([make_embedded_chunk(text="One")])
    many = memory_store.add_embeddings([
        make_embedded_chunk(chunk_index=1, text="Two", vector=[0.0, 1.0, 0.0]),
        make_embedded_chunk(chunk_index=2, text="Three", vector=[0.0, 0.0, 1.0]),
    ])

    assert one.points_stored == 1
    assert many.points_stored == 2
    assert memory_store.client.count("test_documents", exact=True).count == 3


def test_payload_preserves_text_document_chunk_page_and_metadata(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk(text="Payload text", chunk_index=4, page_number=7)])

    records, _ = memory_store.client.scroll("test_documents", with_payload=True, limit=10)
    payload = records[0].payload

    assert payload["text"] == "Payload text"
    assert payload["document_id"] == "doc-1"
    assert payload["chunk_index"] == 4
    assert payload["page_number"] == 7
    assert payload["metadata"]["original_filename"] == "sample.pdf"


def test_deterministic_point_ids_and_repeated_upsert_do_not_duplicate(memory_store) -> None:
    item = make_embedded_chunk(text="Original")

    memory_store.add_embeddings([item])
    memory_store.add_embeddings([make_embedded_chunk(text="Updated")])

    points, _ = memory_store.client.scroll("test_documents", with_payload=True, limit=10)
    assert len(points) == 1
    assert points[0].payload["text"] == "Updated"


def test_empty_input_does_not_create_collection(memory_store) -> None:
    result = memory_store.add_embeddings([])

    assert result.points_stored == 0
    assert not memory_store.client.collection_exists("test_documents")


@pytest.mark.parametrize("vectors", [
    ([1.0, 0.0], [1.0, 0.0, 0.0]),
])
def test_inconsistent_vector_dimensions_are_rejected(memory_store, vectors) -> None:
    items = [
        make_embedded_chunk(vector=vectors[0]),
        make_embedded_chunk(chunk_index=1, vector=vectors[1]),
    ]

    with pytest.raises(VectorStoreInputError, match="consistent dimensions"):
        memory_store.add_embeddings(items)


@pytest.mark.parametrize("vector", [[], ["bad", 0.0], [float("nan"), 0.0], [float("inf"), 0.0]])
def test_empty_non_numeric_and_non_finite_vectors_are_rejected(memory_store, vector) -> None:
    with pytest.raises(VectorStoreInputError):
        memory_store.add_embeddings([make_embedded_chunk(vector=vector)])


def test_existing_collection_dimension_mismatch_is_clear(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk(vector=[1.0, 0.0])])

    with pytest.raises(VectorDimensionMismatchError, match="dimension"):
        memory_store.add_embeddings([make_embedded_chunk(chunk_index=1, vector=[1.0, 0.0, 0.0])])


def test_delete_document_only_removes_matching_document(memory_store) -> None:
    memory_store.add_embeddings([
        make_embedded_chunk(document_id="keep", chunk_index=0),
        make_embedded_chunk(document_id="delete", chunk_index=0),
    ])

    existed = memory_store.delete_document("delete")

    assert existed is True
    points, _ = memory_store.client.scroll("test_documents", with_payload=True, limit=10)
    assert len(points) == 1
    assert points[0].payload["document_id"] == "keep"


def test_delete_when_collection_does_not_exist_is_graceful(memory_store) -> None:
    assert memory_store.delete_document("missing") is False


def test_storage_error_is_wrapped_with_cause(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk()])

    original = RuntimeError("mock upsert failure")
    with patch.object(memory_store.client, "upsert", side_effect=original):
        with pytest.raises(VectorStoreOperationError, match="Failed to store") as caught:
            memory_store.add_embeddings([make_embedded_chunk(chunk_index=1)])

    assert caught.value.__cause__ is original


def test_delete_error_is_wrapped_with_cause(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk()])

    original = RuntimeError("mock delete failure")
    with patch.object(memory_store.client, "delete", side_effect=original):
        with pytest.raises(VectorStoreOperationError, match="Failed to delete") as caught:
            memory_store.delete_document("doc-1")

    assert caught.value.__cause__ is original


def test_complex_valued_vector_is_rejected(memory_store) -> None:
    with pytest.raises(VectorStoreInputError, match="real-valued"):
        memory_store.add_embeddings([
            make_embedded_chunk(vector=[1.0 + 2.0j, 0.0]),
        ])


def test_named_vector_collection_is_rejected(memory_store) -> None:
    memory_store.client.create_collection(
        collection_name="test_documents",
        vectors_config={
            "dense": models.VectorParams(size=3, distance=models.Distance.COSINE),
        },
    )

    with pytest.raises(VectorDimensionMismatchError, match="named vectors"):
        memory_store.add_embeddings([make_embedded_chunk()])


def test_unsupported_vector_configuration_is_rejected(memory_store) -> None:
    unsupported_values = (object(), type("SizedConfig", (), {"size": 3})())

    for unsupported in unsupported_values:
        fake_params = type("Params", (), {"vectors": unsupported})()
        fake_config = type("Config", (), {"params": fake_params})()
        fake_collection_info = type("CollectionInfo", (), {"config": fake_config})()

        with patch.object(memory_store.client, "collection_exists", return_value=True), patch.object(
            memory_store.client,
            "get_collection",
            return_value=fake_collection_info,
        ):
            with pytest.raises(VectorDimensionMismatchError, match="unsupported vector configuration"):
                memory_store.add_embeddings([make_embedded_chunk()])


def test_operations_after_close_raise_closed_store_error() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="closed_test")

    store.close()

    with pytest.raises(VectorStoreError, match="closed"):
        store.add_embeddings([make_embedded_chunk()])
    with pytest.raises(VectorStoreError, match="closed"):
        store.delete_document("doc-1")


def test_injected_client_is_not_closed() -> None:
    client = QdrantClient(":memory:")
    close_spy = Mock(wraps=client.close)
    store = QdrantVectorStore(client=client, collection_name="ownership_test")

    with patch.object(client, "close", close_spy):
        store.close()

    close_spy.assert_not_called()
    assert client.collection_exists("ownership_test") is False
    client.close()


def test_owned_client_is_closed_once(tmp_path) -> None:
    store = QdrantVectorStore(
        collection_name="owned_test",
        storage_path=str(tmp_path / "owned-qdrant"),
    )
    close_spy = Mock(wraps=store.client.close)

    with patch.object(store.client, "close", close_spy):
        store.close()
        store.close()

    close_spy.assert_called_once_with()


def test_persistent_storage_survives_reopening(tmp_path) -> None:
    collection_name = "persistent_test"
    first_store = QdrantVectorStore(
        collection_name=collection_name,
        storage_path=str(tmp_path / "qdrant"),
    )

    first_store.add_embeddings([
        make_embedded_chunk(
            text="Persistent payload",
            document_id="persistent-doc",
            chunk_index=3,
            page_number=7,
        ),
    ])
    first_store.close()

    second_store = QdrantVectorStore(
        collection_name=collection_name,
        storage_path=str(tmp_path / "qdrant"),
    )
    try:
        points, _ = second_store.client.scroll(
            collection_name,
            with_payload=True,
            limit=10,
        )

        assert len(points) == 1
        assert points[0].payload["text"] == "Persistent payload"
        assert points[0].payload["document_id"] == "persistent-doc"
        assert points[0].payload["chunk_index"] == 3
        assert points[0].payload["page_number"] == 7
        assert points[0].payload["metadata"]["original_filename"] == "sample.pdf"
    finally:
        second_store.close()


# --- Document completion records ---------------------------------------------


def test_document_record_round_trip(memory_store) -> None:
    from app.vector_store.qdrant_vector_store import DocumentRecord

    record = memory_store.mark_document_complete("doc-1", 3, "sample.pdf")

    assert record == DocumentRecord("doc-1", 3, "sample.pdf")
    assert memory_store.get_document_record("doc-1") == record


def test_missing_records_collection_and_unknown_document_return_none(memory_store) -> None:
    assert memory_store.get_document_record("doc-1") is None
    memory_store.mark_document_complete("doc-1", 1, "sample.pdf")
    assert memory_store.get_document_record("doc-2") is None


def test_records_live_in_companion_collection_and_leave_chunk_payloads_unchanged(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk()])
    memory_store.mark_document_complete("doc-1", 1, "sample.pdf")

    assert memory_store.documents_collection_name == "test_documents_documents"
    assert memory_store.client.count("test_documents").count == 1
    point = memory_store.client.retrieve(
        "test_documents",
        ids=[QdrantVectorStore.point_id("doc-1", 0)],
        with_payload=True,
    )[0]
    assert set(point.payload) == {"text", "document_id", "chunk_index", "page_number", "metadata"}


def test_marking_twice_overwrites_one_record(memory_store) -> None:
    memory_store.mark_document_complete("doc-1", 1, "a.pdf")
    memory_store.mark_document_complete("doc-1", 2, "b.pdf")

    assert memory_store.client.count(memory_store.documents_collection_name).count == 1
    assert memory_store.get_document_record("doc-1").chunk_count == 2


def test_record_ids_are_deterministic_and_distinct_from_chunk_ids() -> None:
    first = QdrantVectorStore.document_record_id("doc-1")

    assert first == QdrantVectorStore.document_record_id("doc-1")
    assert first != QdrantVectorStore.document_record_id("doc-2")
    assert first != QdrantVectorStore.point_id("doc-1", 0)


@pytest.mark.parametrize(
    ("document_id", "chunk_count", "filename"),
    (
        ("", 1, "a.pdf"),
        ("doc", -1, "a.pdf"),
        ("doc", True, "a.pdf"),
        ("doc", 1, "  "),
    ),
)
def test_invalid_record_input_is_rejected(memory_store, document_id, chunk_count, filename) -> None:
    with pytest.raises(VectorStoreInputError):
        memory_store.mark_document_complete(document_id, chunk_count, filename)


def test_malformed_record_raises_operation_error(memory_store) -> None:
    memory_store.mark_document_complete("doc-1", 1, "a.pdf")
    memory_store.client.set_payload(
        memory_store.documents_collection_name,
        payload={"status": "pending"},
        points=[QdrantVectorStore.document_record_id("doc-1")],
    )

    with pytest.raises(VectorStoreOperationError):
        memory_store.get_document_record("doc-1")


def test_record_failures_are_wrapped() -> None:
    client = Mock()
    client.collection_exists.return_value = True
    client.upsert.side_effect = RuntimeError("disk full")
    client.retrieve.side_effect = RuntimeError("disk full")
    store = QdrantVectorStore(client=client, collection_name="c")

    with pytest.raises(VectorStoreOperationError) as write_error:
        store.mark_document_complete("doc-1", 1, "a.pdf")
    with pytest.raises(VectorStoreOperationError) as read_error:
        store.get_document_record("doc-1")

    assert isinstance(write_error.value.__cause__, RuntimeError)
    assert isinstance(read_error.value.__cause__, RuntimeError)


def test_delete_document_removes_record_and_chunks(memory_store) -> None:
    memory_store.add_embeddings([make_embedded_chunk("doc-1"), make_embedded_chunk("doc-2")])
    memory_store.mark_document_complete("doc-1", 1, "sample.pdf")
    memory_store.mark_document_complete("doc-2", 1, "sample.pdf")

    assert memory_store.delete_document("doc-1") is True

    assert memory_store.get_document_record("doc-1") is None
    assert memory_store.get_document_record("doc-2") is not None
    assert memory_store.client.count("test_documents").count == 1


def test_record_methods_reject_closed_store(memory_store) -> None:
    memory_store.close()

    with pytest.raises(VectorStoreError):
        memory_store.get_document_record("doc-1")
    with pytest.raises(VectorStoreError):
        memory_store.mark_document_complete("doc-1", 1, "a.pdf")


def test_document_records_persist_after_reopening(tmp_path) -> None:
    path = str(tmp_path / "qdrant")
    with QdrantVectorStore(storage_path=path, collection_name="persist") as store:
        store.mark_document_complete("doc-1", 4, "a.pdf")

    with QdrantVectorStore(storage_path=path, collection_name="persist") as store:
        assert store.get_document_record("doc-1").chunk_count == 4
