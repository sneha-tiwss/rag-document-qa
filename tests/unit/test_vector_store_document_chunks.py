"""Tests for QdrantVectorStore.get_document_chunks (in-memory Qdrant)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import EmbeddedChunk
from app.vector_store.qdrant_vector_store import (
    DocumentChunks,
    QdrantVectorStore,
    StoredChunk,
    VectorStoreError,
    VectorStoreInputError,
    VectorStoreOperationError,
)


COLLECTION = "document-chunks-test"


def embedded(document_id: str, index: int, vector, text: str | None = None, page: int = 1) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=TextChunk(
            text=text or f"{document_id} chunk {index}",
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
    return QdrantVectorStore(client=client, collection_name=COLLECTION)


def test_returns_every_chunk_of_the_document_sorted_with_payload_and_vectors(store) -> None:
    store.add_embeddings([embedded("doc-a", index, [index + 1.0, 1.0, 0.0], page=index + 1) for index in (2, 0, 1)])

    result = store.get_document_chunks("doc-a")

    assert isinstance(result, DocumentChunks)
    assert result.skipped_points == 0
    assert [chunk.chunk_index for chunk in result.chunks] == [0, 1, 2]
    first = result.chunks[0]
    assert isinstance(first, StoredChunk)
    assert (first.text, first.document_id, first.page_number) == ("doc-a chunk 0", "doc-a", 1)
    assert first.metadata == {"original_filename": "doc-a.pdf", "page_number": 1}
    # Cosine collections store normalised vectors.
    expected = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    assert np.allclose(first.vector, expected)


def test_vectors_are_omitted_when_not_requested(store) -> None:
    store.add_embeddings([embedded("doc-a", 0, [1.0, 0.0])])

    (chunk,) = store.get_document_chunks("doc-a", with_vectors=False).chunks

    assert chunk.vector is None


def test_only_the_requested_document_is_returned(store) -> None:
    store.add_embeddings(
        [embedded("doc-a", 0, [1.0, 0.0], text="IP 192.168.50.1")]
        + [embedded("doc-b", index, [0.0, 1.0], text="IP 192.168.50.1") for index in range(3)]
    )

    result = store.get_document_chunks("doc-a")

    assert [(chunk.document_id, chunk.chunk_index) for chunk in result.chunks] == [("doc-a", 0)]
    assert len(store.get_document_chunks("doc-b").chunks) == 3
    assert store.get_document_chunks("doc-c").chunks == []


def test_pagination_reads_all_pages(store, client) -> None:
    store.add_embeddings([embedded("doc-a", index, [1.0, float(index)]) for index in range(7)])
    store.add_embeddings([embedded("doc-b", index, [1.0, 0.0]) for index in range(5)])
    calls = []
    original = client.scroll

    def spy(*args, **kwargs):
        calls.append(kwargs["limit"])
        return original(*args, **kwargs)

    client.scroll = spy

    result = store.get_document_chunks("doc-a", page_size=2)

    assert [chunk.chunk_index for chunk in result.chunks] == list(range(7))
    assert len(calls) == 4
    assert set(calls) == {2}


def test_missing_collection_means_no_chunks(store) -> None:
    assert store.get_document_chunks("doc-a") == DocumentChunks(chunks=[], skipped_points=0)


def test_malformed_payloads_are_skipped_and_counted(store, client) -> None:
    store.add_embeddings([embedded("doc-a", 0, [1.0, 0.0])])
    bad_payloads = [
        {"document_id": "doc-a", "chunk_index": 1, "page_number": 1},  # no text
        {"document_id": "doc-a", "text": "   ", "chunk_index": 2, "page_number": 1},
        {"document_id": "doc-a", "text": "t", "chunk_index": True, "page_number": 1},
        {"document_id": "doc-a", "text": "t", "chunk_index": -1, "page_number": 1},
        {"document_id": "doc-a", "text": "t", "chunk_index": 5, "page_number": 0},
        {"document_id": "doc-a", "text": "t", "chunk_index": 6, "page_number": "1"},
        {"document_id": "doc-a", "text": "t", "chunk_index": 7, "page_number": 1, "metadata": "x"},
    ]
    client.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(id=100 + number, vector=[0.5, 0.5], payload=payload)
            for number, payload in enumerate(bad_payloads)
        ],
        wait=True,
    )

    result = store.get_document_chunks("doc-a")

    assert [chunk.chunk_index for chunk in result.chunks] == [0]
    assert result.skipped_points == len(bad_payloads)


def test_missing_metadata_defaults_to_empty_dict(store, client) -> None:
    store.add_embeddings([embedded("doc-a", 0, [1.0, 0.0])])
    client.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=200, vector=[0.0, 1.0], payload={"document_id": "doc-a", "text": "t", "chunk_index": 1, "page_number": 1}
            )
        ],
        wait=True,
    )

    assert store.get_document_chunks("doc-a").chunks[1].metadata == {}


@pytest.mark.parametrize("vector", [None, [], [1.0, float("nan")], [[1.0], [2.0]], ["a", "b"], {"named": [1.0]}])
def test_malformed_vectors_are_skipped(vector) -> None:
    payload = {"document_id": "doc-a", "text": "t", "chunk_index": 0, "page_number": 1}
    client = MagicMock()
    client.collection_exists.return_value = True
    client.scroll.return_value = ([SimpleNamespace(payload=payload, vector=vector)], None)
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)

    result = store.get_document_chunks("doc-a")

    assert (result.chunks, result.skipped_points) == ([], 1)
    # Without vectors the same point is valid.
    assert len(store.get_document_chunks("doc-a", with_vectors=False).chunks) == 1


def test_points_with_a_different_document_id_in_payload_are_skipped() -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    client.scroll.return_value = (
        [SimpleNamespace(payload={"document_id": "doc-b", "text": "t", "chunk_index": 0, "page_number": 1}, vector=[1.0])],
        None,
    )

    result = QdrantVectorStore(client=client, collection_name=COLLECTION).get_document_chunks("doc-a")

    assert (result.chunks, result.skipped_points) == ([], 1)


def test_scroll_uses_a_document_filter_and_requested_vectors() -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    client.scroll.return_value = ([], None)

    QdrantVectorStore(client=client, collection_name=COLLECTION).get_document_chunks("doc-a", with_vectors=False)

    kwargs = client.scroll.call_args.kwargs
    condition = kwargs["scroll_filter"].must[0]
    assert (condition.key, condition.match.value) == ("document_id", "doc-a")
    assert kwargs["with_payload"] is True and kwargs["with_vectors"] is False
    assert kwargs["collection_name"] == COLLECTION


def test_scroll_failure_is_wrapped() -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    client.scroll.side_effect = RuntimeError("disk error")

    with pytest.raises(VectorStoreOperationError) as excinfo:
        QdrantVectorStore(client=client, collection_name=COLLECTION).get_document_chunks("doc-a")

    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_scroll_that_does_not_advance_raises_instead_of_looping() -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    client.scroll.return_value = ([], "same-offset")

    with pytest.raises(VectorStoreOperationError, match="did not advance"):
        QdrantVectorStore(client=client, collection_name=COLLECTION).get_document_chunks("doc-a")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"document_id": ""}, "document_id"),
        ({"document_id": "  "}, "document_id"),
        ({"document_id": None}, "document_id"),
        ({"document_id": "d", "with_vectors": 1}, "with_vectors"),
        ({"document_id": "d", "page_size": 0}, "page_size"),
        ({"document_id": "d", "page_size": True}, "page_size"),
    ],
)
def test_invalid_arguments_are_rejected(store, kwargs, message) -> None:
    with pytest.raises(VectorStoreInputError, match=message):
        store.get_document_chunks(**kwargs)


def test_closed_store_rejects_reads(client) -> None:
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    store.close()

    with pytest.raises(VectorStoreError):
        store.get_document_chunks("doc-a")


def test_reading_does_not_change_stored_data(store, client) -> None:
    store.add_embeddings([embedded("doc-a", index, [1.0, float(index)]) for index in range(3)])
    before = client.count(COLLECTION, exact=True).count

    store.get_document_chunks("doc-a")

    assert client.count(COLLECTION, exact=True).count == before
    assert not client.collection_exists(store.documents_collection_name)
