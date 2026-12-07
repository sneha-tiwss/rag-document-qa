"""Unit tests for the shared vector store provider's lifecycle and ownership."""

from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient

from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import EmbeddedChunk
from app.vector_store.provider import (
    VectorStoreConfigurationError,
    VectorStoreProvider,
    VectorStoreUnavailableError,
)
from app.vector_store.qdrant_vector_store import (
    QdrantVectorStore,
    StoredChunksResult,
    VectorStoreInputError,
)


def embedded(index: int, document_id: str = "doc-1") -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=TextChunk(
            text=f"chunk {index}",
            chunk_index=index,
            page_number=1,
            document_id=document_id,
            metadata={"original_filename": "a.pdf", "page_number": 1},
        ),
        vector=[1.0, 0.0],
    )


def test_store_is_not_created_until_first_use() -> None:
    factory = Mock()

    provider = VectorStoreProvider(factory=factory)
    provider.close()

    factory.assert_not_called()


def test_store_is_created_once_and_reused() -> None:
    store = Mock(spec=QdrantVectorStore)
    store.add_embeddings.return_value = StoredChunksResult(points_stored=1)
    factory = Mock(return_value=store)
    provider = VectorStoreProvider(factory=factory)

    provider.add_embeddings([embedded(0)])
    provider.add_embeddings([embedded(1)])

    factory.assert_called_once_with()
    assert store.add_embeddings.call_count == 2


def test_close_closes_an_owned_store_once() -> None:
    store = Mock(spec=QdrantVectorStore)
    provider = VectorStoreProvider(factory=Mock(return_value=store))
    provider.add_embeddings([embedded(0)])

    provider.close()
    provider.close()

    store.close.assert_called_once_with()


def test_close_never_closes_an_injected_store() -> None:
    store = Mock(spec=QdrantVectorStore)
    provider = VectorStoreProvider(store=store)
    provider.add_embeddings([embedded(0)])

    provider.close()

    store.close.assert_not_called()


def test_use_after_close_is_rejected() -> None:
    provider = VectorStoreProvider(factory=Mock())
    provider.close()

    with pytest.raises(VectorStoreUnavailableError):
        provider.add_embeddings([embedded(0)])


def test_store_and_factory_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError):
        VectorStoreProvider(store=Mock(spec=QdrantVectorStore), factory=Mock())


def test_invalid_configuration_during_creation_is_a_configuration_error() -> None:
    factory = Mock(side_effect=VectorStoreInputError("Qdrant collection name must be non-empty"))
    provider = VectorStoreProvider(factory=factory)

    with pytest.raises(VectorStoreConfigurationError):
        provider.add_embeddings([embedded(0)])


def test_creation_failure_is_unavailable_and_retried_on_next_use() -> None:
    store = Mock(spec=QdrantVectorStore)
    store.add_embeddings.return_value = StoredChunksResult(points_stored=1)
    factory = Mock(side_effect=[RuntimeError("storage folder is locked"), store])
    provider = VectorStoreProvider(factory=factory)

    with pytest.raises(VectorStoreUnavailableError):
        provider.add_embeddings([embedded(0)])

    assert provider.add_embeddings([embedded(0)]) == StoredChunksResult(points_stored=1)
    assert factory.call_count == 2


def test_injected_real_store_keeps_external_client_open() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="provider-test")
    provider = VectorStoreProvider(store=store)

    result = provider.add_embeddings([embedded(0), embedded(1)])
    provider.close()

    assert result == StoredChunksResult(points_stored=2)
    # The caller's client and store are still usable after the provider closes.
    assert client.count("provider-test").count == 2
    store.close()
    client.close()


def test_owned_persistent_store_is_closed_and_releases_storage(tmp_path) -> None:
    storage_path = str(tmp_path / "qdrant")
    provider = VectorStoreProvider(
        factory=lambda: QdrantVectorStore(
            storage_path=storage_path,
            collection_name="provider-test",
        ),
    )

    provider.add_embeddings([embedded(0), embedded(1), embedded(2)])
    provider.close()

    # Reopening the same folder succeeds only if the provider released it.
    with QdrantVectorStore(storage_path=storage_path, collection_name="provider-test") as reopened:
        assert reopened.client.count("provider-test").count == 3


def test_record_methods_delegate_to_store() -> None:
    from app.vector_store.qdrant_vector_store import DocumentRecord

    store = Mock(spec=QdrantVectorStore)
    store.get_document_record.return_value = DocumentRecord("doc-1", 2, "a.pdf")
    provider = VectorStoreProvider(store=store)

    provider.mark_document_complete("doc-1", 2, "a.pdf")

    store.mark_document_complete.assert_called_once_with("doc-1", 2, "a.pdf")
    assert provider.get_document_record("doc-1") == DocumentRecord("doc-1", 2, "a.pdf")


def test_run_passes_the_shared_store_and_returns_the_result() -> None:
    store = Mock(spec=QdrantVectorStore)
    factory = Mock(return_value=store)
    provider = VectorStoreProvider(factory=factory)

    assert provider.run(lambda received: received is store) is True
    assert provider.run(lambda received: received is store) is True
    factory.assert_called_once_with()


def test_run_holds_the_lock_against_concurrent_storage() -> None:
    import threading
    import time

    events: list[str] = []
    store = Mock(spec=QdrantVectorStore)
    store.add_embeddings.side_effect = lambda items: events.append("store") or StoredChunksResult(1)
    provider = VectorStoreProvider(store=store)

    def slow_search(received):
        events.append("search-start")
        time.sleep(0.2)
        events.append("search-end")

    searcher = threading.Thread(target=provider.run, args=(slow_search,))
    searcher.start()
    time.sleep(0.05)
    provider.add_embeddings([embedded(0)])
    searcher.join()

    assert events == ["search-start", "search-end", "store"]


def test_simultaneous_first_use_creates_store_once() -> None:
    import threading
    import time

    calls: list[int] = []

    def slow_factory():
        calls.append(1)
        time.sleep(0.1)
        return Mock(spec=QdrantVectorStore)

    provider = VectorStoreProvider(factory=slow_factory)
    threads = [threading.Thread(target=provider.get_document_record, args=("d",)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1


def test_record_methods_and_run_rejected_after_close() -> None:
    provider = VectorStoreProvider(factory=Mock())
    provider.close()

    for call in (
        lambda: provider.get_document_record("doc"),
        lambda: provider.mark_document_complete("doc", 0, "a.pdf"),
        lambda: provider.run(lambda store: None),
    ):
        with pytest.raises(VectorStoreUnavailableError):
            call()
