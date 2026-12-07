"""Application-level lifecycle management for the shared Qdrant vector store."""

from collections.abc import Callable, Iterable
import threading
from typing import TypeVar

from app.services.embeddings.embedding_service import EmbeddedChunk
from app.vector_store.qdrant_vector_store import (
    DocumentRecord,
    QdrantVectorStore,
    StoredChunksResult,
    VectorStoreError,
    VectorStoreInputError,
)


T = TypeVar("T")


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when the shared vector store cannot be created due to bad configuration."""


class VectorStoreUnavailableError(VectorStoreError):
    """Raised when the shared vector store cannot be created or has been shut down."""


class VectorStoreProvider:
    """Share one ``QdrantVectorStore`` across requests for the application's lifetime.

    The store is created lazily on first use, so the local Qdrant storage folder
    is opened only when something is actually stored. A persistent local Qdrant
    client locks its storage folder, so one shared instance per process is used
    instead of one per request. Store operations are serialized with a lock
    because the local client is not documented as safe for concurrent writes.

    Ownership:
        * A store created by the provider (through ``factory``) is closed by
          ``close()``. ``QdrantVectorStore.close()`` in turn closes only a client
          it created itself.
        * A store passed in with ``store=`` belongs to the caller and is never
          closed by the provider.
    """

    def __init__(
        self,
        store: QdrantVectorStore | None = None,
        factory: Callable[[], QdrantVectorStore] | None = None,
    ) -> None:
        if store is not None and factory is not None:
            raise ValueError("Pass either store or factory, not both")

        self._store = store
        self._owns_store = store is None
        self._factory = factory or QdrantVectorStore
        self._lock = threading.Lock()
        self._closed = False

    def _get_store_locked(self) -> QdrantVectorStore:
        """Return the shared store, creating it on first use. Caller holds the lock."""

        if self._closed:
            raise VectorStoreUnavailableError("Vector store provider has been closed")

        if self._store is None:
            try:
                self._store = self._factory()
            except VectorStoreInputError as exc:
                raise VectorStoreConfigurationError(
                    "Invalid vector store configuration"
                ) from exc
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    "Failed to open the vector store"
                ) from exc

        return self._store

    def add_embeddings(
        self,
        embedded_chunks: Iterable[EmbeddedChunk],
    ) -> StoredChunksResult:
        """Store embedded chunks with the shared ``QdrantVectorStore``."""

        with self._lock:
            return self._get_store_locked().add_embeddings(embedded_chunks)

    def mark_document_complete(
        self,
        document_id: str,
        chunk_count: int,
        original_filename: str,
    ) -> DocumentRecord:
        """Write the completion record for a fully stored document."""

        with self._lock:
            return self._get_store_locked().mark_document_complete(
                document_id,
                chunk_count,
                original_filename,
            )

    def get_document_record(self, document_id: str) -> DocumentRecord | None:
        """Return a document's completion record, or None if it has none."""

        with self._lock:
            return self._get_store_locked().get_document_record(document_id)

    def run(self, operation: Callable[[QdrantVectorStore], T]) -> T:
        """Run ``operation`` with the shared store while holding the store lock.

        Used by components such as ``SemanticRetriever`` that need the store
        itself rather than a single store method. The operation must not keep
        a reference to the store after it returns.
        """

        with self._lock:
            return operation(self._get_store_locked())

    def close(self) -> None:
        """Close an owned store and reject further use. Safe to call repeatedly."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            store, self._store = self._store, None
            if store is not None and self._owns_store:
                store.close()
