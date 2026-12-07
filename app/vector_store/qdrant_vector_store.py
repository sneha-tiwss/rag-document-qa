"""Local persistent and in-memory Qdrant vector storage."""

from collections.abc import Iterable
from dataclasses import dataclass
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models

from app.core.config import get_settings
from app.services.embeddings.embedding_service import EmbeddedChunk


class VectorStoreError(RuntimeError):
    """Base exception for vector store failures."""


class VectorStoreInputError(ValueError):
    """Raised when embedded chunks or document identifiers are invalid."""


class VectorDimensionMismatchError(VectorStoreError):
    """Raised when an existing collection's vector dimension is incompatible."""


class VectorStoreOperationError(VectorStoreError):
    """Raised when a Qdrant operation fails."""


@dataclass(frozen=True)
class StoredChunksResult:
    """Result of storing embedded chunks."""

    points_stored: int


@dataclass(frozen=True)
class DocumentRecord:
    """Completion record written after all of a document's chunks are stored.

    A document is treated as complete, and therefore searchable, only when this
    record exists. Chunks left behind by a failed upload have no record.
    """

    document_id: str
    chunk_count: int
    original_filename: str


@dataclass(frozen=True)
class StoredChunk:
    """One stored chunk read back from Qdrant, with its vector when requested."""

    text: str
    document_id: str
    chunk_index: int
    page_number: int
    metadata: dict[str, object]
    vector: list[float] | None


@dataclass(frozen=True)
class DocumentChunks:
    """All valid stored chunks of one document, sorted by chunk_index.

    ``skipped_points`` counts points carrying the document's ID that were left
    out because their payload or vector was malformed. Callers that need
    completeness compare ``len(chunks)`` with the document's record.
    """

    chunks: list[StoredChunk]
    skipped_points: int


DEFAULT_SCROLL_PAGE_SIZE = 256


class QdrantVectorStore:
    """Store and delete EmbeddedChunk vectors in a local Qdrant database."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        collection_name: str | None = None,
        storage_path: str | None = None,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name or settings.qdrant_collection_name
        self.storage_path = storage_path or settings.qdrant_local_storage_path

        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise VectorStoreInputError("Qdrant collection name must be non-empty")

        self._owns_client = client is None
        if client is not None:
            self.client = client
        else:
            self.client = QdrantClient(path=self.storage_path)
        self._closed = False

    def close(self) -> None:
        """Close a client owned by this store; never close an injected client."""

        if self._closed:
            return
        if self._owns_client:
            self.client.close()
        self._closed = True

    def _ensure_open(self) -> None:
        """Raise when an operation is attempted after the store is closed."""

        if self._closed:
            raise VectorStoreError("Qdrant vector store has been closed")

    def __enter__(self) -> "QdrantVectorStore":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _collection_exists(self) -> bool:
        self._ensure_open()
        try:
            return bool(self.client.collection_exists(self.collection_name))
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to check collection '{self.collection_name}'"
            ) from exc

    def _vector_dimension(self, vectors: object) -> int | None:
        if isinstance(vectors, dict):
            raise VectorDimensionMismatchError(
                f"Collection '{self.collection_name}' uses named vectors, "
                "but this project supports only one unnamed dense vector"
            )
        if isinstance(vectors, models.VectorParams):
            return int(vectors.size)

        raise VectorDimensionMismatchError(
            f"Collection '{self.collection_name}' has an unsupported vector "
            f"configuration: {type(vectors).__name__}"
        )

    def _initialize_collection(self, dimension: int) -> None:
        try:
            exists = self._collection_exists()
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=dimension,
                        distance=models.Distance.COSINE,
                    ),
                )
                return

            info = self.client.get_collection(self.collection_name)
            existing_dimension = self._vector_dimension(info.config.params.vectors)
            if existing_dimension is not None and existing_dimension != dimension:
                raise VectorDimensionMismatchError(
                    f"Collection '{self.collection_name}' has vector dimension "
                    f"{existing_dimension}, but incoming embeddings have dimension {dimension}"
                )
        except VectorDimensionMismatchError:
            raise
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to initialize collection '{self.collection_name}'"
            ) from exc

    @staticmethod
    def _validate_vectors(embedded_chunks: list[EmbeddedChunk]) -> int:
        dimension: int | None = None

        for item in embedded_chunks:
            if not isinstance(item, EmbeddedChunk):
                raise VectorStoreInputError("Every item must be an EmbeddedChunk")

            vector = item.vector
            if not isinstance(vector, (list, tuple, np.ndarray)):
                raise VectorStoreInputError("Embedding vectors must be list-like")
            try:
                array = np.asarray(vector)
            except Exception as exc:
                raise VectorStoreInputError("Embedding vector is not array-like") from exc

            if array.ndim != 1:
                raise VectorStoreInputError("Embedding vectors must be one-dimensional")
            if array.size == 0:
                raise VectorStoreInputError("Embedding vector must not be empty")
            if not np.issubdtype(array.dtype, np.number):
                raise VectorStoreInputError("Embedding vector must contain numeric values")
            if np.iscomplexobj(array):
                raise VectorStoreInputError("Embedding vectors must contain real-valued numbers")
            if not np.all(np.isfinite(array)):
                raise VectorStoreInputError("Embedding vector must contain finite values")

            if dimension is None:
                dimension = int(array.size)
            elif int(array.size) != dimension:
                raise VectorStoreInputError("Embedding vectors must have consistent dimensions")

        if dimension is None:
            raise VectorStoreInputError("At least one embedding vector is required")
        return dimension

    @staticmethod
    def _validate_chunk(item: EmbeddedChunk) -> None:
        if not isinstance(item, EmbeddedChunk):
            raise VectorStoreInputError("Every item must be an EmbeddedChunk")
        chunk = item.chunk
        if chunk is None:
            raise VectorStoreInputError("EmbeddedChunk.chunk must not be None")
        if not isinstance(chunk.document_id, str) or not chunk.document_id.strip():
            raise VectorStoreInputError("Chunk document_id must be non-empty")
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise VectorStoreInputError("Chunk text must be non-empty")
        if isinstance(chunk.chunk_index, bool) or not isinstance(chunk.chunk_index, int):
            raise VectorStoreInputError("Chunk chunk_index must be an integer")
        if chunk.chunk_index < 0:
            raise VectorStoreInputError("Chunk chunk_index must be non-negative")
        if isinstance(chunk.page_number, bool) or not isinstance(chunk.page_number, int):
            raise VectorStoreInputError("Chunk page_number must be an integer")
        if chunk.page_number < 1:
            raise VectorStoreInputError("Chunk page_number must be positive")
        if not isinstance(chunk.metadata, dict):
            raise VectorStoreInputError("Chunk metadata must be a dictionary")

    @staticmethod
    def point_id(document_id: str, chunk_index: int) -> str:
        """Build a deterministic UUID from document ID and chunk index."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreInputError("document_id must be non-empty")
        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
            raise VectorStoreInputError("chunk_index must be a non-negative integer")
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-document:{document_id}:chunk:{chunk_index}"))

    def add_embeddings(self, embedded_chunks: Iterable[EmbeddedChunk]) -> StoredChunksResult:
        """Upsert embedded chunks into Qdrant and return the stored point count."""

        self._ensure_open()

        if embedded_chunks is None:
            raise VectorStoreInputError("embedded_chunks must not be None")
        if isinstance(embedded_chunks, (str, bytes, EmbeddedChunk)):
            raise VectorStoreInputError("embedded_chunks must be an iterable of EmbeddedChunk objects")

        try:
            chunks = list(embedded_chunks)
        except TypeError as exc:
            raise VectorStoreInputError("embedded_chunks must be an iterable") from exc

        if not chunks:
            return StoredChunksResult(points_stored=0)

        for item in chunks:
            self._validate_chunk(item)

        dimension = self._validate_vectors(chunks)
        self._initialize_collection(dimension)

        points: list[models.PointStruct] = []
        for item in chunks:
            chunk = item.chunk
            points.append(
                models.PointStruct(
                    id=self.point_id(chunk.document_id, chunk.chunk_index),
                    vector=[float(value) for value in item.vector],
                    payload={
                        "text": chunk.text,
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "metadata": dict(chunk.metadata),
                    },
                )
            )

        try:
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to store embeddings in collection '{self.collection_name}'"
            ) from exc

        return StoredChunksResult(points_stored=len(points))

    @staticmethod
    def _stored_chunk_from_point(point: object, document_id: str, with_vectors: bool) -> StoredChunk | None:
        """Build a StoredChunk from a scrolled point, or None if it is malformed."""

        payload = getattr(point, "payload", None)
        if not isinstance(payload, dict):
            return None
        text = payload.get("text")
        chunk_index = payload.get("chunk_index")
        page_number = payload.get("page_number")
        metadata = payload.get("metadata", {})
        if (
            not isinstance(text, str)
            or not text.strip()
            or payload.get("document_id") != document_id
            or isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
            or isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or not isinstance(metadata, dict)
        ):
            return None

        vector: list[float] | None = None
        if with_vectors:
            raw_vector = getattr(point, "vector", None)
            if not isinstance(raw_vector, (list, tuple)) or not raw_vector:
                return None
            try:
                array = np.asarray(raw_vector, dtype=float)
            except (TypeError, ValueError):
                return None
            if array.ndim != 1 or not np.all(np.isfinite(array)):
                return None
            vector = [float(value) for value in array]

        return StoredChunk(
            text=text,
            document_id=document_id,
            chunk_index=chunk_index,
            page_number=page_number,
            metadata=dict(metadata),
            vector=vector,
        )

    def get_document_chunks(
        self,
        document_id: str,
        with_vectors: bool = True,
        page_size: int = DEFAULT_SCROLL_PAGE_SIZE,
    ) -> DocumentChunks:
        """Read every stored chunk of one document, following scroll pagination.

        Only points whose payload ``document_id`` matches are requested. Points
        with a malformed payload or vector are skipped and counted, never
        repaired. Chunks are returned sorted by ``chunk_index``. A missing
        collection means no chunks. This method only reads; it changes no data
        or schema.
        """

        self._ensure_open()

        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreInputError("document_id must be non-empty")
        if not isinstance(with_vectors, bool):
            raise VectorStoreInputError("with_vectors must be a boolean")
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise VectorStoreInputError("page_size must be a positive integer")

        if not self._collection_exists():
            return DocumentChunks(chunks=[], skipped_points=0)

        document_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

        chunks: list[StoredChunk] = []
        skipped = 0
        offset = None
        seen_offsets: set[str] = set()
        while True:
            try:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=document_filter,
                    limit=page_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=with_vectors,
                )
            except Exception as exc:
                raise VectorStoreOperationError(
                    f"Failed to read the chunks of document '{document_id}'"
                ) from exc

            for point in points:
                chunk = self._stored_chunk_from_point(point, document_id, with_vectors)
                if chunk is None:
                    skipped += 1
                else:
                    chunks.append(chunk)

            if next_offset is None:
                break
            offset_key = str(next_offset)
            if offset_key in seen_offsets:
                raise VectorStoreOperationError(
                    f"Scrolling the chunks of document '{document_id}' did not advance"
                )
            seen_offsets.add(offset_key)
            offset = next_offset

        chunks.sort(key=lambda chunk: chunk.chunk_index)
        return DocumentChunks(chunks=chunks, skipped_points=skipped)

    @property
    def documents_collection_name(self) -> str:
        """Companion collection holding one completion record per document."""

        return f"{self.collection_name}_documents"

    @staticmethod
    def document_record_id(document_id: str) -> str:
        """Build a deterministic UUID for a document's completion record."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreInputError("document_id must be non-empty")
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-document:{document_id}:record"))

    def _documents_collection_exists(self) -> bool:
        self._ensure_open()
        try:
            return bool(self.client.collection_exists(self.documents_collection_name))
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to check collection '{self.documents_collection_name}'"
            ) from exc

    def mark_document_complete(
        self,
        document_id: str,
        chunk_count: int,
        original_filename: str,
    ) -> DocumentRecord:
        """Record that all of a document's chunks were stored successfully.

        Call only after ``add_embeddings`` has stored every chunk. The record is
        kept in a vectorless companion collection, so the chunk collection and
        its payload format are unchanged.
        """

        self._ensure_open()

        record_id = self.document_record_id(document_id)
        if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count < 0:
            raise VectorStoreInputError("chunk_count must be a non-negative integer")
        if not isinstance(original_filename, str) or not original_filename.strip():
            raise VectorStoreInputError("original_filename must be non-empty")

        record = DocumentRecord(
            document_id=document_id,
            chunk_count=chunk_count,
            original_filename=original_filename,
        )

        try:
            if not self._documents_collection_exists():
                self.client.create_collection(
                    collection_name=self.documents_collection_name,
                    vectors_config={},
                )
            self.client.upsert(
                collection_name=self.documents_collection_name,
                points=[
                    models.PointStruct(
                        id=record_id,
                        vector={},
                        payload={
                            "document_id": record.document_id,
                            "chunk_count": record.chunk_count,
                            "original_filename": record.original_filename,
                            "status": "complete",
                        },
                    )
                ],
                wait=True,
            )
        except VectorStoreOperationError:
            raise
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to record completion of document '{document_id}'"
            ) from exc

        return record

    def get_document_record(self, document_id: str) -> DocumentRecord | None:
        """Return the completion record for document_id, or None if there is none."""

        self._ensure_open()

        record_id = self.document_record_id(document_id)

        if not self._documents_collection_exists():
            return None

        try:
            points = self.client.retrieve(
                collection_name=self.documents_collection_name,
                ids=[record_id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to read the record of document '{document_id}'"
            ) from exc

        if not points:
            return None

        payload = points[0].payload or {}
        chunk_count = payload.get("chunk_count")
        original_filename = payload.get("original_filename")
        if (
            payload.get("status") != "complete"
            or payload.get("document_id") != document_id
            or isinstance(chunk_count, bool)
            or not isinstance(chunk_count, int)
            or chunk_count < 0
            or not isinstance(original_filename, str)
        ):
            raise VectorStoreOperationError(
                f"The record of document '{document_id}' is malformed"
            )

        return DocumentRecord(
            document_id=document_id,
            chunk_count=chunk_count,
            original_filename=original_filename,
        )

    def delete_document(self, document_id: str) -> bool:
        """Delete all points belonging to document_id; return whether collection existed.

        The completion record is removed first, so the document stops being
        searchable before its chunks are deleted.
        """

        self._ensure_open()

        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreInputError("document_id must be non-empty")

        if self._documents_collection_exists():
            try:
                self.client.delete(
                    collection_name=self.documents_collection_name,
                    points_selector=models.PointIdsList(
                        points=[self.document_record_id(document_id)],
                    ),
                    wait=True,
                )
            except Exception as exc:
                raise VectorStoreOperationError(
                    f"Failed to delete the record of document '{document_id}'"
                ) from exc

        if not self._collection_exists():
            return False

        document_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=document_filter),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to delete document '{document_id}' from collection '{self.collection_name}'"
            ) from exc

        return True
