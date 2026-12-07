"""Document upload, search and ask API routes."""

from collections.abc import Callable
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Path, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.llm.base.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMResponse,
    LLMTimeoutError,
)
from app.llm.provider_factory import create_llm_provider
from app.schemas.document_ask import (
    AnswerSourceResponse,
    DocumentAskRequest,
    DocumentAskResponse,
)
from app.schemas.document_search import (
    DocumentSearchRequest,
    DocumentSearchResponse,
    SearchResultResponse,
)
from app.schemas.document_upload import (
    DocumentUploadResponse,
    ExtractedPageResponse,
    TextChunkResponse,
)
from app.services.document_processing.pdf_extractor import (
    PDFExtractionError,
    extract_pdf_text,
)
from app.services.document_processing.text_chunker import (
    ChunkingConfigError,
    TextChunk,
    chunk_extracted_pages,
)
from app.services.embeddings.embedding_service import (
    EmbeddedChunk,
    EmbeddingEncodingError,
    EmbeddingModelLoadError,
    EmbeddingService,
    InvalidEmbeddingInputError,
)
from app.services.rag.answer_prompt import ANSWER_SYSTEM_PROMPT, build_answer_prompt
from app.services.retrieval.hybrid_retriever import (
    DocumentChunkCountMismatchError,
    HybridCandidates,
    HybridRetriever,
    fuse_candidates,
)
from app.services.retrieval.semantic_retriever import (
    InvalidRetrievalInputError,
    RetrievalError,
    RetrievedChunk,
    SemanticRetriever,
    embed_query,
)
from app.vector_store.provider import (
    VectorStoreConfigurationError,
    VectorStoreProvider,
)
from app.vector_store.qdrant_vector_store import (
    DocumentRecord,
    QdrantVectorStore,
    StoredChunksResult,
    VectorDimensionMismatchError,
    VectorStoreError,
    VectorStoreInputError,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def generate_document_id() -> str:
    """Return a new random identifier for one uploaded document."""

    return str(uuid4())


def get_embedding_service() -> EmbeddingService:
    """Provide an embedding service for one request.

    The service object is lightweight; the model itself is loaded lazily and
    cached by the embedding service module.
    """

    return EmbeddingService()


def get_vector_store_provider(request: Request) -> VectorStoreProvider:
    """Return the application's shared vector store provider.

    The provider is created and closed by the application lifespan; requests
    only borrow it and never close it.
    """

    return request.app.state.vector_store_provider


VECTOR_STORE_UNAVAILABLE = "Vector store is currently unavailable"
VECTOR_STORE_MISCONFIGURED = "Vector store is misconfigured on the server"


def vector_store_http_error(
    exc: Exception,
    *,
    action: str,
    document_id: str,
    input_error_detail: str,
    unexpected_detail: str,
) -> HTTPException:
    """Log a vector store failure and return the matching safe HTTP error.

    Must be called from inside an ``except`` block so the traceback is logged.
    """

    if isinstance(exc, (VectorStoreConfigurationError, VectorDimensionMismatchError)):
        logger.exception("Vector store configuration error while %s document %s", action, document_id)
        return HTTPException(status_code=500, detail=VECTOR_STORE_MISCONFIGURED)
    if isinstance(exc, VectorStoreError):
        # Includes VectorStoreUnavailableError, VectorStoreOperationError and a closed store.
        logger.exception("Vector store unavailable while %s document %s", action, document_id)
        return HTTPException(status_code=503, detail=VECTOR_STORE_UNAVAILABLE)
    if isinstance(exc, VectorStoreInputError):
        # Inputs are produced or validated by the server, not taken raw from the client.
        logger.exception("Vector store rejected input while %s document %s", action, document_id)
        return HTTPException(status_code=500, detail=input_error_detail)
    logger.exception("Unexpected vector store failure while %s document %s", action, document_id)
    return HTTPException(status_code=500, detail=unexpected_detail)


async def store_embeddings(
    vector_store_provider: VectorStoreProvider,
    embedded_chunks: list[EmbeddedChunk],
    document_id: str,
) -> int:
    """Store embedded chunks in Qdrant and return the number stored.

    Skips the vector store entirely when there is nothing to store. Failures
    are mapped to fixed HTTP errors; details are logged, not returned.
    """

    if not embedded_chunks:
        return 0

    try:
        result = await run_in_threadpool(
            vector_store_provider.add_embeddings,
            embedded_chunks,
        )
    except Exception as exc:
        raise vector_store_http_error(
            exc,
            action="storing",
            document_id=document_id,
            input_error_detail="Embedded chunks could not be prepared for storage",
            unexpected_detail="Unexpected vector storage failure",
        ) from exc

    if (
        not isinstance(result, StoredChunksResult)
        or result.points_stored != len(embedded_chunks)
    ):
        logger.error(
            "Vector store result mismatch for document %s: expected %d stored chunks, got %r",
            document_id,
            len(embedded_chunks),
            result,
        )
        raise HTTPException(status_code=500, detail="Unexpected vector storage failure")

    return result.points_stored


async def record_document_completion(
    vector_store_provider: VectorStoreProvider,
    document_id: str,
    chunk_count: int,
    original_filename: str,
) -> None:
    """Write the completion record that makes a stored document searchable.

    Runs only after every chunk was stored. The response must agree with what
    search will do: success if and only if the record exists.

    A failed write is not assumed to have written nothing; Qdrant can commit
    an upsert and still raise (for example, local mode saves to disk before
    updating memory, and a remote write can commit before its acknowledgement
    is lost). So after a failure the record is read back:

    * present and matching: the write committed and all chunks are stored, so
      the upload succeeds;
    * absent: the upload fails and the document is not searchable;
    * read-back also fails: the upload fails and the document ID is logged as
      critical, because whether it is searchable cannot be determined.
    """

    expected = DocumentRecord(
        document_id=document_id,
        chunk_count=chunk_count,
        original_filename=original_filename,
    )

    try:
        await run_in_threadpool(
            vector_store_provider.mark_document_complete,
            document_id,
            chunk_count,
            original_filename,
        )
        return
    except Exception as write_error:
        failure = write_error

    try:
        existing = await run_in_threadpool(
            vector_store_provider.get_document_record,
            document_id,
        )
    except Exception:
        logger.critical(
            "Completion record write failed for document %s and could not be "
            "verified; it may still be searchable. Remove it with delete_document "
            "if the upload is retried.",
            document_id,
            exc_info=True,
        )
        existing = None
    else:
        if existing == expected:
            logger.warning(
                "Completion record write for document %s raised an error but the "
                "record was committed; treating the upload as successful",
                document_id,
                exc_info=failure,
            )
            return
        if existing is not None:
            logger.critical(
                "Completion record for document %s does not match the upload "
                "(expected %r, found %r)",
                document_id,
                expected,
                existing,
            )

    try:
        raise failure
    except Exception as exc:
        raise vector_store_http_error(
            exc,
            action="recording completion of",
            document_id=document_id,
            input_error_detail="Document record could not be prepared for storage",
            unexpected_detail="Unexpected vector storage failure",
        ) from exc


async def embed_chunks(
    embedding_service: EmbeddingService,
    text_chunks: list[TextChunk],
) -> list[EmbeddedChunk]:
    """Embed text chunks in a worker thread and map failures to HTTP errors.

    Returns an empty list without calling the service when there are no
    chunks, so the embedding model is never loaded for empty documents.
    """

    if not text_chunks:
        return []

    try:
        embedded_chunks = await run_in_threadpool(
            embedding_service.generate_embeddings,
            text_chunks,
        )
    except InvalidEmbeddingInputError as exc:
        # Chunks are produced by the server, not supplied by the client.
        logger.error("Generated chunks were rejected for embedding: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Document chunks could not be prepared for embedding",
        ) from exc
    except EmbeddingModelLoadError as exc:
        logger.exception("Embedding model could not be loaded")
        raise HTTPException(
            status_code=503,
            detail="Embedding model is currently unavailable",
        ) from exc
    except EmbeddingEncodingError as exc:
        logger.exception("Embedding generation failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate document embeddings",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected embedding generation failure")
        raise HTTPException(
            status_code=500,
            detail="Unexpected embedding generation failure",
        ) from exc

    if not _embeddings_match_chunks(embedded_chunks, text_chunks):
        logger.error(
            "Embedding output does not match chunks: expected %d chunks, got %d results",
            len(text_chunks),
            len(embedded_chunks),
        )
        raise HTTPException(
            status_code=500,
            detail="Unexpected embedding generation failure",
        )

    return embedded_chunks


def _embeddings_match_chunks(
    embedded_chunks: list[EmbeddedChunk],
    text_chunks: list[TextChunk],
) -> bool:
    """Check one embedding per chunk, in order, with a consistent dimension."""

    if len(embedded_chunks) != len(text_chunks):
        return False
    if any(
        embedded.chunk != chunk
        for embedded, chunk in zip(embedded_chunks, text_chunks)
    ):
        return False
    dimensions = {len(embedded.vector) for embedded in embedded_chunks}
    return len(dimensions) == 1 and 0 not in dimensions


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile | None = File(default=None),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store_provider: VectorStoreProvider = Depends(get_vector_store_provider),
) -> DocumentUploadResponse:
    """Validate, extract, chunk, embed and store an uploaded PDF.

    The PDF is read into memory, validated (filename, MIME type, size limit,
    non-empty content and ``%PDF-`` signature) and passed to the PDF extractor
    in a worker thread. The extracted pages are chunked with the configured
    chunk size and overlap under a newly generated document ID, the chunks
    are embedded in a worker thread, and the embedded chunks are stored in
    the shared Qdrant collection. The uploaded PDF itself is not saved. The
    response contains the pages, the chunks and a processing summary; vectors
    and Qdrant point IDs are not returned.
    """

    if file is None:
        raise HTTPException(status_code=400, detail="A PDF file is required")

    try:
        if not file.filename or not file.filename.strip():
            raise HTTPException(status_code=400, detail="Filename is required")

        if file.content_type != "application/pdf":
            raise HTTPException(status_code=415, detail="Only PDF files are supported")

        max_size = get_settings().max_upload_size_bytes
        content = await file.read(max_size + 1)

        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the maximum upload size of {max_size} bytes",
            )

        if not content:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty")

        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF")

        # PyMuPDF extraction is synchronous and CPU-bound; run it in a worker
        # thread so it does not block the event loop.
        try:
            extracted_pages = await run_in_threadpool(extract_pdf_text, content)
        except PDFExtractionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected PDF extraction failure")
            raise HTTPException(
                status_code=500,
                detail="Unexpected PDF extraction failure",
            ) from exc

        document_id = generate_document_id()

        # Chunk size and overlap come from server settings, not the request,
        # so an invalid chunking configuration is a server-side error.
        try:
            text_chunks = chunk_extracted_pages(
                extracted_pages,
                document_id=document_id,
                original_filename=file.filename,
            )
            chunks = [
                TextChunkResponse(
                    text=chunk.text,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    document_id=chunk.document_id,
                    metadata=dict(chunk.metadata),
                )
                for chunk in text_chunks
            ]
        except ChunkingConfigError as exc:
            logger.error("Invalid chunking configuration: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Document chunking is misconfigured on the server",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected document chunking failure")
            raise HTTPException(
                status_code=500,
                detail="Unexpected document processing failure",
            ) from exc

        # Vectors are stored in Qdrant but not returned in the HTTP response.
        embedded_chunks = await embed_chunks(embedding_service, text_chunks)
        stored_chunk_count = await store_embeddings(
            vector_store_provider,
            embedded_chunks,
            document_id,
        )
        # Written last: a document is searchable only once this record exists.
        await record_document_completion(
            vector_store_provider,
            document_id,
            stored_chunk_count,
            file.filename,
        )

        pages = [
            ExtractedPageResponse(
                page_number=page.page_number,
                text=page.text,
            )
            for page in extracted_pages
        ]

        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            content_type=file.content_type,
            size_bytes=len(content),
            page_count=len(pages),
            chunk_count=len(chunks),
            embedding_count=len(embedded_chunks),
            embedding_dimension=(
                len(embedded_chunks[0].vector) if embedded_chunks else None
            ),
            stored_chunk_count=stored_chunk_count,
            pages=pages,
            chunks=chunks,
        )
    finally:
        await file.close()


DOCUMENT_NOT_FOUND = "Document not found"


def ensure_single_document(retrieved: list[RetrievedChunk], document_id: str) -> None:
    """Fail safely if retrieval ever returns a chunk of another document."""

    if any(chunk.document_id != document_id for chunk in retrieved):
        logger.error("Retrieval for document %s returned chunks of another document", document_id)
        raise HTTPException(status_code=500, detail="Unexpected retrieval failure")


async def retrieve_document_chunks(
    vector_store_provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    document_id: str,
    query: str,
    top_k: int | None,
) -> list[RetrievedChunk]:
    """Shared retrieval for search and ask.

    The store lock is held only while Qdrant is used; model inference, BM25
    scoring and fusion run without it.

    1. Look up the completion record (store lock held); 404 if there is none.
    2. Embed the query once (no lock held).
    3. Retrieve with the configured ``RETRIEVAL_MODE``:
       * ``hybrid`` (default): semantic search and a scroll of the document's
         chunks (store lock held), then BM25 scoring and RRF fusion (no lock
         held); results are in fused rank order;
       * ``semantic``: search Qdrant (store lock held); results are ordered by
         similarity, highest first.

    A completed document with no chunks returns an empty list without
    embedding the query.
    """

    if not document_id.strip():
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)

    record = await find_document_record(vector_store_provider, document_id)
    if record is None:
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)
    if record.chunk_count == 0:
        return []

    query_vector = await embed_search_query(embedding_service, document_id, query)
    if get_settings().retrieval_mode == "hybrid":
        retrieved = await hybrid_search_chunks(
            vector_store_provider,
            embedding_service,
            document_id,
            query,
            query_vector,
            record.chunk_count,
            top_k,
        )
    else:
        retrieved = await search_chunks(
            vector_store_provider,
            embedding_service,
            document_id,
            query_vector,
            top_k,
        )
    ensure_single_document(retrieved, document_id)
    return retrieved


async def find_document_record(
    vector_store_provider: VectorStoreProvider,
    document_id: str,
) -> DocumentRecord | None:
    """Look up a document's completion record without loading the embedding model."""

    try:
        return await run_in_threadpool(
            vector_store_provider.get_document_record,
            document_id,
        )
    except Exception as exc:
        raise vector_store_http_error(
            exc,
            action="looking up",
            document_id=document_id,
            input_error_detail=DOCUMENT_NOT_FOUND,
            unexpected_detail="Unexpected retrieval failure",
        ) from exc


async def embed_search_query(
    embedding_service: EmbeddingService,
    document_id: str,
    query: str,
) -> list[float]:
    """Embed the query in a worker thread without holding the vector store lock.

    Model loading and inference happen here, so uploads and other searches can
    use Qdrant meanwhile.
    """

    try:
        return await run_in_threadpool(embed_query, embedding_service, query)
    except EmbeddingModelLoadError as exc:
        logger.exception("Embedding model could not be loaded for search")
        raise HTTPException(
            status_code=503,
            detail="Embedding model is currently unavailable",
        ) from exc
    except (EmbeddingEncodingError, InvalidRetrievalInputError) as exc:
        # InvalidRetrievalInputError here means the model returned an invalid
        # vector; the query text was already validated by the request schema.
        logger.exception("Query embedding failed for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to generate query embedding",
        ) from exc
    except InvalidEmbeddingInputError as exc:
        logger.exception("Query rejected by embedding service for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Query could not be prepared for embedding",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected query embedding failure for document %s", document_id)
        raise HTTPException(status_code=500, detail="Unexpected retrieval failure") from exc


async def search_chunks(
    vector_store_provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    document_id: str,
    query_vector: list[float],
    top_k: int | None,
) -> list[RetrievedChunk]:
    """Run the Qdrant part of the existing SemanticRetriever under the store lock.

    Only the search itself holds the lock; the query vector is computed beforehand.
    """

    def search(store: QdrantVectorStore) -> list[RetrievedChunk]:
        retriever = SemanticRetriever(store, embedding_service=embedding_service)
        return retriever.search(query_vector, document_id=document_id, top_k=top_k)

    try:
        return await run_in_threadpool(vector_store_provider.run, search)
    except InvalidRetrievalInputError as exc:
        # Request input is validated earlier, so this means bad server
        # configuration (for example RETRIEVAL_TOP_K).
        logger.exception("Invalid retrieval configuration for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Retrieval is misconfigured on the server",
        ) from exc
    except RetrievalError as exc:
        logger.exception("Qdrant retrieval failed for document %s", document_id)
        raise HTTPException(status_code=503, detail=VECTOR_STORE_UNAVAILABLE) from exc
    except (VectorStoreError, VectorStoreInputError) as exc:
        raise vector_store_http_error(
            exc,
            action="searching",
            document_id=document_id,
            input_error_detail="Unexpected retrieval failure",
            unexpected_detail="Unexpected retrieval failure",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected retrieval failure for document %s", document_id)
        raise HTTPException(status_code=500, detail="Unexpected retrieval failure") from exc


async def hybrid_search_chunks(
    vector_store_provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    document_id: str,
    query: str,
    query_vector: list[float],
    expected_chunk_count: int,
    top_k: int | None,
) -> list[RetrievedChunk]:
    """Hybrid retrieval with the store lock held only for Qdrant access.

    Under the lock: the existing semantic search and a scroll of the
    document's chunks, checked against the completion record's chunk count.
    After the lock is released: BM25 scoring and RRF fusion, which are
    CPU-only. The query vector is the one already computed; nothing is
    embedded here.
    """

    settings = get_settings()

    def fetch(store: QdrantVectorStore) -> HybridCandidates:
        retriever = HybridRetriever(
            store,
            embedding_service=embedding_service,
            candidate_k=settings.hybrid_candidate_k,
            rrf_k=settings.rrf_k,
        )
        return retriever.fetch_candidates(query_vector, document_id, expected_chunk_count, top_k)

    try:
        candidates = await run_in_threadpool(vector_store_provider.run, fetch)
        fused = await run_in_threadpool(
            fuse_candidates,
            query,
            candidates,
            candidate_k=settings.hybrid_candidate_k,
            rrf_k=settings.rrf_k,
        )
        # Fusion details stay internal; callers get the plain retrieved chunks.
        return [result.chunk for result in fused]
    except DocumentChunkCountMismatchError as exc:
        logger.error(
            "Stored chunks of document %s do not match its completion record: %s",
            document_id,
            exc,
        )
        raise HTTPException(status_code=503, detail=VECTOR_STORE_UNAVAILABLE) from exc
    except InvalidRetrievalInputError as exc:
        logger.exception("Invalid hybrid retrieval configuration for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Retrieval is misconfigured on the server",
        ) from exc
    except RetrievalError as exc:
        logger.exception("Hybrid retrieval failed for document %s", document_id)
        raise HTTPException(status_code=503, detail=VECTOR_STORE_UNAVAILABLE) from exc
    except (VectorStoreError, VectorStoreInputError) as exc:
        raise vector_store_http_error(
            exc,
            action="searching",
            document_id=document_id,
            input_error_detail="Unexpected retrieval failure",
            unexpected_detail="Unexpected retrieval failure",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected hybrid retrieval failure for document %s", document_id)
        raise HTTPException(status_code=500, detail="Unexpected retrieval failure") from exc


@router.post("/{document_id}/search", response_model=DocumentSearchResponse)
async def search_document(
    search_request: DocumentSearchRequest,
    document_id: str = Path(min_length=1, max_length=200),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store_provider: VectorStoreProvider = Depends(get_vector_store_provider),
) -> DocumentSearchResponse:
    """Return the chunks of one completed document most relevant to a query.

    Steps: look up the completion record (store lock held), return 404 if there
    is none, embed the query (no lock held), then retrieve with the configured
    ``RETRIEVAL_MODE`` (Qdrant access under the store lock; in hybrid mode,
    BM25 scoring and RRF fusion after it is released). Only documents with a
    completion record are searchable, so chunks left behind by a failed upload
    are never returned, and unknown documents return 404 without loading the
    embedding model. Results keep the retriever's order: fused RRF rank in
    hybrid mode (the default), so they are not necessarily sorted by
    ``similarity_score``, or highest similarity first in semantic mode.
    Vectors and Qdrant point IDs are not returned.
    """

    retrieved = await retrieve_document_chunks(
        vector_store_provider,
        embedding_service,
        document_id,
        search_request.query,
        search_request.top_k,
    )

    results = [
        SearchResultResponse(
            text=chunk.text,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            similarity_score=chunk.similarity_score,
            metadata=dict(chunk.metadata),
        )
        for chunk in retrieved
    ]

    return DocumentSearchResponse(
        document_id=document_id,
        query=search_request.query,
        result_count=len(results),
        results=results,
    )


NO_RELEVANT_INFORMATION_ANSWER = (
    "I couldn't find relevant information in this document to answer your question."
)

LLM_MISCONFIGURED = "LLM provider is misconfigured on the server"
LLM_UNAVAILABLE = "LLM provider is currently unavailable"
LLM_TIMEOUT = "LLM provider timed out while generating an answer"
LLM_GENERATION_FAILED = "Failed to generate an answer"


def get_llm_provider_factory() -> Callable[[], BaseLLMProvider]:
    """Return the callable that creates the configured LLM provider.

    A factory, not a provider, is injected so that no provider is created
    when retrieval finds nothing. ``create_llm_provider`` picks Ollama or
    Gemini from ``DEFAULT_LLM_PROVIDER``.
    """

    return create_llm_provider


def _generate_with_new_provider(
    llm_provider_factory: Callable[[], BaseLLMProvider],
    prompt: str,
) -> LLMResponse:
    """Create a provider, generate one answer and close the provider (blocking)."""

    provider = llm_provider_factory()
    try:
        return provider.generate(prompt, system_prompt=ANSWER_SYSTEM_PROMPT)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.warning("Failed to close LLM provider", exc_info=True)


async def generate_answer(
    llm_provider_factory: Callable[[], BaseLLMProvider],
    prompt: str,
    document_id: str,
) -> LLMResponse:
    """Generate an answer in a worker thread, outside any vector store lock."""

    try:
        response = await run_in_threadpool(
            _generate_with_new_provider,
            llm_provider_factory,
            prompt,
        )
    except LLMConfigurationError as exc:
        logger.exception("LLM provider configuration error for document %s", document_id)
        raise HTTPException(status_code=500, detail=LLM_MISCONFIGURED) from exc
    except LLMTimeoutError as exc:
        # Checked before LLMConnectionError, its parent: slow is not unreachable.
        logger.exception("LLM provider timed out for document %s", document_id)
        raise HTTPException(status_code=504, detail=LLM_TIMEOUT) from exc
    except LLMConnectionError as exc:
        logger.exception("LLM provider unreachable for document %s", document_id)
        raise HTTPException(status_code=503, detail=LLM_UNAVAILABLE) from exc
    except LLMError as exc:
        # LLMGenerationError and any other provider-reported failure.
        logger.exception("LLM generation failed for document %s", document_id)
        raise HTTPException(status_code=500, detail=LLM_GENERATION_FAILED) from exc
    except Exception as exc:
        logger.exception("Unexpected answer generation failure for document %s", document_id)
        raise HTTPException(status_code=500, detail="Unexpected answer generation failure") from exc

    if (
        not isinstance(response, LLMResponse)
        or not isinstance(response.content, str)
        or not response.content.strip()
    ):
        logger.error("LLM returned an empty or invalid answer for document %s", document_id)
        raise HTTPException(status_code=500, detail=LLM_GENERATION_FAILED)

    return response


@router.post("/{document_id}/ask", response_model=DocumentAskResponse)
async def ask_document(
    ask_request: DocumentAskRequest,
    document_id: str = Path(min_length=1, max_length=200),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store_provider: VectorStoreProvider = Depends(get_vector_store_provider),
    llm_provider_factory: Callable[[], BaseLLMProvider] = Depends(get_llm_provider_factory),
) -> DocumentAskResponse:
    """Answer a question from one completed document's retrieved chunks.

    Retrieval follows the search endpoint exactly (record lookup and Qdrant
    search under the store lock, query embedding outside it). If nothing is
    retrieved, a fixed message is returned and no LLM provider is created.
    Otherwise the chunks and question are sent to the configured LLM, outside
    the store lock, with instructions to answer only from the excerpts.
    ``sources`` are the retrieved chunks themselves, never LLM output.
    """

    retrieved = await retrieve_document_chunks(
        vector_store_provider,
        embedding_service,
        document_id,
        ask_request.question,
        ask_request.top_k,
    )

    if not retrieved:
        return DocumentAskResponse(
            document_id=document_id,
            question=ask_request.question,
            answer=NO_RELEVANT_INFORMATION_ANSWER,
            provider=None,
            model=None,
            source_count=0,
            sources=[],
        )

    prompt = build_answer_prompt(ask_request.question, retrieved)
    llm_response = await generate_answer(llm_provider_factory, prompt, document_id)

    sources = [
        AnswerSourceResponse(
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            similarity_score=chunk.similarity_score,
            text=chunk.text,
        )
        for chunk in retrieved
    ]

    return DocumentAskResponse(
        document_id=document_id,
        question=ask_request.question,
        answer=llm_response.content.strip(),
        provider=llm_response.provider,
        model=llm_response.model,
        source_count=len(sources),
        sources=sources,
    )
