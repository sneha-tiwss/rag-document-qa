"""Schemas for document upload responses."""

from typing import Any

from pydantic import BaseModel, Field


class ExtractedPageResponse(BaseModel):
    """Extracted text for one numbered PDF page."""

    page_number: int = Field(ge=1)
    text: str


class TextChunkResponse(BaseModel):
    """One character-based chunk of extracted page text."""

    text: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    document_id: str
    # All metadata produced by the chunker is passed through unchanged.
    metadata: dict[str, Any]


class DocumentUploadResponse(BaseModel):
    """Result of validating, extracting, chunking, embedding and storing a PDF.

    Embedding vectors are stored server-side in Qdrant; only their count and
    dimension are reported.
    """

    document_id: str
    filename: str
    content_type: str
    size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    embedding_count: int = Field(ge=0)
    # None when the document produced no chunks, so no vectors exist.
    embedding_dimension: int | None = Field(default=None, ge=1)
    stored_chunk_count: int = Field(ge=0)
    pages: list[ExtractedPageResponse]
    chunks: list[TextChunkResponse]
    message: str = "PDF uploaded, processed and stored successfully"
