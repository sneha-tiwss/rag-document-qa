"""Character-based text chunking for extracted PDF pages."""

from dataclasses import dataclass
from typing import Iterable

from app.core.config import get_settings
from app.services.document_processing.pdf_extractor import ExtractedPage


class ChunkingConfigError(ValueError):
    """Raised when chunk size or chunk overlap configuration is invalid."""


@dataclass(frozen=True)
class TextChunk:
    """A character-based chunk from one PDF page."""

    text: str
    chunk_index: int
    page_number: int
    document_id: str
    metadata: dict[str, object]


def _validate_chunk_configuration(chunk_size: int, chunk_overlap: int) -> None:
    """Validate character-based chunking configuration."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ChunkingConfigError("Chunk size must be an integer")
    if chunk_size <= 0:
        raise ChunkingConfigError("Chunk size must be positive")

    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ChunkingConfigError("Chunk overlap must be an integer")
    if chunk_overlap < 0:
        raise ChunkingConfigError("Chunk overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ChunkingConfigError("Chunk overlap must be smaller than chunk size")


def chunk_extracted_pages(
    pages: Iterable[ExtractedPage],
    document_id: str,
    original_filename: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping character-based chunks.

    Text is never combined across page boundaries. Blank or whitespace-only
    pages are skipped, as are whitespace-only chunks produced by long
    whitespace runs inside a page. Chunk indices are assigned consistently in
    document order, starting at zero, with no gaps for skipped chunks.

    Args:
        pages: Extracted PDF pages from ``extract_pdf_text``.
        document_id: Caller-supplied identifier for the source document.
        original_filename: Source filename stored in chunk metadata.
        chunk_size: Optional character limit; defaults to application settings.
        chunk_overlap: Optional overlap; defaults to application settings.

    Returns:
        A list of structured text chunks.

    Raises:
        ChunkingConfigError: If chunk size or overlap is invalid.
    """

    settings = get_settings()
    effective_chunk_size = (
        settings.chunk_size if chunk_size is None else chunk_size
    )
    effective_chunk_overlap = (
        settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    )

    _validate_chunk_configuration(effective_chunk_size, effective_chunk_overlap)

    chunks: list[TextChunk] = []

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        start = 0
        while start < len(page_text):
            end = min(start + effective_chunk_size, len(page_text))
            chunk_text = page_text[start:end]

            # Skip windows that fall entirely inside a long whitespace run.
            # Valid chunks keep their text unchanged; indexes stay contiguous
            # because they are taken from the number of chunks kept so far.
            if chunk_text.strip():
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_index=len(chunks),
                        page_number=page.page_number,
                        document_id=document_id,
                        metadata={
                            "original_filename": original_filename,
                            "page_number": page.page_number,
                        },
                    )
                )

            if end == len(page_text):
                break

            start = end - effective_chunk_overlap

    return chunks


# Descriptive alias for callers that prefer a shorter module-level name.
chunk_text = chunk_extracted_pages
