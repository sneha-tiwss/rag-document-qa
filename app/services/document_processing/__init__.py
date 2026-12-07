"""Document loading and text-processing services."""

from app.services.document_processing.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    ExtractedPage,
    InvalidPDFError,
    PasswordProtectedPDFError,
    PDFExtractionError,
    extract_pdf_text,
)
from app.services.document_processing.text_chunker import (
    ChunkingConfigError,
    TextChunk,
    chunk_extracted_pages,
    chunk_text,
)

__all__ = [
    "CorruptedPDFError",
    "EmptyPDFError",
    "ExtractedPage",
    "InvalidPDFError",
    "PasswordProtectedPDFError",
    "PDFExtractionError",
    "extract_pdf_text",
    "ChunkingConfigError",
    "TextChunk",
    "chunk_extracted_pages",
    "chunk_text",
]
