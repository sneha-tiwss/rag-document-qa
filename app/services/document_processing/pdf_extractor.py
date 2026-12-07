"""Reusable PDF text extraction using PyMuPDF."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class InvalidPDFError(PDFExtractionError):
    """Raised when the PDF path is missing or the file is not readable as a PDF."""


class CorruptedPDFError(PDFExtractionError):
    """Raised when PyMuPDF cannot parse a PDF due to corruption."""


class EmptyPDFError(PDFExtractionError):
    """Raised when a valid PDF contains no pages."""


class PasswordProtectedPDFError(PDFExtractionError):
    """Raised when a PDF requires a password to open."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from one PDF page."""

    page_number: int
    text: str


def extract_pdf_text(pdf_input: str | Path | bytes) -> list[ExtractedPage]:
    """Extract text page by page from a PDF path or in-memory PDF bytes.

    Args:
        pdf_input: A filesystem path or the complete PDF encoded as bytes.

    Returns:
        A list of extracted pages, numbered from 1. Pages without extractable
        text are retained with an empty string.

    Raises:
        InvalidPDFError: If a path is missing, invalid, or inaccessible.
        PasswordProtectedPDFError: If the PDF is password-protected.
        EmptyPDFError: If the PDF has no pages.
        CorruptedPDFError: If PDF bytes or a file cannot be parsed.
        PDFExtractionError: For other extraction failures.
    """

    source_description: str

    if isinstance(pdf_input, bytes):
        if not pdf_input:
            raise InvalidPDFError("PDF bytes are empty")
        source_description = "uploaded PDF bytes"
        try:
            document = pymupdf.open(stream=pdf_input, filetype="pdf")
        except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as exc:
            raise CorruptedPDFError("Unable to open PDF bytes") from exc
    else:
        path = Path(pdf_input)
        source_description = str(path)

        try:
            if not path.exists():
                raise InvalidPDFError(f"PDF file does not exist: {path}")
            if not path.is_file():
                raise InvalidPDFError(f"PDF path is not a file: {path}")
        except OSError as exc:
            raise InvalidPDFError(f"Unable to access PDF file: {path}") from exc

        try:
            document = pymupdf.open(path)
        except OSError as exc:
            raise InvalidPDFError(f"Unable to access PDF file: {path}") from exc
        except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as exc:
            raise CorruptedPDFError(f"Unable to open PDF: {path}") from exc

    try:
        if document.is_encrypted:
            raise PasswordProtectedPDFError(
                f"PDF is password-protected and cannot be opened: {source_description}"
            )

        if document.page_count == 0:
            raise EmptyPDFError(f"PDF contains no pages: {source_description}")

        extracted_pages: list[ExtractedPage] = []
        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)
                text = page.get_text("text").strip()
            except (
                pymupdf.FileDataError,
                pymupdf.EmptyFileError,
                RuntimeError,
                ValueError,
            ) as exc:
                raise CorruptedPDFError(
                    f"Failed to extract text from page {page_index + 1}: {source_description}"
                ) from exc

            extracted_pages.append(
                ExtractedPage(page_number=page_index + 1, text=text)
            )

        return extracted_pages
    finally:
        document.close()
