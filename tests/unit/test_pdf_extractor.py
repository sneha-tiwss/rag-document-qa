"""Unit tests for PDF text extraction."""

from pathlib import Path

import pymupdf
import pytest

from app.services.document_processing.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    InvalidPDFError,
    PasswordProtectedPDFError,
    extract_pdf_text,
)


def create_pdf(path: Path, texts: list[str | None]) -> None:
    """Create a temporary PDF with text or blank pages."""

    document = pymupdf.open()
    try:
        for text in texts:
            page = document.new_page(width=400, height=300)
            if text:
                page.insert_text((72, 72), text)
        document.save(path)
    finally:
        document.close()


def test_extracts_text_page_by_page_with_correct_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multi-page.pdf"
    create_pdf(pdf_path, ["First page text", "Second page text", "Third page text"])

    pages = extract_pdf_text(pdf_path)

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert [page.text for page in pages] == [
        "First page text",
        "Second page text",
        "Third page text",
    ]


def test_page_with_no_extractable_text_is_retained_as_empty(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank-page.pdf"
    create_pdf(pdf_path, ["Text on page one", None])

    pages = extract_pdf_text(pdf_path)

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[0].text == "Text on page one"
    assert pages[1].page_number == 2
    assert pages[1].text == ""


def test_empty_pdf_is_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"xref\n0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000068 00000 n \n"
        b"trailer\n<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n130\n%%EOF\n"
    )

    with pytest.raises(EmptyPDFError, match="contains no pages"):
        extract_pdf_text(pdf_path)


def test_missing_pdf_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidPDFError, match="does not exist"):
        extract_pdf_text(tmp_path / "missing.pdf")


def test_directory_is_rejected_as_invalid_pdf(tmp_path: Path) -> None:
    with pytest.raises(InvalidPDFError, match="not a file"):
        extract_pdf_text(tmp_path)


def test_invalid_text_file_is_rejected_as_corrupted_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_text("This is not a PDF", encoding="utf-8")

    with pytest.raises(CorruptedPDFError, match="Unable to open PDF"):
        extract_pdf_text(pdf_path)


def test_random_binary_file_is_rejected_as_corrupted_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\ncorrupted and incomplete")

    with pytest.raises(CorruptedPDFError, match="Unable to open PDF"):
        extract_pdf_text(pdf_path)


def test_password_protected_pdf_is_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "protected.pdf"

    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_text((72, 72), "Protected text")
    document.save(pdf_path)

    document.close()

    document = pymupdf.open(pdf_path)
    document.authenticate("")
    document.save(
        pdf_path.with_name("protected-saved.pdf"),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    document.close()

    protected_path = pdf_path.with_name("protected-saved.pdf")

    with pytest.raises(PasswordProtectedPDFError, match="password-protected"):
        extract_pdf_text(protected_path)


def test_extracts_pdf_bytes_with_correct_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "bytes-multi-page.pdf"
    create_pdf(pdf_path, ["Bytes page one", "Bytes page two", "Bytes page three"])

    pages = extract_pdf_text(pdf_path.read_bytes())

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert [page.text for page in pages] == [
        "Bytes page one",
        "Bytes page two",
        "Bytes page three",
    ]


def test_pdf_bytes_with_blank_page_retain_empty_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "bytes-blank-page.pdf"
    create_pdf(pdf_path, ["Bytes text", None])

    pages = extract_pdf_text(pdf_path.read_bytes())

    assert len(pages) == 2
    assert pages[1].page_number == 2
    assert pages[1].text == ""


def test_empty_pdf_bytes_are_rejected() -> None:
    with pytest.raises(InvalidPDFError, match="PDF bytes are empty"):
        extract_pdf_text(b"")


@pytest.mark.parametrize(
    "pdf_bytes",
    (
        b"This is not a PDF",
        b"%PDF-1.7\ncorrupted and incomplete",
    ),
)
def test_invalid_or_corrupted_pdf_bytes_are_rejected(pdf_bytes: bytes) -> None:
    with pytest.raises(CorruptedPDFError, match="Unable to open PDF bytes"):
        extract_pdf_text(pdf_bytes)


def test_random_binary_file_is_rejected_as_corrupted_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\ncorrupted and incomplete")

    with pytest.raises(CorruptedPDFError, match="Unable to open PDF"):
        extract_pdf_text(pdf_path)
