"""Tests for the synthetic evaluation PDF generator."""

import re

import pymupdf
import pytest

from app.services.document_processing.pdf_extractor import extract_pdf_text
from evaluation.datasets.source_documents import SOURCE_DOCUMENTS, SourceDocument
from evaluation.generate_pdfs import (
    DOCUMENTS_DIR,
    PDFLayoutError,
    check_pdfs,
    generate_pdfs,
    main,
    render_pdf,
)


def collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_at_least_four_multi_page_documents_are_defined() -> None:
    assert len(SOURCE_DOCUMENTS) >= 4
    assert len({source.filename for source in SOURCE_DOCUMENTS}) == len(SOURCE_DOCUMENTS)
    for source in SOURCE_DOCUMENTS:
        assert len(source.pages) >= 3


@pytest.mark.parametrize("source", SOURCE_DOCUMENTS, ids=lambda source: source.filename)
def test_rendered_pdf_is_valid_and_contains_all_source_text(source: SourceDocument) -> None:
    content = render_pdf(source)

    assert content.startswith(b"%PDF-")
    pages = extract_pdf_text(content)  # production extractor
    assert len(pages) == len(source.pages)
    for page, blocks in zip(pages, source.pages):
        page_text = collapse(page.text)
        for block in blocks:
            assert collapse(block.removeprefix("# ")) in page_text


@pytest.mark.parametrize("source", SOURCE_DOCUMENTS, ids=lambda source: source.filename)
def test_rendering_is_byte_for_byte_deterministic(source: SourceDocument) -> None:
    assert render_pdf(source) == render_pdf(source)


def test_metadata_marks_documents_as_synthetic() -> None:
    document = pymupdf.open(stream=render_pdf(SOURCE_DOCUMENTS[0]), filetype="pdf")
    try:
        assert document.metadata["title"] == SOURCE_DOCUMENTS[0].title
        assert "fictional" in document.metadata["subject"]
    finally:
        document.close()


def test_committed_pdfs_match_the_source_text() -> None:
    assert check_pdfs(DOCUMENTS_DIR) == {source.filename: "up-to-date" for source in SOURCE_DOCUMENTS}


def test_generate_writes_missing_files_then_reports_unchanged(tmp_path) -> None:
    first = generate_pdfs(tmp_path)
    second = generate_pdfs(tmp_path)

    assert set(first.values()) == {"created"}
    assert set(second.values()) == {"unchanged"}
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(s.filename for s in SOURCE_DOCUMENTS)


def test_changed_pdf_is_not_overwritten_without_force(tmp_path) -> None:
    generate_pdfs(tmp_path)
    target = tmp_path / SOURCE_DOCUMENTS[0].filename
    target.write_bytes(b"%PDF-1.7 edited by hand")

    assert generate_pdfs(tmp_path)[target.name] == "stale"
    assert target.read_bytes() == b"%PDF-1.7 edited by hand"
    assert check_pdfs(tmp_path)[target.name] == "stale"

    assert generate_pdfs(tmp_path, force=True)[target.name] == "updated"
    assert target.read_bytes() == render_pdf(SOURCE_DOCUMENTS[0])


def test_check_reports_missing_files_and_writes_nothing(tmp_path) -> None:
    assert set(check_pdfs(tmp_path).values()) == {"missing"}
    assert list(tmp_path.iterdir()) == []


def test_cli_check_exit_codes(tmp_path, capsys) -> None:
    assert main(["--output-dir", str(tmp_path), "--check"]) == 1
    assert main(["--output-dir", str(tmp_path)]) == 0
    assert main(["--output-dir", str(tmp_path), "--check"]) == 0
    assert "up-to-date" in capsys.readouterr().out


def test_text_that_does_not_fit_raises() -> None:
    oversized = SourceDocument(filename="big.pdf", title="Big", pages=(("word " * 20000,),))

    with pytest.raises(PDFLayoutError):
        render_pdf(oversized)
