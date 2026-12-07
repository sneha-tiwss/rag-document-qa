"""Unit tests for character-based PDF text chunking."""

import pytest

from app.services.document_processing.pdf_extractor import ExtractedPage
from app.services.document_processing.text_chunker import (
    ChunkingConfigError,
    chunk_extracted_pages,
)


def test_short_page_produces_one_chunk() -> None:
    pages = [ExtractedPage(page_number=1, text="Short page")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="short.pdf",
        chunk_size=20,
        chunk_overlap=5,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "Short page"


def test_long_page_produces_multiple_chunks() -> None:
    pages = [ExtractedPage(page_number=1, text="ABCDEFGHIJKLMNO")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="long.pdf",
        chunk_size=6,
        chunk_overlap=2,
    )

    assert len(chunks) > 1


def test_adjacent_chunks_have_expected_overlap() -> None:
    pages = [ExtractedPage(page_number=1, text="ABCDEFGHIJKLMNO")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="long.pdf",
        chunk_size=6,
        chunk_overlap=2,
    )

    for previous, current in zip(chunks, chunks[1:]):
        assert previous.text[-2:] == current.text[:2]


def test_chunk_size_is_respected() -> None:
    pages = [ExtractedPage(page_number=1, text="ABCDEFGHIJKLMNO")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="long.pdf",
        chunk_size=6,
        chunk_overlap=2,
    )

    assert all(len(chunk.text) <= 6 for chunk in chunks)


def test_chunk_indices_start_at_zero_and_increase_across_pages() -> None:
    pages = [
        ExtractedPage(page_number=1, text="ABCDEFGHI"),
        ExtractedPage(page_number=2, text="KLMNOPQR"),
    ]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="multipage.pdf",
        chunk_size=5,
        chunk_overlap=1,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_original_page_numbers_are_preserved() -> None:
    pages = [
        ExtractedPage(page_number=3, text="Page three"),
        ExtractedPage(page_number=7, text="Page seven"),
    ]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="pages.pdf",
        chunk_size=100,
        chunk_overlap=10,
    )

    assert [chunk.page_number for chunk in chunks] == [3, 7]


def test_blank_pages_are_skipped() -> None:
    pages = [ExtractedPage(page_number=1, text=""), ExtractedPage(page_number=2, text="Visible")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="blank.pdf",
        chunk_size=20,
        chunk_overlap=4,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


def test_whitespace_only_pages_are_skipped() -> None:
    pages = [
        ExtractedPage(page_number=1, text="  \n\t  "),
        ExtractedPage(page_number=2, text="Content"),
    ]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="whitespace.pdf",
        chunk_size=20,
        chunk_overlap=4,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "Content"


def test_multiple_pages_are_never_combined() -> None:
    pages = [
        ExtractedPage(page_number=1, text="First"),
        ExtractedPage(page_number=2, text="Second"),
    ]

    chunks = chunk_extracted_pages(
        pages,
        document_id="document-1",
        original_filename="two-pages.pdf",
        chunk_size=100,
        chunk_overlap=10,
    )

    assert len(chunks) == 2
    assert chunks[0].text == "First"
    assert chunks[1].text == "Second"


def test_document_id_and_filename_metadata_are_preserved() -> None:
    pages = [ExtractedPage(page_number=4, text="Metadata test")]

    chunks = chunk_extracted_pages(
        pages,
        document_id="doc-123",
        original_filename="sample.pdf",
        chunk_size=50,
        chunk_overlap=5,
    )

    assert chunks[0].document_id == "doc-123"
    assert chunks[0].metadata["original_filename"] == "sample.pdf"
    assert chunks[0].metadata["page_number"] == 4


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_is_rejected(chunk_size: int) -> None:
    with pytest.raises(ChunkingConfigError, match="positive"):
        chunk_extracted_pages(
            [],
            document_id="document-1",
            original_filename="invalid.pdf",
            chunk_size=chunk_size,
            chunk_overlap=0,
        )


@pytest.mark.parametrize("chunk_size", [1.5, "6", True])
def test_invalid_chunk_size_types_are_rejected(chunk_size: object) -> None:
    with pytest.raises(ChunkingConfigError):
        chunk_extracted_pages(
            [],
            document_id="document-1",
            original_filename="invalid.pdf",
            chunk_size=chunk_size,  # type: ignore[arg-type]
            chunk_overlap=0,
        )


@pytest.mark.parametrize("chunk_overlap", [-1, 5])
def test_invalid_overlap_is_rejected(chunk_overlap: int) -> None:
    with pytest.raises(ChunkingConfigError):
        chunk_extracted_pages(
            [],
            document_id="document-1",
            original_filename="invalid.pdf",
            chunk_size=5,
            chunk_overlap=chunk_overlap,
        )


@pytest.mark.parametrize("chunk_overlap", [1.5, "2", True])
def test_invalid_chunk_overlap_types_are_rejected(chunk_overlap: object) -> None:
    with pytest.raises(ChunkingConfigError):
        chunk_extracted_pages(
            [],
            document_id="document-1",
            original_filename="invalid.pdf",
            chunk_size=5,
            chunk_overlap=chunk_overlap,  # type: ignore[arg-type]
        )


def test_empty_input_produces_empty_result() -> None:
    chunks = chunk_extracted_pages(
        [],
        document_id="document-1",
        original_filename="empty.pdf",
        chunk_size=100,
        chunk_overlap=10,
    )

    assert chunks == []


def test_chunks_reconstruct_normalized_page_text_without_unexpected_duplication() -> None:
    original_text = "  ABCDEFGHIJKLMNO  "
    normalized_text = original_text.strip()
    overlap = 2

    chunks = chunk_extracted_pages(
        [ExtractedPage(page_number=1, text=original_text)],
        document_id="document-1",
        original_filename="reconstruction.pdf",
        chunk_size=6,
        chunk_overlap=overlap,
    )

    reconstructed = chunks[0].text
    for current in chunks[1:]:
        reconstructed += current.text[overlap:]

    assert len(chunks) > 1
    assert reconstructed == normalized_text


# --- Whitespace-only chunks inside a page ----------------------------------


def chunk_page_texts(texts: list[str], chunk_size: int, chunk_overlap: int):
    return chunk_extracted_pages(
        [
            ExtractedPage(page_number=number, text=text)
            for number, text in enumerate(texts, start=1)
        ],
        document_id="document-ws",
        original_filename="whitespace.pdf",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def test_reported_long_whitespace_run_produces_no_whitespace_only_chunks() -> None:
    """Regression: 'A' + 30 spaces + 'B' used to yield two all-space chunks."""

    chunks = chunk_extracted_pages(
        [ExtractedPage(1, "A" + " " * 30 + "B")],
        document_id="document-ws",
        original_filename="whitespace.pdf",
        chunk_size=10,
        chunk_overlap=2,
    )

    assert all(chunk.text.strip() for chunk in chunks)
    assert [chunk.text for chunk in chunks] == ["A" + " " * 9, " " * 7 + "B"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]


def test_valid_chunks_keep_their_surrounding_whitespace_unchanged() -> None:
    chunks = chunk_page_texts(["A" + " " * 30 + "B"], chunk_size=10, chunk_overlap=2)

    # Text is not stripped: the kept chunks match the exact page slices.
    page_text = "A" + " " * 30 + "B"
    assert chunks[0].text == page_text[0:10]
    assert chunks[1].text == page_text[24:32]


def test_whitespace_run_between_text_keeps_meaningful_chunks_and_metadata() -> None:
    chunks = chunk_page_texts(
        # 29 characters: windows [0:8], [8:16], [16:24], [24:29]; the middle
        # two are all spaces.
        ["Hello" + " " * 19 + "World"],
        chunk_size=8,
        chunk_overlap=0,
    )

    assert [chunk.text for chunk in chunks] == ["Hello   ", "World"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    for chunk in chunks:
        assert chunk.page_number == 1
        assert chunk.document_id == "document-ws"
        assert chunk.metadata == {
            "original_filename": "whitespace.pdf",
            "page_number": 1,
        }


def test_indexes_stay_contiguous_across_pages_after_skipped_chunks() -> None:
    chunks = chunk_page_texts(
        [
            "A" + " " * 30 + "B",  # page 1: two all-space windows skipped
            " \n\t  ",             # page 2: whitespace only, no chunks
            "CDEFGHIJKLMN",        # page 3: ordinary text
        ],
        chunk_size=10,
        chunk_overlap=2,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert [(chunk.page_number, chunk.text) for chunk in chunks] == [
        (1, "A" + " " * 9),
        (1, " " * 7 + "B"),
        (3, "CDEFGHIJKL"),
        (3, "KLMN"),
    ]
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(
        chunk.metadata["page_number"] == chunk.page_number for chunk in chunks
    )


def test_page_with_only_whitespace_characters_produces_no_chunks() -> None:
    assert chunk_page_texts([" " * 50 + "\n\t" * 10], chunk_size=10, chunk_overlap=2) == []


def test_mixed_whitespace_run_is_treated_like_spaces() -> None:
    chunks = chunk_page_texts(
        ["X" + "\n\t \r" * 10 + "Y"],
        chunk_size=6,
        chunk_overlap=1,
    )

    assert all(chunk.text.strip() for chunk in chunks)
    assert [chunk.text.strip() for chunk in chunks] == ["X", "Y"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]


def test_text_without_long_whitespace_runs_is_chunked_exactly_as_before() -> None:
    chunks = chunk_page_texts(["ABCDEFGHIJKLMNOPQRST"], chunk_size=10, chunk_overlap=3)

    assert [chunk.text for chunk in chunks] == ["ABCDEFGHIJ", "HIJKLMNOPQ", "OPQRST"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_chunks_from_long_whitespace_run_are_accepted_by_embedding_validation() -> None:
    """The embedding service must not reject chunker output (no model is loaded)."""

    from unittest.mock import patch

    import numpy as np

    from app.services.embeddings.embedding_service import EmbeddingService

    chunks = chunk_page_texts(["A" + " " * 30 + "B"], chunk_size=10, chunk_overlap=2)
    fake_model = type(
        "FakeModel",
        (),
        {"encode": lambda self, texts, **kwargs: np.ones((len(texts), 2))},
    )()

    with patch(
        "app.services.embeddings.embedding_service.get_embedding_model",
        return_value=fake_model,
    ):
        embedded = EmbeddingService().generate_embeddings(chunks)

    assert [item.chunk for item in embedded] == chunks
