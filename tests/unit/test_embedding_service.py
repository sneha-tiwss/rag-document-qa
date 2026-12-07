"""Unit tests for the CPU embedding generation service."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from app.core.config import get_settings
from app.services.document_processing.text_chunker import TextChunk
from app.services.embeddings.embedding_service import (
    EmbeddingEncodingError,
    EmbeddingModelLoadError,
    EmbeddingService,
    InvalidEmbeddingInputError,
    clear_embedding_model_cache,
)


@pytest.fixture(autouse=True)
def reset_embedding_model_cache():
    clear_embedding_model_cache()
    yield
    clear_embedding_model_cache()


def make_chunk(index: int, text: str) -> TextChunk:
    return TextChunk(
        text=text,
        chunk_index=index,
        page_number=index + 1,
        document_id="doc-1",
        metadata={"original_filename": "sample.pdf", "page_number": index + 1},
    )


def test_empty_input_returns_empty_without_loading_model() -> None:
    with patch("app.services.embeddings.embedding_service.get_embedding_model") as loader:
        result = EmbeddingService().generate_embeddings([])

    assert result == []
    loader.assert_not_called()


def test_model_loading_is_lazy() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        clear_embedding_model_cache()
        constructor.assert_not_called()

        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])

        EmbeddingService().generate_embeddings([make_chunk(0, "Alpha"), make_chunk(1, "Beta")])
        constructor.assert_called_once()


def test_loaded_model_is_reused_across_calls() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.side_effect = [
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
        ]

        service = EmbeddingService()
        service.generate_embeddings([make_chunk(0, "Alpha")])
        service.generate_embeddings([make_chunk(1, "Beta")])

    assert constructor.call_count == 1


def test_cpu_is_selected_when_loading_model() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[1.0, 0.0]])

        EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])

    assert constructor.call_args.kwargs["device"] == "cpu"


def test_default_model_is_loaded_at_the_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL_NAME", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
    get_settings.cache_clear()
    try:
        with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
            constructor.return_value.encode.return_value = np.array([[1.0, 0.0]])
            EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])
    finally:
        get_settings.cache_clear()

    constructor.assert_called_once_with(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )


def test_configured_model_and_revision_are_passed_to_the_constructor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "example-org/other-model")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "b" * 40)
    get_settings.cache_clear()
    try:
        with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
            constructor.return_value.encode.return_value = np.array([[1.0, 0.0]])
            EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])
    finally:
        get_settings.cache_clear()

    constructor.assert_called_once_with("example-org/other-model", device="cpu", revision="b" * 40)


def test_load_error_names_the_model_and_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL_NAME", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
    get_settings.cache_clear()
    try:
        with patch(
            "app.services.embeddings.embedding_service.SentenceTransformer",
            side_effect=OSError("revision not found"),
        ):
            with pytest.raises(EmbeddingModelLoadError, match="at revision '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'"):
                EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])
    finally:
        get_settings.cache_clear()


def test_batch_encoding_is_used_with_configured_batch_size() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])

        EmbeddingService(batch_size=7).generate_embeddings(
            [make_chunk(0, "Alpha"), make_chunk(1, "Beta")]
        )

    args, kwargs = mock_model.encode.call_args
    assert args[0] == ["Alpha", "Beta"]
    assert kwargs["batch_size"] == 7


def test_normalized_embeddings_are_requested() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[1.0, 0.0]])

        EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])

    assert mock_model.encode.call_args.kwargs["normalize_embeddings"] is True


def test_one_vector_per_chunk_preserves_order_and_metadata() -> None:
    chunks = [make_chunk(0, "Alpha"), make_chunk(1, "Beta")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])

        result = EmbeddingService().generate_embeddings(chunks)

    assert len(result) == 2
    assert [item.chunk for item in result] == chunks
    assert [item.vector for item in result] == [[1.0, 0.0], [0.0, 1.0]]
    assert [item.chunk.metadata for item in result] == [chunk.metadata for chunk in chunks]


def test_output_vector_corresponds_to_correct_chunk_text() -> None:
    chunks = [make_chunk(0, "Alpha"), make_chunk(1, "Beta")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        mock_model = constructor.return_value
        mock_model.encode.return_value = np.array([[0.25, 0.75], [0.9, 0.1]])

        result = EmbeddingService().generate_embeddings(chunks)

    assert result[0].chunk.text == "Alpha"
    assert result[0].vector == [0.25, 0.75]
    assert result[1].chunk.text == "Beta"
    assert result[1].vector == [0.9, 0.1]


@pytest.mark.parametrize("invalid_chunks", [None, "Alpha", [object()]])
def test_invalid_input_is_rejected(invalid_chunks: object) -> None:
    with pytest.raises(InvalidEmbeddingInputError):
        EmbeddingService().generate_embeddings(invalid_chunks)  # type: ignore[arg-type]


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, "32"])
def test_invalid_batch_size_is_rejected(batch_size: object) -> None:
    with pytest.raises(InvalidEmbeddingInputError):
        EmbeddingService(batch_size=batch_size)  # type: ignore[arg-type]


def test_model_loading_failure_is_clear() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.side_effect = OSError("mock model unavailable")

        with pytest.raises(EmbeddingModelLoadError, match="Failed to load"):
            EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])


def test_encoding_failure_is_clear() -> None:
    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.return_value.encode.side_effect = RuntimeError("mock encode failure")

        with pytest.raises(EmbeddingEncodingError, match="Failed to encode"):
            EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])


@pytest.mark.parametrize(
    "encoded",
    (
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[1.0], [2.0], [3.0]]),
    ),
)
def test_vector_count_dimensions_and_shape_are_validated(encoded: np.ndarray) -> None:
    chunks = [make_chunk(0, "Alpha"), make_chunk(1, "Beta")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.return_value.encode.return_value = encoded

        if encoded.ndim == 1:
            with pytest.raises(EmbeddingEncodingError, match="2D array"):
                EmbeddingService().generate_embeddings(chunks)
        elif encoded.shape[0] != len(chunks):
            with pytest.raises(EmbeddingEncodingError, match="count mismatch"):
                EmbeddingService().generate_embeddings(chunks)
        else:
            result = EmbeddingService().generate_embeddings(chunks)
            assert len(result) == 2


def test_zero_dimension_vectors_are_rejected() -> None:
    chunks = [make_chunk(0, "Alpha")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.return_value.encode.return_value = np.empty((1, 0))

        with pytest.raises(EmbeddingEncodingError, match="positive dimension"):
            EmbeddingService().generate_embeddings(chunks)


def test_non_numeric_vectors_are_rejected() -> None:
    chunks = [make_chunk(0, "Alpha")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.return_value.encode.return_value = np.array([["bad"]])

        with pytest.raises(EmbeddingEncodingError, match="numeric"):
            EmbeddingService().generate_embeddings(chunks)


def test_non_finite_vectors_are_rejected() -> None:
    chunks = [make_chunk(0, "Alpha")]

    with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
        constructor.return_value.encode.return_value = np.array([[np.nan, np.inf]])

        with pytest.raises(EmbeddingEncodingError, match="non-finite"):
            EmbeddingService().generate_embeddings(chunks)


def test_local_model_folder_is_loaded_without_a_revision(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", str(tmp_path))
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
    get_settings.cache_clear()
    try:
        with patch("app.services.embeddings.embedding_service.SentenceTransformer") as constructor:
            constructor.return_value.encode.return_value = np.array([[1.0, 0.0]])
            EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])
    finally:
        get_settings.cache_clear()

    # Sentence Transformers ignores revisions for local folders, so none is passed.
    constructor.assert_called_once_with(str(tmp_path), device="cpu", revision=None)


def test_local_model_load_error_does_not_claim_a_revision(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", str(tmp_path))
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
    get_settings.cache_clear()
    try:
        with patch(
            "app.services.embeddings.embedding_service.SentenceTransformer",
            side_effect=OSError("no model files"),
        ):
            with pytest.raises(EmbeddingModelLoadError) as error:
                EmbeddingService().generate_embeddings([make_chunk(0, "Alpha")])
    finally:
        get_settings.cache_clear()

    assert "from its local folder" in str(error.value)
    assert "revision" not in str(error.value)
