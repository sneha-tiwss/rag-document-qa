"""Tests for application configuration management."""

import pytest
from pydantic import ValidationError

from app.core.config import (
    DEFAULT_EMBEDDING_MODEL_REVISION,
    Settings,
    get_settings,
    is_local_model_path,
)


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def test_default_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "APP_NAME",
        "APP_ENVIRONMENT",
        "API_PREFIX",
        "DEFAULT_LLM_PROVIDER",
        "GEMINI_API_KEY",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL_NAME",
        "OLLAMA_TIMEOUT_SECONDS",
        "GEMINI_MODEL_NAME",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_MODEL_REVISION",
        "QDRANT_COLLECTION_NAME",
        "QDRANT_LOCAL_STORAGE_PATH",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RETRIEVAL_TOP_K",
        "MAX_RETRIEVAL_TOP_K",
        "MAX_QUERY_LENGTH",
        "MAX_UPLOAD_SIZE_BYTES",
        "RETRIEVAL_MODE",
        "HYBRID_CANDIDATE_K",
        "RRF_K",
    ):
        monkeypatch.delenv(name, raising=False)

    clear_settings_cache()
    settings = get_settings()

    assert settings.app_name == "RAG Document Q&A System"
    assert settings.app_environment == "development"
    assert settings.api_prefix == "/api/v1"
    assert settings.default_llm_provider == "ollama"
    assert settings.gemini_api_key is None
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model_name == "llama3.2"
    assert settings.ollama_timeout_seconds == 120.0
    assert settings.gemini_model_name == "gemini-3.8-flash"
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_model_revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert settings.qdrant_collection_name == "rag_documents"
    assert settings.qdrant_local_storage_path == "./data/qdrant"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    assert settings.retrieval_top_k == 5
    assert settings.max_retrieval_top_k == 50
    assert settings.max_query_length == 1000
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024
    assert settings.retrieval_mode == "hybrid"
    assert settings.hybrid_candidate_k == 20
    assert settings.rrf_k == 60


def test_environment_variable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_NAME", "Document Assistant")
    monkeypatch.setenv("APP_ENVIRONMENT", "test")
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    monkeypatch.setenv("CHUNK_SIZE", "750")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "3")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "524288")

    settings = Settings()

    assert settings.app_name == "Document Assistant"
    assert settings.app_environment == "test"
    assert settings.default_llm_provider == "gemini"
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-secret"
    assert settings.chunk_size == 750
    assert settings.chunk_overlap == 100
    assert settings.retrieval_top_k == 3
    assert settings.max_upload_size_bytes == 524288


def test_ollama_timeout_defaults_to_120_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)

    assert Settings(_env_file=None).ollama_timeout_seconds == 120.0


@pytest.mark.parametrize(("value", "expected"), [("45", 45.0), ("300.5", 300.5)])
def test_ollama_timeout_can_be_overridden_by_environment(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: float
) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", value)

    assert Settings(_env_file=None).ollama_timeout_seconds == expected


@pytest.mark.parametrize("value", ["0", "-5", "3601", "inf", "nan", "soon"])
def test_invalid_ollama_timeout_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_documents_the_ollama_timeout() -> None:
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "OLLAMA_TIMEOUT_SECONDS=120" in lines


def test_settings_accessor_is_cached() -> None:
    clear_settings_cache()
    first = get_settings()
    second = get_settings()

    assert first is second


def test_invalid_llm_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(default_llm_provider="unknown")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("chunk_size", 0),
        ("chunk_overlap", -1),
        ("retrieval_top_k", 0),
        ("max_retrieval_top_k", 0),
        ("max_query_length", 0),
        ("max_upload_size_bytes", 0),
    ),
)
def test_numeric_settings_validation(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap must be smaller"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_retrieval_top_k_must_not_exceed_maximum() -> None:
    with pytest.raises(ValidationError, match="retrieval_top_k must not exceed"):
        Settings(retrieval_top_k=10, max_retrieval_top_k=5)


def test_retrieval_limits_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_RETRIEVAL_TOP_K", "20")
    monkeypatch.setenv("MAX_QUERY_LENGTH", "300")

    settings = Settings()

    assert settings.max_retrieval_top_k == 20
    assert settings.max_query_length == 300


@pytest.fixture
def clean_retrieval_env(monkeypatch: pytest.MonkeyPatch):
    for name in ("RETRIEVAL_MODE", "HYBRID_CANDIDATE_K", "RRF_K", "RETRIEVAL_TOP_K"):
        monkeypatch.delenv(name, raising=False)
    clear_settings_cache()
    yield monkeypatch
    clear_settings_cache()


def test_retrieval_mode_defaults_to_hybrid(clean_retrieval_env) -> None:
    settings = get_settings()

    assert settings.retrieval_mode == "hybrid"
    assert (settings.hybrid_candidate_k, settings.rrf_k) == (20, 60)


def test_explicit_semantic_mode_overrides_the_hybrid_default(clean_retrieval_env) -> None:
    clean_retrieval_env.setenv("RETRIEVAL_MODE", "semantic")

    assert get_settings().retrieval_mode == "semantic"


def test_env_example_documents_hybrid_as_the_default() -> None:
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "RETRIEVAL_MODE=hybrid" in lines
    assert "HYBRID_CANDIDATE_K=20" in lines and "RRF_K=60" in lines


@pytest.mark.parametrize("value", ["hybrid", "semantic"])
def test_retrieval_mode_accepts_semantic_and_hybrid(clean_retrieval_env, value) -> None:
    clean_retrieval_env.setenv("RETRIEVAL_MODE", value)

    assert get_settings().retrieval_mode == value


@pytest.mark.parametrize("value", ["keyword", "bm25", "", "Hybrid ", "semantic,hybrid"])
def test_invalid_retrieval_mode_is_rejected(clean_retrieval_env, value) -> None:
    clean_retrieval_env.setenv("RETRIEVAL_MODE", value)

    with pytest.raises(ValidationError, match="retrieval_mode"):
        get_settings()


def test_hybrid_parameters_can_be_overridden(clean_retrieval_env) -> None:
    clean_retrieval_env.setenv("RETRIEVAL_MODE", "hybrid")
    clean_retrieval_env.setenv("HYBRID_CANDIDATE_K", "40")
    clean_retrieval_env.setenv("RRF_K", "30")

    settings = get_settings()

    assert (settings.retrieval_mode, settings.hybrid_candidate_k, settings.rrf_k) == ("hybrid", 40, 30)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HYBRID_CANDIDATE_K", "0"),
        ("HYBRID_CANDIDATE_K", "-5"),
        ("HYBRID_CANDIDATE_K", "1001"),
        ("HYBRID_CANDIDATE_K", "2.5"),
        ("HYBRID_CANDIDATE_K", "many"),
        ("RRF_K", "0"),
        ("RRF_K", "-1"),
        ("RRF_K", "1001"),
        ("RRF_K", "60.5"),
    ],
)
def test_invalid_hybrid_parameters_are_rejected(clean_retrieval_env, name, value) -> None:
    clean_retrieval_env.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        get_settings()


def test_candidate_k_below_top_k_is_allowed_because_the_retriever_raises_it(clean_retrieval_env) -> None:
    # The hybrid retriever always uses max(top_k, HYBRID_CANDIDATE_K) candidates.
    clean_retrieval_env.setenv("RETRIEVAL_TOP_K", "10")
    clean_retrieval_env.setenv("HYBRID_CANDIDATE_K", "3")

    settings = get_settings()

    assert (settings.retrieval_top_k, settings.hybrid_candidate_k) == (10, 3)


# ---------------------------------------------------------------- embedding model revision

VERIFIED_MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def test_embedding_model_revision_defaults_to_the_verified_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)

    assert DEFAULT_EMBEDDING_MODEL_REVISION == VERIFIED_MINILM_REVISION
    assert Settings(_env_file=None).embedding_model_revision == VERIFIED_MINILM_REVISION


def test_embedding_model_revision_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "example-org/other-model")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", f"  {'0123456789abcdef' * 2}01234567  ")

    settings = Settings(_env_file=None)

    assert settings.embedding_model_name == "example-org/other-model"
    assert settings.embedding_model_revision == "0123456789abcdef" * 2 + "01234567"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "main",
        "v1.0",
        VERIFIED_MINILM_REVISION[:7],  # short hashes are not accepted
        VERIFIED_MINILM_REVISION + "0",
        VERIFIED_MINILM_REVISION.upper(),
        "g" * 40,
    ],
)
def test_invalid_embedding_model_revision_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", value)

    with pytest.raises(ValidationError, match="full 40-character lowercase hexadecimal commit hash"):
        Settings(_env_file=None)


def test_env_example_documents_the_pinned_embedding_revision() -> None:
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8").splitlines()

    assert f"EMBEDDING_MODEL_REVISION={VERIFIED_MINILM_REVISION}" in lines


# ---------------------------------------------------------------- changed embedding model


@pytest.mark.parametrize("name", ["sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"])
def test_default_model_keeps_its_pinned_revision(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", name)
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)

    assert Settings(_env_file=None).embedding_model_revision == VERIFIED_MINILM_REVISION


@pytest.mark.parametrize("explicit", [False, True])
def test_changed_model_without_its_own_revision_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "example-org/other-model")
    if explicit:
        monkeypatch.setenv("EMBEDDING_MODEL_REVISION", VERIFIED_MINILM_REVISION)
    else:
        monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)

    message = str(error.value)
    assert "EMBEDDING_MODEL_NAME is 'example-org/other-model'" in message
    assert "still the default commit of sentence-transformers/all-MiniLM-L6-v2" in message
    assert "Set EMBEDDING_MODEL_REVISION to the full 40-character commit hash of 'example-org/other-model'" in message


def test_changed_model_with_its_own_revision_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "example-org/other-model")
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "d" * 40)

    settings = Settings(_env_file=None)

    assert (settings.embedding_model_name, settings.embedding_model_revision) == ("example-org/other-model", "d" * 40)


def test_local_model_folder_needs_no_revision_of_its_own(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", str(tmp_path))
    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)

    assert is_local_model_path(str(tmp_path))
    assert Settings(_env_file=None).embedding_model_name == str(tmp_path)


def test_local_model_folder_does_not_weaken_revision_format_checks(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "main")

    with pytest.raises(ValidationError, match="full 40-character lowercase hexadecimal commit hash"):
        Settings(_env_file=None)


def test_only_existing_directories_count_as_local_models(tmp_path) -> None:
    file_path = tmp_path / "model.bin"
    file_path.write_bytes(b"")

    assert is_local_model_path(str(tmp_path)) is True
    assert is_local_model_path(str(file_path)) is False
    assert is_local_model_path(str(tmp_path / "missing")) is False
    assert is_local_model_path("sentence-transformers/all-MiniLM-L6-v2") is False
