"""Application configuration management."""

from functools import lru_cache
import os
import re
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Hugging Face commit of DEFAULT_EMBEDDING_MODEL_NAME that produced the archived
# evaluation reports. A commit hash, unlike a branch such as "main", always
# resolves to the same files. It belongs to that repository only.
DEFAULT_EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def is_local_model_path(model_name: str) -> bool:
    """Whether Sentence Transformers will load ``model_name`` from a local folder.

    Uses the same test as Sentence Transformers (an existing directory). A
    local folder is loaded as it is: a Hugging Face revision does not apply.
    """

    return os.path.isdir(model_name)


class Settings(BaseSettings):
    """Environment-backed settings for the RAG application."""

    app_name: str = "RAG Document Q&A System"
    app_environment: str = "development"
    api_prefix: str = "/api/v1"

    default_llm_provider: Literal["ollama", "gemini"] = "ollama"
    gemini_api_key: SecretStr | None = None

    ollama_base_url: str = "http://localhost:11434"
    ollama_model_name: str = "llama3.2"
    # Seconds to wait for one Ollama answer. CPU-only inference of a full
    # answer prompt can take well over 30 seconds.
    ollama_timeout_seconds: float = Field(default=120.0, gt=0, le=3600, allow_inf_nan=False)
    gemini_model_name: str = "gemini-3.8-flash"

    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME
    # Full commit hash of EMBEDDING_MODEL_NAME's Hugging Face repository. Change
    # it together with the model name; branch and tag names are rejected. Not
    # used when EMBEDDING_MODEL_NAME is a local model folder.
    embedding_model_revision: str = DEFAULT_EMBEDDING_MODEL_REVISION
    qdrant_collection_name: str = "rag_documents"
    qdrant_local_storage_path: str = "./data/qdrant"

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    max_retrieval_top_k: int = Field(default=50, gt=0)
    # Retrieval mode for search and ask. "hybrid" (default) fuses vector search
    # with BM25 keyword search using RRF; "semantic" uses vector search only.
    retrieval_mode: Literal["semantic", "hybrid"] = "hybrid"
    # Hybrid only: keyword (BM25) candidates fused per query. The semantic
    # list is max(top_k, hybrid_candidate_k) deep; the keyword list is at most
    # hybrid_candidate_k deep.
    hybrid_candidate_k: int = Field(default=20, gt=0, le=1000)
    # Hybrid only: the Reciprocal Rank Fusion constant k.
    rrf_k: int = Field(default=60, gt=0, le=1000)
    max_query_length: int = Field(default=1000, gt=0)
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("embedding_model_revision")
    @classmethod
    def validate_embedding_model_revision(cls, revision: str) -> str:
        revision = revision.strip()
        if not _COMMIT_HASH.fullmatch(revision):
            raise ValueError(
                "embedding_model_revision must be a full 40-character lowercase "
                "hexadecimal commit hash of the embedding model's Hugging Face "
                "repository; branch or tag names such as 'main' are not accepted "
                "because they can change"
            )
        return revision

    @model_validator(mode="after")
    def validate_embedding_model_revision_matches_model(self) -> "Settings":
        """Reject another Hugging Face model paired with the default model's commit.

        That commit exists only in the default model's repository, so reusing it
        for another model would fail at the first upload or search instead of
        at startup. Local model folders take no revision and are not checked.
        """

        name = self.embedding_model_name.strip()
        is_default_model = name in (
            DEFAULT_EMBEDDING_MODEL_NAME,
            DEFAULT_EMBEDDING_MODEL_NAME.split("/", 1)[1],  # the short form Sentence Transformers expands
        )
        if (
            not is_default_model
            and not is_local_model_path(name)
            and self.embedding_model_revision == DEFAULT_EMBEDDING_MODEL_REVISION
        ):
            raise ValueError(
                f"EMBEDDING_MODEL_NAME is '{name}', but EMBEDDING_MODEL_REVISION is still the "
                f"default commit of {DEFAULT_EMBEDDING_MODEL_NAME}, which does not exist in that "
                "model's repository. Set EMBEDDING_MODEL_REVISION to the full 40-character commit "
                f"hash of '{name}' on Hugging Face."
            )
        return self

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @model_validator(mode="after")
    def validate_retrieval_top_k(self) -> "Settings":
        if self.retrieval_top_k > self.max_retrieval_top_k:
            raise ValueError("retrieval_top_k must not exceed max_retrieval_top_k")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""

    return Settings()
