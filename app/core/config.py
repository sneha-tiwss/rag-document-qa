"""Application configuration management."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    qdrant_collection_name: str = "rag_documents"
    qdrant_local_storage_path: str = "./data/qdrant"

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    max_retrieval_top_k: int = Field(default=50, gt=0)
    # Retrieval mode for search and ask. "hybrid" (default) fuses vector search
    # with BM25 keyword search using RRF; "semantic" uses vector search only.
    retrieval_mode: Literal["semantic", "hybrid"] = "hybrid"
    # Hybrid only: semantic and keyword candidates fused per query. The
    # retriever always uses at least the request's top_k.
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
