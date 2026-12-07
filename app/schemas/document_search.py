"""Schemas for document search requests and responses."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings


def check_query_text(value: str, field_name: str) -> str:
    """Reject empty, whitespace-only or overly long query text (``MAX_QUERY_LENGTH``)."""

    if not value.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace")
    max_length = get_settings().max_query_length
    if len(value) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return value


def check_top_k(top_k: int | None) -> int | None:
    """Allow None (use ``RETRIEVAL_TOP_K``) or 1..``MAX_RETRIEVAL_TOP_K``."""

    if top_k is None:
        return None
    maximum = get_settings().max_retrieval_top_k
    if not 1 <= top_k <= maximum:
        raise ValueError(f"top_k must be between 1 and {maximum}")
    return top_k


class DocumentSearchRequest(BaseModel):
    """A question to search one document with.

    Limits come from ``MAX_QUERY_LENGTH`` and ``MAX_RETRIEVAL_TOP_K``. When
    ``top_k`` is omitted, ``RETRIEVAL_TOP_K`` is used.
    """

    query: str
    top_k: int | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        return check_query_text(query, "query")

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, top_k: int | None) -> int | None:
        return check_top_k(top_k)


class SearchResultResponse(BaseModel):
    """One retrieved chunk with its similarity score."""

    text: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    similarity_score: float
    metadata: dict[str, Any]


class DocumentSearchResponse(BaseModel):
    """Most relevant chunks of one document, in retrieval order."""

    document_id: str
    query: str
    result_count: int = Field(ge=0)
    results: list[SearchResultResponse]
