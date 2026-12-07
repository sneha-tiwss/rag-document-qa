"""Schemas for asking questions about one document."""

from pydantic import BaseModel, Field, field_validator

from app.schemas.document_search import check_query_text, check_top_k


class DocumentAskRequest(BaseModel):
    """A question to answer from one document.

    Validated like the search endpoint: ``question`` must contain
    non-whitespace text of at most ``MAX_QUERY_LENGTH`` characters, and
    ``top_k`` (chunks retrieved as context) defaults to ``RETRIEVAL_TOP_K``
    and may be at most ``MAX_RETRIEVAL_TOP_K``.
    """

    question: str
    top_k: int | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        return check_query_text(question, "question")

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, top_k: int | None) -> int | None:
        return check_top_k(top_k)


class AnswerSourceResponse(BaseModel):
    """A retrieved chunk that was given to the LLM as context.

    Built directly from retrieval results, never from LLM output.
    """

    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    similarity_score: float
    text: str


class DocumentAskResponse(BaseModel):
    """A grounded answer and the retrieved chunks it was based on.

    ``provider`` and ``model`` are null when no relevant chunks were found,
    because no LLM is called in that case.
    """

    document_id: str
    question: str
    answer: str
    provider: str | None
    model: str | None
    source_count: int = Field(ge=0)
    sources: list[AnswerSourceResponse]
