"""Evaluation dataset schema, loading and verification against the source PDFs.

The dataset is a single JSON file (see ``evaluation/datasets/eval_dataset.json``
and the README). Relevant evidence is identified by verbatim quotes and page
numbers, not by chunk indexes, so it stays valid if chunking settings change.
``verify_evidence_in_pdfs`` checks that every quote really appears on the page
it names; the pipeline later checks that every quote is fully contained in at
least one stored chunk.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.document_processing.pdf_extractor import extract_pdf_text


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVALUATION_DIR / "datasets" / "eval_dataset.json"
DEFAULT_DOCUMENTS_DIR = EVALUATION_DIR / "datasets" / "documents"
# Held-out set (v1.1.0): independent documents and questions, never used for tuning.
HELDOUT_DATASET_DIR = EVALUATION_DIR / "datasets" / "heldout_v1_1"
HELDOUT_DATASET_PATH = HELDOUT_DATASET_DIR / "eval_dataset.json"
HELDOUT_DOCUMENTS_DIR = HELDOUT_DATASET_DIR / "documents"

# Quotes must be short enough to be fully contained in a single chunk; see
# ``evaluation.pipeline.verify_evidence_chunk_coverage``.
MAX_EVIDENCE_LENGTH = 180

Category = Literal[
    "factual",
    "multi_section",
    "numeric",
    "date",
    "comparison",
    "distractor",
    "identifier",  # exact identifiers: IP addresses, ports, codes, ticket numbers, endpoints
    "unanswerable",
]


class DatasetError(ValueError):
    """Raised when the dataset file is missing, malformed or inconsistent with the PDFs."""


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs and casefold; used to match evidence quotes in text."""

    return re.sub(r"\s+", " ", text).strip().casefold()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Evidence(_StrictModel):
    """A verbatim quote from one page that a correct answer depends on."""

    evidence_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    text: str = Field(min_length=10, max_length=MAX_EVIDENCE_LENGTH)


class DatasetDocument(_StrictModel):
    document_key: str = Field(pattern=r"^[a-z0-9_]+$")
    filename: str = Field(pattern=r"^[A-Za-z0-9_.-]+\.pdf$")
    title: str = Field(min_length=1)


class EvaluationCase(_StrictModel):
    """One question with its expected answer and relevant evidence."""

    case_id: str = Field(pattern=r"^[A-Z]+-\d{3}$")
    document_key: str
    categories: tuple[Category, ...] = Field(min_length=1)
    question: str = Field(min_length=1, max_length=1000)
    answerable: bool
    expected_answer: str = Field(min_length=1)
    key_facts: tuple[tuple[str, ...], ...] = ()
    evidence: tuple[Evidence, ...] = ()
    notes: str | None = None

    @field_validator("key_facts")
    @classmethod
    def _key_facts_have_alternatives(cls, key_facts: tuple[tuple[str, ...], ...]):
        for alternatives in key_facts:
            if not alternatives or any(not item.strip() for item in alternatives):
                raise ValueError("each key fact needs at least one non-empty alternative")
        return key_facts

    @model_validator(mode="after")
    def _answerability_is_consistent(self) -> "EvaluationCase":
        is_unanswerable_category = "unanswerable" in self.categories
        if self.answerable:
            if is_unanswerable_category:
                raise ValueError("an answerable case cannot have the 'unanswerable' category")
            if not self.evidence:
                raise ValueError("an answerable case needs at least one evidence item")
            if not self.key_facts:
                raise ValueError("an answerable case needs at least one key fact")
        else:
            if not is_unanswerable_category:
                raise ValueError("an unanswerable case must have the 'unanswerable' category")
            if self.evidence or self.key_facts:
                raise ValueError("an unanswerable case must not have evidence or key facts")
        ids = [item.evidence_id for item in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence_id values must be unique within a case")
        return self

    @property
    def relevant_pages(self) -> tuple[int, ...]:
        return tuple(sorted({item.page for item in self.evidence}))


class EvaluationDataset(_StrictModel):
    dataset_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = ""
    documents: tuple[DatasetDocument, ...] = Field(min_length=1)
    cases: tuple[EvaluationCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _references_are_consistent(self) -> "EvaluationDataset":
        keys = [document.document_key for document in self.documents]
        filenames = [document.filename for document in self.documents]
        for label, values in (("document_key", keys), ("filename", filenames)):
            duplicates = [value for value, count in Counter(values).items() if count > 1]
            if duplicates:
                raise ValueError(f"duplicate {label}: {', '.join(duplicates)}")

        case_ids = [case.case_id for case in self.cases]
        duplicates = [value for value, count in Counter(case_ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate case_id: {', '.join(duplicates)}")

        evidence_ids = [item.evidence_id for case in self.cases for item in case.evidence]
        duplicates = [value for value, count in Counter(evidence_ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate evidence_id: {', '.join(duplicates)}")

        known = set(keys)
        for case in self.cases:
            if case.document_key not in known:
                raise ValueError(f"case {case.case_id} refers to unknown document {case.document_key!r}")
        return self

    def document(self, document_key: str) -> DatasetDocument:
        for document in self.documents:
            if document.document_key == document_key:
                return document
        raise KeyError(document_key)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> EvaluationDataset:
    """Read and validate the dataset file. Raises ``DatasetError`` on any problem."""

    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"Dataset file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Dataset file is not valid JSON: {exc}") from exc

    try:
        return EvaluationDataset.model_validate(raw)
    except ValueError as exc:
        raise DatasetError(f"Dataset does not match the schema: {exc}") from exc


def verify_evidence_in_pdfs(
    dataset: EvaluationDataset,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
) -> dict[str, int]:
    """Check that every PDF exists and every evidence quote is on its stated page.

    Uses the production PDF extractor. Returns the page count of each document
    and raises ``DatasetError`` listing every problem found.
    """

    problems: list[str] = []
    page_counts: dict[str, int] = {}
    page_texts: dict[str, list[str]] = {}

    for document in dataset.documents:
        path = Path(documents_dir) / document.filename
        if not path.is_file():
            problems.append(f"missing PDF {document.filename}; run python -m evaluation.generate_pdfs")
            continue
        pages = extract_pdf_text(path)
        page_counts[document.document_key] = len(pages)
        page_texts[document.document_key] = [normalize_whitespace(page.text) for page in pages]

    for case in dataset.cases:
        texts = page_texts.get(case.document_key)
        if texts is None:
            continue
        for item in case.evidence:
            if item.page > len(texts):
                problems.append(f"{item.evidence_id}: page {item.page} does not exist")
            elif normalize_whitespace(item.text) not in texts[item.page - 1]:
                problems.append(f"{item.evidence_id}: quote not found on page {item.page}")

    if problems:
        raise DatasetError("Dataset does not match the PDFs:\n  " + "\n  ".join(problems))
    return page_counts
