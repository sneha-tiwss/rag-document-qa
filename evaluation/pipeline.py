"""Evaluation pipeline: ingest the synthetic PDFs and evaluate retrieval and answers.

The pipeline exercises the production code path, without the HTTP layer:

* ingestion repeats the upload endpoint's steps with its own helpers:
  ``extract_pdf_text`` -> ``chunk_extracted_pages`` -> ``embed_chunks``
  (``EmbeddingService``) -> ``store_embeddings`` -> ``record_document_completion``;
* retrieval follows ``retrieve_document_chunks``, the function shared by the
  search and ask endpoints, step by step and with the same helpers
  (``find_document_record``, ``embed_search_query``, then ``search_chunks`` for
  semantic or ``hybrid_search_chunks`` for hybrid, then
  ``ensure_single_document``). The mode is chosen explicitly instead of from
  ``RETRIEVAL_MODE``, and with ``--retrieval-mode both`` the query is embedded
  once and both modes search the same ingested documents with the same vector;
* answers, when enabled, follow the ask endpoint: the fixed "no relevant
  information" reply for empty retrieval, otherwise ``build_answer_prompt`` and
  ``generate_answer`` with a provider from ``create_llm_provider``.

All vectors are written to a new temporary local Qdrant directory, never to the
configured ``QDRANT_LOCAL_STORAGE_PATH``. The directory and its client are
removed when the run ends, including after a failure, so repeated runs never
accumulate vectors or completion records.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import tempfile

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.api.routes.documents import (
    DOCUMENT_NOT_FOUND,
    NO_RELEVANT_INFORMATION_ANSWER,
    embed_chunks,
    embed_search_query,
    ensure_single_document,
    find_document_record,
    generate_answer,
    hybrid_search_chunks,
    record_document_completion,
    search_chunks,
    store_embeddings,
)
from app.core.config import get_settings, is_local_model_path
from app.llm.base.base_provider import BaseLLMProvider
from app.llm.provider_factory import create_llm_provider
from app.services.document_processing.pdf_extractor import extract_pdf_text
from app.services.document_processing.text_chunker import TextChunk, chunk_extracted_pages
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.rag.answer_prompt import build_answer_prompt
from app.services.retrieval.semantic_retriever import RetrievedChunk
from app.vector_store.provider import VectorStoreProvider
from app.vector_store.qdrant_vector_store import QdrantVectorStore
from evaluation.answer_checks import AnswerCheck, check_answer, check_sources
from evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DOCUMENTS_DIR,
    EVALUATION_DIR,
    EvaluationCase,
    EvaluationDataset,
    file_sha256,
    load_dataset,
    verify_evidence_in_pdfs,
)
from evaluation.judge import JudgeResult, judge_answer
from evaluation.metrics import RetrievalMetrics, compute_retrieval_metrics, match_evidence


logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = EVALUATION_DIR / "reports"
EVALUATION_COLLECTION = "rag_evaluation_chunks"
DOCUMENT_ID_PREFIX = "eval-"
RETRIEVAL_MODES = ("semantic", "hybrid")
MODE_CHOICES = (*RETRIEVAL_MODES, "both")


class EvaluationSetupError(RuntimeError):
    """Raised when the evaluation cannot run (bad config, unusable dataset, ingestion failure)."""


@dataclass(frozen=True)
class EvaluationConfig:
    dataset_path: Path = DEFAULT_DATASET_PATH
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    k_values: tuple[int, ...] = (1, 3, 5)
    answer_top_k: int | None = None
    generate_answers: bool = False
    llm_provider: str | None = None
    llm_judge: bool = False
    judge_provider: str | None = None
    retrieval_mode: str = "semantic"

    def modes(self) -> tuple[str, ...]:
        """Retrieval modes to evaluate, primary first ("both" -> semantic, hybrid)."""

        return RETRIEVAL_MODES if self.retrieval_mode == "both" else (self.retrieval_mode,)

    def effective_answer_top_k(self) -> int:
        return get_settings().retrieval_top_k if self.answer_top_k is None else self.answer_top_k

    def retrieval_depth(self) -> int:
        """How many chunks to retrieve per question: enough for every K and for answers."""

        depth = max(self.k_values)
        if self.generate_answers:
            depth = max(depth, self.effective_answer_top_k())
        return depth

    def validate(self) -> None:
        maximum = get_settings().max_retrieval_top_k
        if not self.k_values:
            raise EvaluationSetupError("at least one K value is required")
        for k in (*self.k_values, self.effective_answer_top_k()):
            if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= maximum:
                raise EvaluationSetupError(f"K values must be integers from 1 to {maximum}")
        if self.retrieval_mode not in MODE_CHOICES:
            raise EvaluationSetupError(f"retrieval mode must be one of: {', '.join(MODE_CHOICES)}")
        if self.retrieval_mode == "both" and self.generate_answers:
            raise EvaluationSetupError("answer generation supports a single retrieval mode, not 'both'")
        if self.llm_judge and not self.generate_answers:
            raise EvaluationSetupError("the LLM judge needs generated answers; enable answer generation")
        output = Path(self.output_dir).resolve()
        protected = Path(self.documents_dir).resolve()
        dataset_dir = Path(self.dataset_path).resolve().parent
        for directory in {protected, dataset_dir}:
            if output == directory or directory in output.parents:
                raise EvaluationSetupError("reports must not be written inside the dataset directories")


# ---------------------------------------------------------------- storage


@dataclass
class IsolatedStore:
    provider: VectorStoreProvider
    storage_path: Path
    collection_name: str


def _overlaps(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


@contextmanager
def isolated_vector_store(
    base_dir: Path | None = None,
    collection_name: str = EVALUATION_COLLECTION,
) -> Iterator[IsolatedStore]:
    """Create a temporary local Qdrant store and always remove it afterwards.

    Refuses to run if the temporary directory overlaps the configured
    production storage path. The provider owns, and closes, the store and its
    client before the directory is deleted.
    """

    production = Path(get_settings().qdrant_local_storage_path).resolve()
    storage_path = Path(tempfile.mkdtemp(prefix="rag-eval-qdrant-", dir=base_dir)).resolve()
    provider: VectorStoreProvider | None = None
    try:
        if _overlaps(storage_path, production):
            raise EvaluationSetupError("temporary evaluation storage overlaps the production Qdrant path")
        provider = VectorStoreProvider(
            factory=lambda: QdrantVectorStore(
                collection_name=collection_name,
                storage_path=str(storage_path),
            )
        )
        yield IsolatedStore(provider=provider, storage_path=storage_path, collection_name=collection_name)
    finally:
        if provider is not None:
            try:
                provider.close()
            except Exception:
                logger.warning("Failed to close the evaluation vector store", exc_info=True)
        shutil.rmtree(storage_path, ignore_errors=True)
        if storage_path.exists():
            logger.warning("Temporary evaluation storage could not be fully removed: %s", storage_path)


# ---------------------------------------------------------------- results


@dataclass
class IngestedDocument:
    document_key: str
    document_id: str
    filename: str
    sha256: str
    page_count: int
    chunks: list[TextChunk]


@dataclass
class CaseResult:
    case: EvaluationCase
    document_id: str
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    retrieval_error: str | None = None
    evidence_matches: list[set[str]] = field(default_factory=list)
    metrics: dict[int, RetrievalMetrics] = field(default_factory=dict)
    answer: str | None = None
    answer_provider: str | None = None
    answer_model: str | None = None
    answer_sources: list[RetrievedChunk] = field(default_factory=list)
    answer_error: str | None = None
    answer_check: AnswerCheck | None = None
    judge: JudgeResult | None = None


@dataclass
class EvaluationRun:
    config: EvaluationConfig
    dataset: EvaluationDataset
    dataset_sha256: str
    documents: list[IngestedDocument]
    evidence_chunks: dict[str, list[int]]
    cases: list[CaseResult]
    started_at: str
    finished_at: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    # Results per evaluated mode; ``cases`` holds the primary (first) mode's results.
    results_by_mode: dict[str, list[CaseResult]] = field(default_factory=dict)
    hybrid_candidate_k: int | None = None
    rrf_k: int | None = None
    # Pinned Hugging Face commit of ``embedding_model``. None when no revision
    # applied: a local model folder, or a run built without one (in tests).
    embedding_model_revision: str | None = None

    def mode_results(self) -> dict[str, list[CaseResult]]:
        return self.results_by_mode or {self.config.modes()[0]: self.cases}


def _http_error(exc: HTTPException) -> str:
    return f"HTTP {exc.status_code}: {exc.detail}"


# ---------------------------------------------------------------- stages


async def ingest_document(
    provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    pdf_path: Path,
    document_id: str,
    filename: str,
) -> list[TextChunk]:
    """Store one PDF exactly as the upload endpoint does, under a fixed document ID."""

    content = pdf_path.read_bytes()
    pages = await run_in_threadpool(extract_pdf_text, content)
    chunks = chunk_extracted_pages(pages, document_id=document_id, original_filename=filename)
    embedded = await embed_chunks(embedding_service, chunks)
    stored = await store_embeddings(provider, embedded, document_id)
    await record_document_completion(provider, document_id, stored, filename)
    return chunks


def verify_evidence_chunk_coverage(
    dataset: EvaluationDataset,
    documents: dict[str, IngestedDocument],
) -> dict[str, list[int]]:
    """Map every evidence quote to the chunk indexes that fully contain it.

    Raises if a quote is not wholly inside any chunk on its page: retrieval
    could then never find it, and its metrics would be meaningless. The chunk
    indexes are derived here, at run time, rather than stored in the dataset.
    """

    coverage: dict[str, list[int]] = {}
    problems: list[str] = []
    for case in dataset.cases:
        document = documents[case.document_key]
        for item in case.evidence:
            page_chunks = [chunk for chunk in document.chunks if chunk.page_number == item.page]
            matches = match_evidence([chunk.text for chunk in page_chunks], {item.evidence_id: item.text})
            indexes = [chunk.chunk_index for chunk, found in zip(page_chunks, matches) if found]
            if not indexes:
                problems.append(f"{item.evidence_id} is split across chunk boundaries")
            coverage[item.evidence_id] = indexes
    if problems:
        raise EvaluationSetupError(
            "Evidence quotes must fit inside one chunk; shorten them or increase CHUNK_OVERLAP:\n  "
            + "\n  ".join(problems)
        )
    return coverage


@dataclass
class ModeRetrieval:
    chunks: list[RetrievedChunk] = field(default_factory=list)
    error: str | None = None


async def retrieve_for_modes(
    provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    document_id: str,
    question: str,
    top_k: int,
    modes: tuple[str, ...],
) -> dict[str, ModeRetrieval]:
    """Retrieve with each mode, like ``retrieve_document_chunks`` but mode-explicit.

    The completion record is checked and the query embedded once, outside any
    per-mode work. A failure there applies to every mode; a failure in one
    mode's search is recorded for that mode only.
    """

    try:
        record = await find_document_record(provider, document_id)
        if record is None:
            raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)
        if record.chunk_count == 0:
            return {mode: ModeRetrieval() for mode in modes}
        query_vector = await embed_search_query(embedding_service, document_id, question)
    except HTTPException as exc:
        return {mode: ModeRetrieval(error=_http_error(exc)) for mode in modes}

    results: dict[str, ModeRetrieval] = {}
    for mode in modes:
        try:
            if mode == "hybrid":
                chunks = await hybrid_search_chunks(
                    provider, embedding_service, document_id, question, query_vector, record.chunk_count, top_k
                )
            else:
                chunks = await search_chunks(provider, embedding_service, document_id, query_vector, top_k)
            ensure_single_document(chunks, document_id)
            results[mode] = ModeRetrieval(chunks=chunks)
        except HTTPException as exc:
            results[mode] = ModeRetrieval(error=_http_error(exc))
    return results


async def score_case(
    case: EvaluationCase,
    document_id: str,
    retrieval: ModeRetrieval,
    config: EvaluationConfig,
    answer_factory: Callable[[], BaseLLMProvider] | None,
    judge_factory: Callable[[], BaseLLMProvider] | None,
) -> CaseResult:
    """Compute retrieval metrics for one mode's results, then optional answers and judging."""

    result = CaseResult(case=case, document_id=document_id)
    evidence_texts = {item.evidence_id: item.text for item in case.evidence}
    evidence_ids = list(evidence_texts)

    # A retrieval error counts as empty retrieval (all metrics 0) and is listed.
    result.retrieved = list(retrieval.chunks)
    result.retrieval_error = retrieval.error

    result.evidence_matches = match_evidence([chunk.text for chunk in result.retrieved], evidence_texts)
    result.metrics = {
        k: compute_retrieval_metrics(result.evidence_matches, evidence_ids, k) for k in config.k_values
    }

    if answer_factory is None or result.retrieval_error is not None:
        return result

    # The ask endpoint retrieves answer_top_k chunks; Qdrant's local search is
    # exact, so the first answer_top_k of a deeper search are the same chunks.
    sources = result.retrieved[: config.effective_answer_top_k()]
    result.answer_sources = sources
    if not sources:
        result.answer = NO_RELEVANT_INFORMATION_ANSWER
    else:
        try:
            response = await generate_answer(answer_factory, build_answer_prompt(case.question, sources), document_id)
        except HTTPException as exc:
            result.answer_error = _http_error(exc)
            return result
        result.answer = response.content.strip()
        result.answer_provider = response.provider
        result.answer_model = response.model

    source_matches = result.evidence_matches[: len(sources)]
    source_check = check_sources(
        answer=result.answer,
        source_document_ids=[chunk.document_id for chunk in sources],
        source_pages=[chunk.page_number for chunk in sources],
        source_evidence=source_matches,
        document_id=document_id,
        evidence_ids=evidence_ids,
        expected_pages=case.relevant_pages,
    )
    result.answer_check = check_answer(
        answer=result.answer,
        expected_answer=case.expected_answer,
        key_facts=case.key_facts,
        answerable=case.answerable,
        sources=source_check,
    )

    if judge_factory is not None:
        result.judge = await run_in_threadpool(
            lambda: judge_answer(
                judge_factory,
                question=case.question,
                reference_answer=case.expected_answer,
                answerable=case.answerable,
                context_chunks=[chunk.text for chunk in sources],
                candidate_answer=result.answer,
            )
        )
    return result




async def evaluate_case_modes(
    case: EvaluationCase,
    document_id: str,
    provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    config: EvaluationConfig,
    answer_factory: Callable[[], BaseLLMProvider] | None,
    judge_factory: Callable[[], BaseLLMProvider] | None,
) -> dict[str, CaseResult]:
    retrievals = await retrieve_for_modes(
        provider, embedding_service, document_id, case.question, config.retrieval_depth(), config.modes()
    )
    return {
        mode: await score_case(case, document_id, retrievals[mode], config, answer_factory, judge_factory)
        for mode in config.modes()
    }


async def evaluate_case(
    case: EvaluationCase,
    document_id: str,
    provider: VectorStoreProvider,
    embedding_service: EmbeddingService,
    config: EvaluationConfig,
    answer_factory: Callable[[], BaseLLMProvider] | None,
    judge_factory: Callable[[], BaseLLMProvider] | None,
) -> CaseResult:
    """Evaluate one case with the primary retrieval mode."""

    results = await evaluate_case_modes(
        case, document_id, provider, embedding_service, config, answer_factory, judge_factory
    )
    return results[config.modes()[0]]


async def run_evaluation(
    config: EvaluationConfig,
    *,
    embedding_service: EmbeddingService | None = None,
    answer_factory: Callable[[], BaseLLMProvider] | None = None,
    judge_factory: Callable[[], BaseLLMProvider] | None = None,
    store_base_dir: Path | None = None,
) -> EvaluationRun:
    """Run the full evaluation in an isolated store and return all results.

    ``answer_factory`` and ``judge_factory`` default to ``create_llm_provider``
    with the configured provider names, and are only used when the matching
    option is enabled. No LLM is contacted unless answers are enabled.
    """

    config.validate()
    settings = get_settings()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    dataset = load_dataset(config.dataset_path)
    page_counts = verify_evidence_in_pdfs(dataset, config.documents_dir)
    embedding_service = embedding_service or EmbeddingService()

    if config.generate_answers:
        answer_factory = answer_factory or (lambda: create_llm_provider(config.llm_provider))
    else:
        answer_factory = None
    if config.llm_judge:
        judge_factory = judge_factory or (lambda: create_llm_provider(config.judge_provider))
    else:
        judge_factory = None

    with isolated_vector_store(store_base_dir) as store:
        ingested: dict[str, IngestedDocument] = {}
        for document in dataset.documents:
            path = Path(config.documents_dir) / document.filename
            document_id = f"{DOCUMENT_ID_PREFIX}{document.document_key}"
            try:
                chunks = await ingest_document(
                    store.provider, embedding_service, path, document_id, document.filename
                )
            except HTTPException as exc:
                raise EvaluationSetupError(
                    f"Ingesting {document.filename} failed ({_http_error(exc)})"
                ) from exc
            ingested[document.document_key] = IngestedDocument(
                document_key=document.document_key,
                document_id=document_id,
                filename=document.filename,
                sha256=file_sha256(path),
                page_count=page_counts[document.document_key],
                chunks=chunks,
            )

        evidence_chunks = verify_evidence_chunk_coverage(dataset, ingested)

        results_by_mode: dict[str, list[CaseResult]] = {mode: [] for mode in config.modes()}
        for case in dataset.cases:
            per_mode = await evaluate_case_modes(
                case,
                ingested[case.document_key].document_id,
                store.provider,
                embedding_service,
                config,
                answer_factory,
                judge_factory,
            )
            for mode, result in per_mode.items():
                results_by_mode[mode].append(result)

    return EvaluationRun(
        config=config,
        dataset=dataset,
        dataset_sha256=file_sha256(Path(config.dataset_path)),
        documents=list(ingested.values()),
        evidence_chunks=evidence_chunks,
        cases=results_by_mode[config.modes()[0]],
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        embedding_model=settings.embedding_model_name,
        embedding_model_revision=(
            None if is_local_model_path(settings.embedding_model_name) else settings.embedding_model_revision
        ),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        results_by_mode=results_by_mode,
        hybrid_candidate_k=settings.hybrid_candidate_k if "hybrid" in config.modes() else None,
        rrf_k=settings.rrf_k if "hybrid" in config.modes() else None,
    )
