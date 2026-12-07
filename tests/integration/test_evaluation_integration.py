"""Integration tests: the evaluation pipeline over the real synthetic PDFs.

Real: PDF extraction, chunking, EmbeddingService, QdrantVectorStore on a
temporary local directory, VectorStoreProvider, SemanticRetriever, the route
helpers shared with the upload/search/ask endpoints, metrics and reports.
Fake: the SentenceTransformer model (deterministic hashed bag-of-words) and the
LLM providers. Real network access is blocked.
"""

import asyncio
from contextlib import contextmanager
import json
from unittest.mock import patch

import httpx
import pytest

from app.core.config import get_settings
from app.services.embeddings.embedding_service import EmbeddingService
from evaluation import pipeline
from evaluation.dataset import DEFAULT_DATASET_PATH, DEFAULT_DOCUMENTS_DIR, file_sha256
from evaluation.generate_pdfs import DOCUMENTS_DIR
from evaluation.pipeline import EvaluationConfig, EvaluationSetupError, run_evaluation
from evaluation.reports import build_report
from evaluation.run_evaluation import main
from tests.evaluation_fakes import HashingEmbeddingModel, ScriptedLLM, first_excerpt


FAKE_SECRET = "AIza-FAKE-SECRET-FOR-TESTS-0000"
VALID_VERDICT = '{"correctness": 4, "faithfulness": 5, "relevance": 4, "abstention_appropriate": true, "rationale": "Fine."}'


@pytest.fixture(autouse=True)
def block_real_network():
    with patch.object(
        httpx.HTTPTransport, "handle_request", side_effect=AssertionError("Real network access is not allowed")
    ):
        yield


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("QDRANT_LOCAL_STORAGE_PATH", str(tmp_path / "production-qdrant"))
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def model():
    fake = HashingEmbeddingModel()
    with patch("app.services.embeddings.embedding_service.get_embedding_model", return_value=fake):
        yield fake


@pytest.fixture
def store_dir(tmp_path):
    path = tmp_path / "eval-tmp"
    path.mkdir()
    return path


@pytest.fixture
def no_llm():
    with patch.object(pipeline, "create_llm_provider", side_effect=AssertionError("LLM must not be called")):
        yield


def answer_reply(prompt: str, system_prompt: str | None) -> str:
    """Echo the top excerpt, an extractive stand-in for a real model."""

    return first_excerpt(prompt)[:400] or "No answer."


def evaluate(store_dir, **config):
    return asyncio.run(run_evaluation(EvaluationConfig(**config), store_base_dir=store_dir))


def test_level_one_retrieval_evaluation_uses_the_real_stack(store_dir, model, no_llm, tmp_path) -> None:
    pdf_hashes = {path.name: file_sha256(path) for path in DOCUMENTS_DIR.glob("*.pdf")}
    dataset_hash = file_sha256(DEFAULT_DATASET_PATH)

    run = evaluate(store_dir, k_values=(1, 3, 5))
    report = build_report(run)

    assert model.calls > 0  # the embedding service really ran
    assert len(run.cases) == 22
    settings = get_settings()
    assert report["configuration"]["embedding_model"] == settings.embedding_model_name
    assert report["configuration"]["embedding_model_revision"] == settings.embedding_model_revision
    assert [document.document_id for document in run.documents] == [
        "eval-travel_policy",
        "eval-gateway_guide",
        "eval-employee_handbook",
        "eval-atlas_report",
    ]
    assert all(document.chunks for document in run.documents)
    # Every evidence quote maps to at least one stored chunk.
    assert all(run.evidence_chunks.values())

    for result in run.cases:
        assert result.retrieval_error is None
        assert 1 <= len(result.retrieved) <= 5
        # Retrieval stays inside the asked document.
        assert {chunk.document_id for chunk in result.retrieved} == {result.document_id}

    overall = report["deterministic"]["retrieval"]["overall"]
    assert overall["k=5"]["questions_evaluated"] == 18
    assert overall["k=5"]["questions_without_evidence"] == 4
    for key in ("k=1", "k=3", "k=5"):
        for metric in ("precision", "recall", "mrr", "hit_rate"):
            assert 0.0 <= overall[key][metric] <= 1.0
    assert overall["k=1"]["recall"] <= overall["k=3"]["recall"] <= overall["k=5"]["recall"]
    assert overall["k=5"]["mrr"] > 0.5  # lexical fake embeddings still rank evidence well

    # Nothing was written to the production path, and temporary storage is gone.
    assert not (tmp_path / "production-qdrant").exists()
    assert list(store_dir.iterdir()) == []
    # Source dataset and PDFs are unchanged.
    assert {path.name: file_sha256(path) for path in DOCUMENTS_DIR.glob("*.pdf")} == pdf_hashes
    assert file_sha256(DEFAULT_DATASET_PATH) == dataset_hash


def test_repeated_runs_are_identical_and_do_not_accumulate_vectors(store_dir, no_llm) -> None:
    stores = []
    point_counts = []
    original_store = pipeline.isolated_vector_store
    original_coverage = pipeline.verify_evidence_chunk_coverage

    @contextmanager
    def capturing_store(*args, **kwargs):
        with original_store(*args, **kwargs) as store:
            stores.append(store)
            yield store

    def count_points_then_verify(dataset, documents):
        # Runs right after ingestion, while the run's store is still open.
        provider = stores[-1].provider
        point_counts.append(provider.run(lambda s: s.client.count(s.collection_name, exact=True).count))
        return original_coverage(dataset, documents)

    with patch.object(pipeline, "isolated_vector_store", capturing_store), patch.object(
        pipeline, "verify_evidence_chunk_coverage", count_points_then_verify
    ):
        first = build_report(evaluate(store_dir))
        second = build_report(evaluate(store_dir))

    total_chunks = sum(document["chunk_count"] for document in first["dataset"]["documents"])
    assert point_counts == [total_chunks, total_chunks]
    assert stores[0].storage_path != stores[1].storage_path
    for report in (first, second):
        report.pop("started_at")
        report.pop("finished_at")
    assert first == second


def test_reingesting_into_the_same_store_does_not_duplicate_points(store_dir) -> None:
    path = DEFAULT_DOCUMENTS_DIR / "project_atlas_status_report.pdf"
    with pipeline.isolated_vector_store(store_dir) as store:
        for _ in range(2):
            asyncio.run(pipeline.ingest_document(store.provider, EmbeddingService(), path, "eval-x", path.name))
        count = store.provider.run(lambda s: s.client.count(s.collection_name, exact=True).count)
        record = store.provider.get_document_record("eval-x")

    assert count == record.chunk_count == 6


def test_answers_and_judge_with_fake_llms(store_dir) -> None:
    ScriptedLLM.calls.clear()
    judge_replies = iter([VALID_VERDICT, "not json at all"] * 20)

    run = asyncio.run(
        run_evaluation(
            EvaluationConfig(generate_answers=True, llm_judge=True, answer_top_k=3),
            answer_factory=lambda: ScriptedLLM(answer_reply, provider="fake-answer", model="echo-1"),
            judge_factory=lambda: ScriptedLLM(lambda p, s: next(judge_replies), provider="fake-judge", model="judge-1"),
            store_base_dir=store_dir,
        )
    )
    report = build_report(run)

    answers = report["deterministic"]["answers"]
    assert answers["summary"]["questions_answered"] == 22
    assert answers["summary"]["answer_errors"] == 0
    for item in answers["per_question"]:
        assert item["checks"]["sources"]["source_count"] <= 3
        assert item["checks"]["sources"]["all_from_document"] is True
    # The echo "model" never abstains, so every unanswerable case fails its check.
    assert answers["summary"]["unanswerable_abstention_rate"] == 0.0
    judge = report["llm_judge"]["summary"]
    assert judge["judged"] == 22
    assert judge["valid"] == 11 and judge["invalid"] == 11
    assert report["configuration"]["answer_generation"]["providers_used"] == [{"provider": "fake-answer", "model": "echo-1"}]
    assert report["configuration"]["llm_judge"]["providers_used"] == [{"provider": "fake-judge", "model": "judge-1"}]
    assert list(store_dir.iterdir()) == []


def test_ingestion_failure_aborts_and_still_cleans_up(store_dir, model) -> None:
    model.encode = lambda texts, **kwargs: (_ for _ in ()).throw(RuntimeError("model crashed"))

    with pytest.raises(EvaluationSetupError, match="Ingesting corvane_travel_expense_policy.pdf failed"):
        evaluate(store_dir)

    assert list(store_dir.iterdir()) == []


def test_cli_writes_json_and_markdown_reports_without_secrets(tmp_path, monkeypatch, capsys) -> None:
    output = tmp_path / "reports"
    store_root = tmp_path / "store-root"
    store_root.mkdir()
    monkeypatch.setattr(pipeline.tempfile, "tempdir", str(store_root))
    llm = lambda name=None: ScriptedLLM(
        lambda prompt, system: VALID_VERDICT if "<candidate_answer>" in prompt else answer_reply(prompt, system),
        provider=name or "default",
        model="m-1",
    )

    with patch.object(pipeline, "create_llm_provider", llm):
        exit_code = main(
            ["--output-dir", str(output), "--k", "1", "3", "--generate-answers", "--llm-judge", "--judge-provider", "gemini"]
        )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "JSON report:" in stdout and "Markdown report:" in stdout
    (run_dir,) = list(output.iterdir())
    report = json.loads((run_dir / "report.json").read_text())
    markdown = (run_dir / "report.md").read_text()
    assert report["configuration"]["k_values"] == [1, 3]
    assert report["configuration"]["llm_judge"]["requested_provider"] == "gemini"
    assert report["llm_judge"]["summary"]["valid"] == 22
    assert "# RAG Evaluation Report" in markdown
    for text in (json.dumps(report), markdown):
        assert FAKE_SECRET not in text
        assert str(tmp_path) not in text
    assert list(store_root.iterdir()) == []


def test_cli_reports_setup_errors_with_exit_code_2(tmp_path, capsys) -> None:
    assert main(["--dataset", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path / "out")]) == 2
    assert "Evaluation could not run" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_rejects_judge_without_answers(tmp_path, capsys) -> None:
    assert main(["--llm-judge", "--output-dir", str(tmp_path / "out")]) == 2
    assert "needs generated answers" in capsys.readouterr().err


# ---------------------------------------------------------------- Stage 21D: retrieval modes


def ranks_by_case(results):
    return {result.case.case_id: [chunk.chunk_index for chunk in result.retrieved] for result in results}


def test_semantic_mode_is_the_default_and_report_shape_is_unchanged(store_dir, no_llm) -> None:
    run = evaluate(store_dir, k_values=(1, 3, 5))
    report = build_report(run)

    assert run.config.retrieval_mode == "semantic"
    assert report["configuration"]["retrieval_mode"] == "semantic"
    assert report["configuration"]["modes_evaluated"] == ["semantic"]
    assert report["configuration"]["hybrid"] is None
    assert report["deterministic"]["retrieval"]["mode"] == "semantic"
    assert report["deterministic"]["retrieval_by_mode"] is None
    assert report["comparison"] is None and report["baseline_check"] is None


def test_hybrid_mode_runs_and_stays_inside_each_document(store_dir, no_llm) -> None:
    run = evaluate(store_dir, k_values=(1, 3, 5), retrieval_mode="hybrid")
    report = build_report(run)

    assert report["configuration"]["retrieval_mode"] == "hybrid"
    hybrid = report["configuration"]["hybrid"]
    assert (hybrid["candidate_k"], hybrid["rrf_k"]) == (20, 60)
    assert hybrid["semantic_candidate_depth"] == 20
    for result in run.cases:
        assert result.retrieval_error is None
        assert 1 <= len(result.retrieved) <= 5
        assert {chunk.document_id for chunk in result.retrieved} == {result.document_id}
    assert report["deterministic"]["retrieval"]["mode"] == "hybrid"
    assert list(store_dir.iterdir()) == []


def test_both_mode_ingests_once_embeds_each_query_once_and_matches_single_mode_runs(store_dir, no_llm) -> None:
    ingest_calls = []
    embed_calls = []
    original_ingest = pipeline.ingest_document
    original_embed = pipeline.embed_search_query

    async def counting_ingest(*args, **kwargs):
        ingest_calls.append(args[3])
        return await original_ingest(*args, **kwargs)

    async def counting_embed(*args, **kwargs):
        embed_calls.append(args[2])
        return await original_embed(*args, **kwargs)

    with patch.object(pipeline, "ingest_document", counting_ingest), patch.object(
        pipeline, "embed_search_query", counting_embed
    ):
        both = evaluate(store_dir, k_values=(1, 3, 5), retrieval_mode="both")

    assert len(ingest_calls) == 4  # one ingestion shared by both modes
    assert len(embed_calls) == 22  # one query embedding per question, shared by both modes
    assert set(both.results_by_mode) == {"semantic", "hybrid"}
    assert both.cases is both.results_by_mode["semantic"]

    semantic = evaluate(store_dir, k_values=(1, 3, 5))
    hybrid = evaluate(store_dir, k_values=(1, 3, 5), retrieval_mode="hybrid")
    assert ranks_by_case(both.results_by_mode["semantic"]) == ranks_by_case(semantic.cases)
    assert ranks_by_case(both.results_by_mode["hybrid"]) == ranks_by_case(hybrid.cases)

    report = build_report(both)
    comparison = report["comparison"]
    assert report["configuration"]["modes_evaluated"] == ["semantic", "hybrid"]
    assert set(report["deterministic"]["retrieval_by_mode"]) == {"semantic", "hybrid"}
    # Side-by-side figures equal each single-mode run's own report.
    for mode, run in (("semantic", semantic), ("hybrid", hybrid)):
        single = build_report(run)["deterministic"]["retrieval"]["overall"]
        for key in ("k=1", "k=3", "k=5"):
            for metric in ("precision", "recall", "mrr", "hit_rate"):
                assert comparison["overall"][key][mode][metric] == single[key][metric]
    assert len(comparison["per_question"]) == 18
    assert sorted(item["case_id"] for item in comparison["unanswerable"]) == ["ATL-005", "GW-005", "HB-006", "TRV-005"]
    assert "GW-001" in comparison["focus_cases"]
    assert sum(comparison["rank_change_counts"].values()) == 18
    assert list(store_dir.iterdir()) == []


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_mode_retrieval_matches_the_endpoint_function_for_that_mode(store_dir, monkeypatch, mode) -> None:
    from app.api.routes.documents import retrieve_document_chunks

    monkeypatch.setenv("RETRIEVAL_MODE", mode)
    get_settings.cache_clear()
    path = DEFAULT_DOCUMENTS_DIR / "lumen_lg400_gateway_guide.pdf"
    service = EmbeddingService()
    question = "How long does the LG-400 buffer readings when offline?"
    with pipeline.isolated_vector_store(store_dir) as store:
        asyncio.run(pipeline.ingest_document(store.provider, service, path, "eval-gw", path.name))
        endpoint = asyncio.run(retrieve_document_chunks(store.provider, service, "eval-gw", question, 5))
        evaluated = asyncio.run(pipeline.retrieve_for_modes(store.provider, service, "eval-gw", question, 5, (mode,)))

    assert evaluated[mode].error is None
    assert [(c.chunk_index, c.similarity_score) for c in evaluated[mode].chunks] == [
        (c.chunk_index, c.similarity_score) for c in endpoint
    ]


def test_mode_retrieval_reports_a_missing_document_for_every_mode(store_dir) -> None:
    with pipeline.isolated_vector_store(store_dir) as store:
        outcome = asyncio.run(
            pipeline.retrieve_for_modes(store.provider, EmbeddingService(), "eval-none", "q", 3, ("semantic", "hybrid"))
        )

    assert {mode: item.chunks for mode, item in outcome.items()} == {"semantic": [], "hybrid": []}
    assert all(item.error and item.error.startswith("HTTP 404") for item in outcome.values())


def test_both_mode_rejects_answer_generation(store_dir) -> None:
    with pytest.raises(EvaluationSetupError, match="single retrieval mode"):
        evaluate(store_dir, retrieval_mode="both", generate_answers=True)


def test_cli_both_mode_with_baseline_writes_comparison_and_leaves_baseline_unchanged(
    tmp_path, monkeypatch, capsys, no_llm
) -> None:
    from evaluation.comparison import DEFAULT_BASELINE_PATH

    baseline_bytes = DEFAULT_BASELINE_PATH.read_bytes()
    output = tmp_path / "reports"
    store_root = tmp_path / "store-root"
    store_root.mkdir()
    monkeypatch.setattr(pipeline.tempfile, "tempdir", str(store_root))

    exit_code = main(
        ["--output-dir", str(output), "--retrieval-mode", "both", "--baseline", str(DEFAULT_BASELINE_PATH)]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Retrieval, semantic mode" in stdout and "Retrieval, hybrid mode" in stdout
    assert "Rank changes (hybrid vs semantic)" in stdout
    assert "Baseline reproduced: False" in stdout  # fake embeddings are not the baseline's MiniLM
    (run_dir,) = list(output.iterdir())
    report = json.loads((run_dir / "report.json").read_text())
    markdown = (run_dir / "report.md").read_text()
    assert report["comparison"]["candidate_mode"] == "hybrid"
    # Same configured model name, but the fake embeddings give different ranks: listed, not hidden.
    assert report["baseline_check"]["reproduced"] is False
    assert report["baseline_check"]["differences"]
    # The Stage 20 baseline (format 1.0) predates the revision field: noted, never assumed equal.
    assert report["report_format_version"] == "1.1"
    assert json.loads(baseline_bytes)["report_format_version"] == "1.0"
    assert report["configuration"]["embedding_model_revision"] == get_settings().embedding_model_revision
    assert report["baseline_check"]["notes"] == [
        "the baseline report does not record an embedding model revision, so the revisions were not compared"
    ]
    assert "Note: the baseline report does not record an embedding model revision" in stdout
    assert "- Note: the baseline report does not record an embedding model revision" in markdown
    for heading in (
        "### Retrieval comparison: semantic vs hybrid",
        "#### Acceptance criteria (fixed before the run)",
        "#### Unanswerable questions (excluded from the averages above)",
        "### Baseline check",
    ):
        assert heading in markdown
    assert "GW-001" in markdown
    assert DEFAULT_BASELINE_PATH.read_bytes() == baseline_bytes
    assert list(store_root.iterdir()) == []


def test_cli_bad_baseline_exits_with_code_2_before_running(tmp_path, capsys) -> None:
    exit_code = main(["--baseline", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path / "out")])

    assert exit_code == 2
    assert "baseline" in capsys.readouterr().err.lower()
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- Stage 21E: held-out dataset


from evaluation.comparison import DEFAULT_DEVELOPMENT_REPORT_PATH
from evaluation.dataset import HELDOUT_DATASET_PATH, HELDOUT_DOCUMENTS_DIR


def test_heldout_dataset_runs_in_both_modes_on_the_real_stack(store_dir, no_llm) -> None:
    heldout_hash = file_sha256(HELDOUT_DATASET_PATH)

    run = evaluate(
        store_dir,
        k_values=(1, 3, 5),
        retrieval_mode="both",
        dataset_path=HELDOUT_DATASET_PATH,
        documents_dir=HELDOUT_DOCUMENTS_DIR,
    )
    report = build_report(run)

    assert report["dataset"]["version"] == "1.1.0"
    assert [d["document_key"] for d in report["dataset"]["documents"]] == [
        "network_runbook", "water_quality", "release_notes", "commercial_lease", "garden_faq",
    ]
    for mode, results in run.results_by_mode.items():
        assert len(results) == 51, mode
        assert all(r.retrieval_error is None for r in results)
        assert all({c.document_id for c in r.retrieved} == {r.document_id} for r in results)
    comparison = report["comparison"]
    assert len(comparison["per_question"]) == 42
    assert len(comparison["unanswerable"]) == 9
    assert comparison["per_category"]["identifier"]["questions"] == 17
    assert comparison["focus_cases"]["GW-001"] == {"present": False}
    assert sum(comparison["rank_change_counts"].values()) == 42
    assert file_sha256(HELDOUT_DATASET_PATH) == heldout_hash
    assert list(store_dir.iterdir()) == []


def test_cli_heldout_run_with_development_report(tmp_path, monkeypatch, capsys, no_llm) -> None:
    development_bytes = DEFAULT_DEVELOPMENT_REPORT_PATH.read_bytes()
    output = tmp_path / "reports"
    store_root = tmp_path / "store-root"
    store_root.mkdir()
    monkeypatch.setattr(pipeline.tempfile, "tempdir", str(store_root))

    exit_code = main(
        [
            "--output-dir", str(output),
            "--retrieval-mode", "both",
            "--dataset", str(HELDOUT_DATASET_PATH),
            "--documents-dir", str(HELDOUT_DOCUMENTS_DIR),
            "--development-report", str(DEFAULT_DEVELOPMENT_REPORT_PATH),
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Identifier questions (17)" in stdout
    assert "Cases where semantic does better:" in stdout
    (run_dir,) = list(output.iterdir())
    report = json.loads((run_dir / "report.json").read_text())
    markdown = (run_dir / "report.md").read_text()
    development = report["development_comparison"]
    assert development["development"]["dataset_version"] == "1.0.0"
    assert development["heldout"]["dataset_version"] == "1.1.0"
    assert development["same_dataset"] is False and development["same_hybrid_settings"] is True
    assert "### Development versus held-out" in markdown
    assert "#### Per category" in markdown
    assert "version 1.1.0" in markdown
    assert DEFAULT_DEVELOPMENT_REPORT_PATH.read_bytes() == development_bytes
    assert list(store_root.iterdir()) == []


def test_cli_development_report_requires_both_modes(tmp_path, capsys) -> None:
    exit_code = main(
        ["--development-report", str(DEFAULT_DEVELOPMENT_REPORT_PATH), "--output-dir", str(tmp_path / "out")]
    )

    assert exit_code == 2
    assert "needs --retrieval-mode both" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_local_model_folder_reports_no_revision(store_dir, no_llm, tmp_path, monkeypatch) -> None:
    local_model = tmp_path / "local-model"
    local_model.mkdir()
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", str(local_model))
    get_settings.cache_clear()

    report = build_report(evaluate(store_dir, k_values=(1,)))

    # No revision applies to a local folder, so none is claimed.
    assert report["configuration"]["embedding_model"] == str(local_model)
    assert report["configuration"]["embedding_model_revision"] is None
    assert report["report_format_version"] == "1.1"
