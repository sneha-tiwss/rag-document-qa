"""Unit tests for JSON and Markdown report generation from hand-built results."""

import json

import pytest

from app.services.retrieval.semantic_retriever import RetrievedChunk
from evaluation.answer_checks import check_answer, check_sources
from evaluation.dataset import load_dataset
from evaluation.judge import JudgeResult, parse_judge_response
from evaluation.metrics import compute_retrieval_metrics, match_evidence
from evaluation.pipeline import CaseResult, EvaluationConfig, EvaluationRun, IngestedDocument
from evaluation.reports import JUDGE_DISCLAIMER, build_report, render_markdown, weak_case_reasons, write_reports


def retrieved(text: str, index: int, page: int, document_id: str) -> RetrievedChunk:
    return RetrievedChunk(text=text, document_id=document_id, chunk_index=index, page_number=page, similarity_score=0.5, metadata={})


def make_run(tmp_path, *, answers: bool, judge: bool) -> EvaluationRun:
    dataset = load_dataset()
    good = next(case for case in dataset.cases if case.case_id == "GW-003")
    weak = next(case for case in dataset.cases if case.case_id == "GW-002")
    none = next(case for case in dataset.cases if case.case_id == "GW-005")
    config = EvaluationConfig(
        output_dir=tmp_path, k_values=(1, 3), generate_answers=answers, llm_judge=judge, answer_top_k=3
    )
    results = []
    for case, chunks, answer in (
        (good, [retrieved("stores up to 72 hours of readings in its offline buffer", 3, 2, "eval-gateway_guide")], "Up to 72 hours."),
        (weak, [retrieved("unrelated", 0, 1, "eval-gateway_guide"), retrieved("A single LG-400 supports up to 128 connected sensors.", 1, 1, "eval-gateway_guide")], "128 sensors (page 1)."),
        (none, [retrieved("unrelated", 0, 1, "eval-gateway_guide")], "It costs 499 USD."),
    ):
        evidence = {item.evidence_id: item.text for item in case.evidence}
        matches = match_evidence([chunk.text for chunk in chunks], evidence)
        result = CaseResult(case=case, document_id="eval-gateway_guide", retrieved=chunks, evidence_matches=matches)
        result.metrics = {k: compute_retrieval_metrics(matches, list(evidence), k) for k in config.k_values}
        if answers:
            result.answer = answer
            result.answer_provider, result.answer_model = "fake", "fake-1"
            result.answer_sources = chunks
            result.answer_check = check_answer(
                answer=answer,
                expected_answer=case.expected_answer,
                key_facts=case.key_facts,
                answerable=case.answerable,
                sources=check_sources(
                    answer=answer,
                    source_document_ids=[c.document_id for c in chunks],
                    source_pages=[c.page_number for c in chunks],
                    source_evidence=matches,
                    document_id="eval-gateway_guide",
                    evidence_ids=list(evidence),
                    expected_pages=case.relevant_pages,
                ),
            )
        if judge:
            result.judge = (
                JudgeResult(status="invalid", error="judge reply is not valid JSON", provider="j", model="j-1")
                if case is none
                else JudgeResult(
                    status="ok",
                    verdict=parse_judge_response(
                        '{"correctness": 2, "faithfulness": 5, "relevance": 5, "abstention_appropriate": true, "rationale": "Partly right."}'
                    ),
                    provider="j",
                    model="j-1",
                )
            )
        results.append(result)

    return EvaluationRun(
        config=config,
        dataset=dataset,
        dataset_sha256="abc123",
        documents=[IngestedDocument("gateway_guide", "eval-gateway_guide", "lumen_lg400_gateway_guide.pdf", "f00d", 3, [])],
        evidence_chunks={"GW-003-E1": [3], "GW-002-E1": [0], "GW-002-E2": [1]},
        cases=results,
        started_at="2026-12-04T00:00:00+00:00",
        finished_at="2026-12-04T00:00:01+00:00",
        embedding_model="fake-embedder",
        chunk_size=1000,
        chunk_overlap=200,
    )


def test_retrieval_only_report_structure(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=False, judge=False))

    assert report["dataset"]["version"] == "1.0.0"
    assert report["dataset"]["path"] == "evaluation/datasets/eval_dataset.json"
    assert report["configuration"]["k_values"] == [1, 3]
    overall = report["deterministic"]["retrieval"]["overall"]
    assert overall["k=1"]["questions_evaluated"] == 2
    assert overall["k=1"]["questions_without_evidence"] == 1
    assert overall["k=1"]["mrr"] == 0.5  # GW-003 rank 1, GW-002 nothing at rank 1
    assert overall["k=3"]["mrr"] == 0.75
    per_question = {item["case_id"]: item for item in report["deterministic"]["retrieval"]["per_question"]}
    assert per_question["GW-002"]["first_relevant_rank"] == 2
    assert per_question["GW-002"]["metrics"]["k=3"]["recall"] == 0.5
    assert per_question["GW-005"]["metrics"]["k=1"]["precision"] is None
    assert per_question["GW-002"]["retrieved"][1]["evidence_ids"] == ["GW-002-E1"]
    assert report["deterministic"]["answers"] == {"enabled": False, "summary": None, "per_question": []}
    assert report["llm_judge"]["enabled"] is False
    assert report["llm_judge"]["disclaimer"] == JUDGE_DISCLAIMER


def test_report_has_no_vectors_or_full_chunk_text(tmp_path) -> None:
    text = json.dumps(build_report(make_run(tmp_path, answers=False, judge=False)))

    assert "vector" not in text.replace("vector_store", "")
    assert "stores up to 72 hours of readings in its offline buffer" not in text


def test_answer_summary_and_weak_cases(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=True, judge=False))
    summary = report["deterministic"]["answers"]["summary"]

    assert summary["questions_answered"] == 3
    assert summary["pass_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["unanswerable_abstention_rate"] == 0.0
    assert summary["answers_with_citation_markers"] == 1
    weak = {item["case_id"]: item["reasons"] for item in report["weak_cases"]}
    assert "GW-003" not in weak
    assert any("missed evidence" in reason for reason in weak["GW-002"])
    assert any("missing key facts: 64" in reason for reason in weak["GW-002"])
    assert any("citation-like text" in reason for reason in weak["GW-002"])
    assert "sources missing evidence: GW-002-E2" in weak["GW-002"]
    assert not any("no source chunk" in reason for reason in weak["GW-002"])
    assert weak["GW-005"] == ["did not abstain on an unanswerable question"]


def test_json_reports_all_evidence_present_per_answer(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=True, judge=False))
    checks = {item["case_id"]: item["checks"]["sources"] for item in report["deterministic"]["answers"]["per_question"]}

    assert (checks["GW-003"]["all_evidence_present"], checks["GW-003"]["passed"]) == (True, True)
    assert checks["GW-002"]["supporting_source_present"] is True
    assert checks["GW-002"]["all_evidence_present"] is False
    assert checks["GW-002"]["missing_evidence_ids"] == ["GW-002-E2"]
    assert checks["GW-002"]["evidence_coverage"] == 0.5
    assert checks["GW-002"]["passed"] is False
    assert checks["GW-005"]["all_evidence_present"] is None


def test_partial_coverage_is_the_only_reason_when_everything_else_is_fine(tmp_path) -> None:
    run = make_run(tmp_path, answers=True, judge=False)
    result = run.cases[1]  # GW-002: sources hold E1 only
    result.answer = "The LG-400 supports 128 sensors and the LG-300 supports 64."
    result.metrics = {k: compute_retrieval_metrics([{"GW-002-E1"}], ["GW-002-E1"], k) for k in (1, 3)}
    result.evidence_matches = [{"GW-002-E1"}]
    result.answer_check = check_answer(
        answer=result.answer,
        expected_answer=result.case.expected_answer,
        key_facts=result.case.key_facts,
        answerable=True,
        sources=check_sources(
            answer=result.answer,
            source_document_ids=["eval-gateway_guide"],
            source_pages=[1],
            source_evidence=[{"GW-002-E1"}],
            document_id="eval-gateway_guide",
            evidence_ids=["GW-002-E1", "GW-002-E2"],
            expected_pages=[1],
        ),
    )

    assert result.answer_check.key_fact_recall == 1.0
    assert not result.answer_check.passed
    assert weak_case_reasons(result, 3) == ["sources missing evidence: GW-002-E2"]


def test_zero_coverage_reports_no_supporting_source_only(tmp_path) -> None:
    run = make_run(tmp_path, answers=True, judge=False)
    result = run.cases[1]
    result.answer_check = check_answer(
        answer="128 and 64",
        expected_answer=result.case.expected_answer,
        key_facts=result.case.key_facts,
        answerable=True,
        sources=check_sources(
            answer="128 and 64",
            source_document_ids=["eval-gateway_guide"],
            source_pages=[1],
            source_evidence=[set()],
            document_id="eval-gateway_guide",
            evidence_ids=["GW-002-E1", "GW-002-E2"],
            expected_pages=[1],
        ),
    )
    reasons = weak_case_reasons(result, 3)

    assert "no source chunk contains the evidence" in reasons
    assert not any("sources missing evidence" in reason for reason in reasons)


def test_precision_definitions_explain_fewer_than_k_results(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=False, judge=False))
    definition = report["deterministic"]["retrieval"]["metric_definitions"]["precision@k"]

    assert definition.startswith("relevant chunks in the top k / k")
    assert "fewer than k results" in definition and "not relevant" in definition
    assert "(if fewer than K results are returned, the missing slots count as not relevant)" in render_markdown(report)


def test_judge_section_is_separate_and_counts_invalid_replies(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=True, judge=True))
    summary = report["llm_judge"]["summary"]

    assert (summary["judged"], summary["valid"], summary["invalid"], summary["errors"]) == (3, 2, 1, 0)
    assert summary["mean_correctness"] == 2.0
    assert "correctness" not in json.dumps(report["deterministic"])
    reasons = weak_case_reasons(make_run(tmp_path, answers=True, judge=True).cases[0], 3)
    assert reasons == ["low judge scores (subjective): correctness"]


def test_markdown_distinguishes_deterministic_and_judge_results(tmp_path) -> None:
    markdown = render_markdown(build_report(make_run(tmp_path, answers=True, judge=True)))

    assert "## Part 1: Deterministic results" in markdown
    assert "## Part 2: LLM judge (subjective)" in markdown
    assert markdown.index("Part 1") < markdown.index("Part 2")
    assert JUDGE_DISCLAIMER in markdown
    assert "proxy checks" in markdown
    assert "| 1 | 0.500 |" in markdown  # K=1 precision row
    assert "## Failed or weak cases" in markdown and "**GW-005**" in markdown


def test_markdown_without_answers_or_judge_says_so(tmp_path) -> None:
    markdown = render_markdown(build_report(make_run(tmp_path, answers=False, judge=False)))

    assert "Answer generation was not enabled" in markdown
    assert "The LLM judge was not enabled" in markdown


def test_markdown_escapes_table_pipes(tmp_path) -> None:
    run = make_run(tmp_path, answers=True, judge=False)
    run.cases[0].answer = "72 | hours"
    markdown = render_markdown(build_report(run))

    assert "72 \\| hours" in markdown


def test_write_reports_creates_a_new_run_directory_each_time(tmp_path) -> None:
    run = make_run(tmp_path, answers=True, judge=True)

    first_json, first_md = write_reports(run)
    second_json, _ = write_reports(run)

    assert first_json.parent != second_json.parent
    assert first_json.parent.parent == tmp_path
    assert first_json.name == "report.json" and first_md.name == "report.md"
    assert json.loads(first_json.read_text())["dataset"]["sha256"] == "abc123"
    assert first_md.read_text().startswith("# RAG Evaluation Report")


def test_report_records_embedding_model_name_and_revision(tmp_path) -> None:
    run = make_run(tmp_path, answers=False, judge=False)
    run.embedding_model_revision = "a" * 40

    report = build_report(run)

    assert report["configuration"]["embedding_model"] == "fake-embedder"
    assert report["configuration"]["embedding_model_revision"] == "a" * 40
    assert f"- Embedding model: `fake-embedder` at revision `{'a' * 40}`;" in render_markdown(report)


def test_report_without_a_revision_says_it_was_not_recorded(tmp_path) -> None:
    report = build_report(make_run(tmp_path, answers=False, judge=False))

    assert report["configuration"]["embedding_model_revision"] is None
    assert "- Embedding model: `fake-embedder` at revision `not recorded`;" in render_markdown(report)


def test_new_reports_declare_format_version_1_1(tmp_path) -> None:
    assert build_report(make_run(tmp_path, answers=False, judge=False))["report_format_version"] == "1.1"
