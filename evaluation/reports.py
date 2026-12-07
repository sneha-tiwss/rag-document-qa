"""JSON and Markdown evaluation reports.

Every run is written to its own directory, ``<output_dir>/run-<UTC timestamp>/``,
containing ``report.json`` (machine-readable) and ``report.md`` (human-readable).
Existing runs are never overwritten. The dataset and PDFs are only read.

Deterministic metrics and LLM judge scores are kept in separate sections, and
the judge section always carries its disclaimer. Reports contain provider and
model names but never API keys, settings dumps or exception messages from
providers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from evaluation.answer_checks import AnswerCheck
from evaluation.judge import SCORE_FIELDS
from evaluation.metrics import aggregate_retrieval_metrics, mean_defined
from evaluation.comparison import compare_modes, compare_with_baseline, compare_with_development, first_relevant_rank
from evaluation.pipeline import CaseResult, EvaluationRun


# 1.0: the archived reports in evaluation/baselines/.
# 1.1: adds configuration.embedding_model_revision and baseline_check.notes.
# Readers use .get() for fields added after 1.0, so 1.0 reports stay readable.
REPORT_FORMAT_VERSION = "1.1"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DETERMINISTIC_NOTE = (
    "Retrieval metrics are exact, reproducible computations against the dataset's "
    "evidence quotes. Answer checks are deterministic proxy checks based on string "
    "and token matching: they show whether expected facts and phrases are present, "
    "not whether an answer is semantically correct or faithful."
)
JUDGE_DISCLAIMER = (
    "LLM judge scores are subjective opinions of a language model. They are not "
    "ground truth, can vary between runs and models, and can be wrong with "
    "confidence. Use them to find cases worth reviewing, not as final results."
)


def _display_path(path: Path) -> str:
    """Show paths relative to the project root, and never other absolute paths."""

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _metrics_dict(metrics) -> dict[str, Any]:
    return {
        "precision": _round(metrics.precision),
        "recall": _round(metrics.recall),
        "reciprocal_rank": _round(metrics.reciprocal_rank),
        "hit": _round(metrics.hit),
        "relevant_retrieved": metrics.relevant_retrieved,
        "evidence_found": metrics.evidence_found,
        "evidence_total": metrics.evidence_total,
    }


def _first_relevant_rank(result: CaseResult) -> int | None:
    return first_relevant_rank(result)


def _answer_dict(check: AnswerCheck) -> dict[str, Any]:
    return {
        "passed": check.passed,
        "exact_match": check.exact_match,
        "token_f1": _round(check.token_f1),
        "key_facts_found": check.key_facts_found,
        "key_fact_recall": _round(check.key_fact_recall),
        "abstained": check.abstained,
        "abstention_correct": check.abstention_correct,
        "sources": {
            "passed": check.sources.passed,
            "source_count": check.sources.source_count,
            "all_from_document": check.sources.all_from_document,
            "supporting_source_present": check.sources.supporting_source_present,
            "all_evidence_present": check.sources.all_evidence_present,
            "missing_evidence_ids": check.sources.missing_evidence_ids,
            "evidence_coverage": _round(check.sources.evidence_coverage),
            "source_pages": check.sources.source_pages,
            "expected_pages": check.sources.expected_pages,
            "citation_markers": check.sources.citation_markers,
        },
    }


def weak_case_reasons(result: CaseResult, k_max: int) -> list[str]:
    """Plain-language reasons why a case is weak or failed; empty if it is fine."""

    reasons: list[str] = []
    if result.retrieval_error:
        reasons.append(f"retrieval error: {result.retrieval_error}")
    metrics = result.metrics.get(k_max)
    if metrics is not None and metrics.evidence_total:
        if metrics.recall is not None and metrics.recall < 1:
            reasons.append(
                f"retrieval missed evidence: {metrics.evidence_found}/{metrics.evidence_total} found in top {k_max}"
            )
        rank = _first_relevant_rank(result)
        if rank is not None and rank > 1:
            reasons.append(f"first relevant chunk at rank {rank}")
    if result.answer_error:
        reasons.append(f"answer generation error: {result.answer_error}")
    check = result.answer_check
    if check is not None:
        missing = [
            " / ".join(alternatives)
            for alternatives, found in zip(result.case.key_facts, check.key_facts_found)
            if not found
        ]
        if missing:
            reasons.append("missing key facts: " + "; ".join(missing))
        if result.case.answerable and check.abstained:
            reasons.append("abstained on an answerable question")
        if not result.case.answerable and not check.abstained:
            reasons.append("did not abstain on an unanswerable question")
        if check.sources.supporting_source_present is False:
            reasons.append("no source chunk contains the evidence")
        elif check.sources.all_evidence_present is False:
            reasons.append("sources missing evidence: " + ", ".join(check.sources.missing_evidence_ids))
        if not check.sources.all_from_document:
            reasons.append("a source belongs to another document")
        if check.sources.citation_markers:
            reasons.append("citation-like text in answer: " + ", ".join(check.sources.citation_markers))
    judge = result.judge
    if judge is not None:
        if judge.status != "ok":
            reasons.append(f"judge {judge.status}: {judge.error}")
        elif judge.verdict is not None:
            low = [name for name in SCORE_FIELDS if getattr(judge.verdict, name) <= 2]
            if low:
                reasons.append("low judge scores (subjective): " + ", ".join(low))
            if not judge.verdict.abstention_appropriate:
                reasons.append("judge: abstention inappropriate (subjective)")
    return reasons


def _answer_summary(results: list[CaseResult]) -> dict[str, Any]:
    checked = [result for result in results if result.answer_check is not None]
    answerable = [result for result in checked if result.case.answerable]
    unanswerable = [result for result in checked if not result.case.answerable]

    def rate(items: list[bool]) -> float | None:
        return _round(sum(items) / len(items)) if items else None

    return {
        "questions_answered": len(checked),
        "answer_errors": sum(1 for result in results if result.answer_error),
        "pass_rate": rate([result.answer_check.passed for result in checked]),
        "exact_match_rate": rate([result.answer_check.exact_match for result in checked]),
        "mean_token_f1": _round(mean_defined(result.answer_check.token_f1 for result in checked)),
        "mean_key_fact_recall": _round(
            mean_defined(result.answer_check.key_fact_recall for result in answerable)
        ),
        "answerable_pass_rate": rate([result.answer_check.passed for result in answerable]),
        "false_abstention_rate": rate([result.answer_check.abstained for result in answerable]),
        "unanswerable_abstention_rate": rate([result.answer_check.abstained for result in unanswerable]),
        "source_check_pass_rate": rate([result.answer_check.sources.passed for result in checked]),
        "answers_with_citation_markers": sum(
            1 for result in checked if result.answer_check.sources.citation_markers
        ),
    }


def _judge_summary(results: list[CaseResult]) -> dict[str, Any]:
    judged = [result.judge for result in results if result.judge is not None]
    valid = [judge.verdict for judge in judged if judge.status == "ok" and judge.verdict is not None]
    summary: dict[str, Any] = {
        "judged": len(judged),
        "valid": len(valid),
        "invalid": sum(1 for judge in judged if judge.status == "invalid"),
        "errors": sum(1 for judge in judged if judge.status == "error"),
    }
    for name in SCORE_FIELDS:
        summary[f"mean_{name}"] = _round(mean_defined(getattr(verdict, name) for verdict in valid))
    summary["abstention_appropriate_rate"] = (
        _round(sum(verdict.abstention_appropriate for verdict in valid) / len(valid)) if valid else None
    )
    return summary


METRIC_DEFINITIONS = {
    "precision@k": (
        "relevant chunks in the top k / k; if fewer than k results are "
        "returned, the missing slots count as not relevant"
    ),
    "recall@k": "evidence items found in the top k / evidence items",
    "mrr@k": "mean of 1 / rank of the first relevant chunk in the top k (0 if none)",
    "hit_rate@k": "share of questions with at least one relevant chunk in the top k",
    "relevant chunk": "a chunk that fully contains at least one evidence quote",
    "aggregation": "macro-average over questions with evidence; unanswerable questions are excluded",
}


def _retrieval_block(run: EvaluationRun, results: list[CaseResult], k_values: list[int], mode: str) -> dict[str, Any]:
    """Overall and per-question retrieval metrics for one retrieval mode."""

    per_question = []
    for result in results:
        case = result.case
        per_question.append(
            {
                "case_id": case.case_id,
                "document_key": case.document_key,
                "categories": list(case.categories),
                "question": case.question,
                "answerable": case.answerable,
                "expected_pages": list(case.relevant_pages),
                "evidence_chunks": {item.evidence_id: run.evidence_chunks.get(item.evidence_id, []) for item in case.evidence},
                "retrieval_error": result.retrieval_error,
                "retrieved": [
                    {
                        "rank": rank,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "similarity_score": _round(chunk.similarity_score),
                        "evidence_ids": sorted(found),
                    }
                    for rank, (chunk, found) in enumerate(zip(result.retrieved, result.evidence_matches), start=1)
                ],
                "first_relevant_rank": _first_relevant_rank(result),
                "metrics": {f"k={k}": _metrics_dict(result.metrics[k]) for k in k_values},
            }
        )

    return {
        "mode": mode,
        "metric_definitions": METRIC_DEFINITIONS,
        "overall": {
            f"k={k}": {
                key: (_round(value) if isinstance(value, float) else value)
                for key, value in aggregate_retrieval_metrics([r.metrics[k] for r in results]).items()
            }
            for k in k_values
        },
        "per_question": per_question,
    }


def build_report(
    run: EvaluationRun,
    baseline: dict[str, Any] | None = None,
    development: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the report dictionary written to ``report.json``."""

    config = run.config
    k_values = sorted(set(config.k_values))
    k_max = max(k_values)
    answer_models = sorted({(r.answer_provider, r.answer_model) for r in run.cases if r.answer_provider})
    judge_models = sorted(
        {(r.judge.provider, r.judge.model) for r in run.cases if r.judge is not None and r.judge.provider}
    )

    answers = []
    judges = []
    for result in run.cases:
        if result.answer is None and result.answer_error is None:
            continue
        answers.append(
            {
                "case_id": result.case.case_id,
                "answerable": result.case.answerable,
                "question": result.case.question,
                "expected_answer": result.case.expected_answer,
                "answer": result.answer,
                "answer_error": result.answer_error,
                "provider": result.answer_provider,
                "model": result.answer_model,
                "checks": None if result.answer_check is None else _answer_dict(result.answer_check),
            }
        )
        if result.judge is not None:
            judges.append({"case_id": result.case.case_id, **result.judge.to_dict()})

    def weak_cases(results: list[CaseResult]) -> list[dict[str, Any]]:
        return [
            {"case_id": result.case.case_id, "reasons": reasons}
            for result in results
            if (reasons := weak_case_reasons(result, k_max))
        ]

    mode_results = run.mode_results()
    modes = list(mode_results)
    primary = modes[0]
    retrieval_blocks = {mode: _retrieval_block(run, results, k_values, mode) for mode, results in mode_results.items()}
    comparison = None
    if len(modes) > 1:
        comparison = compare_modes(
            mode_results[modes[0]], mode_results[modes[1]], k_values, baseline_mode=modes[0], candidate_mode=modes[1]
        )
    baseline_check = None
    if baseline is not None and "semantic" in mode_results:
        baseline_check = compare_with_baseline(
            baseline,
            mode_results["semantic"],
            k_values,
            dataset_sha256=run.dataset_sha256,
            embedding_model=run.embedding_model,
            embedding_model_revision=run.embedding_model_revision,
            chunk_size=run.chunk_size,
            chunk_overlap=run.chunk_overlap,
        )
    hybrid_settings = None
    if "hybrid" in modes:
        hybrid_settings = {
            "candidate_k": run.hybrid_candidate_k,
            "rrf_k": run.rrf_k,
            "semantic_candidate_depth": (
                None if run.hybrid_candidate_k is None else max(config.retrieval_depth(), run.hybrid_candidate_k)
            ),
            "keyword_candidate_depth": run.hybrid_candidate_k,
            "fusion": "reciprocal rank fusion; ties keep the semantic order",
        }

    development_comparison = None
    if development is not None and comparison is not None:
        development_comparison = compare_with_development(
            development,
            comparison,
            dataset_version=run.dataset.dataset_version,
            dataset_sha256=run.dataset_sha256,
            case_count=len(run.dataset.cases),
            answerable_cases=sum(case.answerable for case in run.dataset.cases),
            hybrid_settings=hybrid_settings,
        )

    return {
        "report_format_version": REPORT_FORMAT_VERSION,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "dataset": {
            "version": run.dataset.dataset_version,
            "path": _display_path(config.dataset_path),
            "sha256": run.dataset_sha256,
            "case_count": len(run.dataset.cases),
            "answerable_cases": sum(case.answerable for case in run.dataset.cases),
            "unanswerable_cases": sum(not case.answerable for case in run.dataset.cases),
            "documents": [
                {
                    "document_key": document.document_key,
                    "filename": document.filename,
                    "document_id": document.document_id,
                    "sha256": document.sha256,
                    "page_count": document.page_count,
                    "chunk_count": len(document.chunks),
                }
                for document in run.documents
            ],
        },
        "configuration": {
            "retrieval_mode": config.retrieval_mode,
            "modes_evaluated": modes,
            "hybrid": hybrid_settings,
            "k_values": k_values,
            "retrieval_depth": config.retrieval_depth(),
            "chunk_size": run.chunk_size,
            "chunk_overlap": run.chunk_overlap,
            "embedding_model": run.embedding_model,
            "embedding_model_revision": run.embedding_model_revision,
            "vector_store": "temporary local Qdrant directory, deleted after the run",
            "answer_generation": {
                "enabled": config.generate_answers,
                "answer_top_k": config.effective_answer_top_k() if config.generate_answers else None,
                "requested_provider": config.llm_provider if config.generate_answers else None,
                "providers_used": [{"provider": p, "model": m} for p, m in answer_models],
            },
            "llm_judge": {
                "enabled": config.llm_judge,
                "requested_provider": config.judge_provider if config.llm_judge else None,
                "providers_used": [{"provider": p, "model": m} for p, m in judge_models],
            },
        },
        "deterministic": {
            "note": DETERMINISTIC_NOTE,
            "retrieval": retrieval_blocks[primary],
            "retrieval_by_mode": retrieval_blocks if len(modes) > 1 else None,
            "answers": {
                "enabled": config.generate_answers,
                "summary": _answer_summary(run.cases) if config.generate_answers else None,
                "per_question": answers,
            },
        },
        "llm_judge": {
            "enabled": config.llm_judge,
            "disclaimer": JUDGE_DISCLAIMER,
            "summary": _judge_summary(run.cases) if config.llm_judge else None,
            "per_question": judges,
        },
        "comparison": comparison,
        "baseline_check": baseline_check,
        "development_comparison": development_comparison,
        "weak_cases": weak_cases(mode_results[primary]),
        "weak_cases_by_mode": (
            {mode: weak_cases(results) for mode, results in mode_results.items()} if len(modes) > 1 else None
        ),
    }


# ---------------------------------------------------------------- Markdown


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _cell(text: Any) -> str:
    return _fmt(text).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    config = report["configuration"]
    retrieval = report["deterministic"]["retrieval"]
    answers = report["deterministic"]["answers"]
    judge = report["llm_judge"]
    k_keys = [f"k={k}" for k in config["k_values"]]

    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Run: {report['started_at']} to {report['finished_at']}",
        f"- Dataset: `{dataset['path']}` version {dataset['version']} "
        f"({dataset['case_count']} questions: {dataset['answerable_cases']} answerable, "
        f"{dataset['unanswerable_cases']} unanswerable)",
        f"- Dataset SHA-256: `{dataset['sha256']}`",
        f"- Embedding model: `{config['embedding_model']}` at revision "
        f"`{config.get('embedding_model_revision') or 'not recorded'}`; chunk size {config['chunk_size']}, "
        f"overlap {config['chunk_overlap']}; retrieval depth {config['retrieval_depth']}",
        f"- Retrieval mode: {config['retrieval_mode']}"
        + (f" (evaluated: {', '.join(config['modes_evaluated'])})" if len(config["modes_evaluated"]) > 1 else "")
        + (
            f"; hybrid candidate depth {config['hybrid']['semantic_candidate_depth']} semantic / "
            f"{config['hybrid']['keyword_candidate_depth']} keyword, RRF k={config['hybrid']['rrf_k']}"
            if config.get("hybrid")
            else ""
        ),
        f"- Vector store: {config['vector_store']}",
        f"- Answer generation: {_fmt(config['answer_generation']['enabled'])}"
        + "".join(f"; {p['provider']} / {p['model']}" for p in config["answer_generation"]["providers_used"]),
        f"- LLM judge: {_fmt(config['llm_judge']['enabled'])}"
        + "".join(f"; {p['provider']} / {p['model']}" for p in config["llm_judge"]["providers_used"]),
        "",
        "## Documents",
        "",
        *_table(
            ["Document", "File", "Pages", "Chunks"],
            [[d["document_key"], d["filename"], d["page_count"], d["chunk_count"]] for d in dataset["documents"]],
        ),
        "",
        "## Part 1: Deterministic results",
        "",
        f"> {report['deterministic']['note']}",
        "",
        f"### Retrieval: overall ({retrieval['mode']} mode)",
        "",
        "Macro-averaged over answerable questions. Unanswerable questions have no "
        "relevant evidence, so their metrics are undefined and excluded.",
        "",
        *_table(
            ["K", "Precision@K", "Recall@K", "MRR@K", "Hit rate@K", "Questions"],
            [
                [
                    key.split("=")[1],
                    retrieval["overall"][key]["precision"],
                    retrieval["overall"][key]["recall"],
                    retrieval["overall"][key]["mrr"],
                    retrieval["overall"][key]["hit_rate"],
                    retrieval["overall"][key]["questions_evaluated"],
                ]
                for key in k_keys
            ],
        ),
        "",
        "Definitions: a chunk is relevant if it fully contains an evidence quote. "
        "Precision@K = relevant chunks in top K / K (if fewer than K results are "
        "returned, the missing slots count as not relevant). Recall@K = evidence items found "
        "in top K / evidence items. MRR@K = mean of 1 / rank of the first relevant chunk "
        "(0 if none in top K).",
        "",
        f"### Retrieval: per question ({retrieval['mode']} mode)",
        "",
        *_table(
            ["Case", "Categories", "First relevant rank"]
            + [f"P/R/RR @{key.split('=')[1]}" for key in k_keys],
            [
                [
                    item["case_id"],
                    ", ".join(item["categories"]),
                    item["first_relevant_rank"] if item["answerable"] else "n/a (unanswerable)",
                ]
                + [
                    "n/a"
                    if item["metrics"][key]["precision"] is None
                    else "{:.2f} / {:.2f} / {:.2f}".format(
                        item["metrics"][key]["precision"],
                        item["metrics"][key]["recall"],
                        item["metrics"][key]["reciprocal_rank"],
                    )
                    for key in k_keys
                ]
                for item in retrieval["per_question"]
            ],
        ),
        "",
    ]
    lines += _render_comparison(report.get("comparison"), report.get("weak_cases_by_mode"))
    lines += _render_baseline_check(report.get("baseline_check"))
    lines += _render_development_comparison(report.get("development_comparison"))
    lines += ["### Answers (deterministic proxy checks)", ""]

    if not answers["enabled"]:
        lines += ["Answer generation was not enabled for this run (use `--generate-answers`).", ""]
    else:
        summary = answers["summary"]
        lines += [
            *_table(
                ["Measure", "Value"],
                [
                    ["Questions answered", summary["questions_answered"]],
                    ["Answer generation errors", summary["answer_errors"]],
                    ["Pass rate (all checks)", summary["pass_rate"]],
                    ["Answerable: pass rate", summary["answerable_pass_rate"]],
                    ["Answerable: mean key-fact recall", summary["mean_key_fact_recall"]],
                    ["Answerable: false abstention rate", summary["false_abstention_rate"]],
                    ["Unanswerable: abstention rate", summary["unanswerable_abstention_rate"]],
                    ["Exact match rate", summary["exact_match_rate"]],
                    ["Mean token F1", summary["mean_token_f1"]],
                    ["Source check pass rate", summary["source_check_pass_rate"]],
                    ["Answers with citation-like text", summary["answers_with_citation_markers"]],
                ],
            ),
            "",
            *_table(
                ["Case", "Answerable", "Pass", "Key facts", "Abstained", "Token F1", "Sources OK", "Answer"],
                [
                    [
                        item["case_id"],
                        item["answerable"],
                        None if item["checks"] is None else item["checks"]["passed"],
                        None
                        if item["checks"] is None or not item["checks"]["key_facts_found"]
                        else f"{sum(item['checks']['key_facts_found'])}/{len(item['checks']['key_facts_found'])}",
                        None if item["checks"] is None else item["checks"]["abstained"],
                        None if item["checks"] is None else item["checks"]["token_f1"],
                        None if item["checks"] is None else item["checks"]["sources"]["passed"],
                        item["answer_error"] or _truncate(item["answer"], 160),
                    ]
                    for item in answers["per_question"]
                ],
            ),
            "",
        ]

    lines += ["## Failed or weak cases", ""]
    if report["weak_cases"]:
        for item in report["weak_cases"]:
            lines.append(f"- **{item['case_id']}**: " + "; ".join(item["reasons"]))
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Part 2: LLM judge (subjective)", "", f"> {judge['disclaimer']}", ""]
    if not judge["enabled"]:
        lines += ["The LLM judge was not enabled for this run (use `--llm-judge`).", ""]
    else:
        summary = judge["summary"]
        lines += [
            *_table(
                ["Measure", "Value"],
                [
                    ["Answers judged", summary["judged"]],
                    ["Valid judge replies", summary["valid"]],
                    ["Malformed judge replies", summary["invalid"]],
                    ["Judge call errors", summary["errors"]],
                    ["Mean correctness (1-5)", summary["mean_correctness"]],
                    ["Mean faithfulness (1-5)", summary["mean_faithfulness"]],
                    ["Mean relevance (1-5)", summary["mean_relevance"]],
                    ["Abstention appropriate rate", summary["abstention_appropriate_rate"]],
                ],
            ),
            "",
            *_table(
                ["Case", "Status", "Correctness", "Faithfulness", "Relevance", "Abstention OK", "Rationale / error"],
                [
                    [
                        item["case_id"],
                        item["status"],
                        *(
                            [None] * 4
                            if item["scores"] is None
                            else [
                                item["scores"]["correctness"],
                                item["scores"]["faithfulness"],
                                item["scores"]["relevance"],
                                item["scores"]["abstention_appropriate"],
                            ]
                        ),
                        _truncate(item["error"] if item["scores"] is None else item["scores"]["rationale"], 160),
                    ]
                    for item in judge["per_question"]
                ],
            ),
            "",
        ]
    return "\n".join(lines)


def _rank_text(rank: int | None) -> str:
    return "not retrieved" if rank is None else str(rank)


def _render_comparison(comparison: dict[str, Any] | None, weak_by_mode: dict[str, Any] | None) -> list[str]:
    if not comparison:
        return []
    base, cand = comparison["baseline_mode"], comparison["candidate_mode"]
    acceptance = comparison["acceptance"]
    lines = [
        f"### Retrieval comparison: {base} vs {cand}",
        "",
        f"> {comparison['note']}",
        "",
        "#### Overall (answerable questions)",
        "",
        *_table(
            ["K", "Metric", base, cand, "Change"],
            [
                [key.split("=")[1], name, values[base][name], values[cand][name], values["delta"][name]]
                for key, values in comparison["overall"].items()
                for name in ("precision", "recall", "mrr", "hit_rate")
            ],
        ),
        "",
        "#### Acceptance criteria (fixed before the run)",
        "",
        *_table(
            ["Criterion", "Result", "Details"],
            [
                [
                    criterion["description"],
                    "not evaluated" if criterion["passed"] is None else ("pass" if criterion["passed"] else "FAIL")
                    + (
                        ""
                        if "target_met" not in criterion
                        else ("; target met" if criterion["target_met"] else "; target not met")
                    ),
                    criterion["details"],
                ]
                for criterion in acceptance["criteria"]
            ],
        ),
        "",
        f"All criteria passed: {_fmt(acceptance['all_passed'])}. "
        f"Regressions: {', '.join(acceptance['regressions']) or 'none'}.",
        "",
        "#### Focus cases",
        "",
    ]
    for case_id, item in comparison["focus_cases"].items():
        if not item.get("present"):
            lines.append(f"- **{case_id}**: not in the dataset")
            continue
        ranks = item["first_relevant_rank"]
        lines.append(
            f"- **{case_id}**: first relevant rank {_rank_text(ranks[base])} ({base}) -> "
            f"{_rank_text(ranks[cand])} ({cand}); status {item['status']}"
        )
    counts = comparison["rank_change_counts"]
    lines += [
        "",
        f"#### Per question (answerable): {counts['improved']} improved, {counts['unchanged']} unchanged, "
        f"{counts['regressed']} regressed",
        "",
        *_table(
            ["Case", "Document", f"Rank ({base})", f"Rank ({cand})", "Status"],
            [
                [
                    item["case_id"],
                    item["document_key"],
                    _rank_text(item["first_relevant_rank"][base]),
                    _rank_text(item["first_relevant_rank"][cand]),
                    item["status"].upper() if item["status"] == "regressed" else item["status"],
                ]
                for item in comparison["per_question"]
            ],
        ),
        "",
        "#### Per document (answerable questions)",
        "",
        *_table(
            ["Document", "K", f"Recall ({base})", f"Recall ({cand})", f"MRR ({base})", f"MRR ({cand})"],
            [
                [
                    document,
                    key.split("=")[1],
                    values[base]["recall"],
                    values[cand]["recall"],
                    values[base]["mrr"],
                    values[cand]["mrr"],
                ]
                for document, by_k in comparison["per_document"].items()
                for key, values in by_k.items()
            ],
        ),
        "",
        f"#### Cases where {base} does better than {cand} (rank or recall at any K)",
        "",
        *(
            [f"- **{item['case_id']}** ({', '.join(item['categories'])}): {'; '.join(item['reasons'])}"
             for item in comparison.get("baseline_mode_better", [])]
            or ["None."]
        ),
        "",
        "#### Per category (answerable questions; a question can be in several categories)",
        "",
        *_table(
            ["Category", "Questions", "K", f"Recall ({base})", f"Recall ({cand})", f"MRR ({base})", f"MRR ({cand})"],
            [
                [
                    category,
                    by_k["questions"],
                    key.split("=")[1],
                    by_k[key][base]["recall"],
                    by_k[key][cand]["recall"],
                    by_k[key][base]["mrr"],
                    by_k[key][cand]["mrr"],
                ]
                for category, by_k in comparison.get("per_category", {}).items()
                for key in by_k
                if key.startswith("k=")
            ],
        ),
        "",
        "#### Unanswerable questions (excluded from the averages above)",
        "",
        *_table(
            ["Case", "Document", f"Top similarity ({base})", f"Top similarity ({cand})"],
            [
                [item["case_id"], item["document_key"], item["top_similarity"][base], item["top_similarity"][cand]]
                for item in comparison["unanswerable"]
            ],
        ),
        "",
    ]
    if weak_by_mode:
        lines += ["#### Weak cases by mode", ""]
        for mode, items in weak_by_mode.items():
            lines.append(f"- {mode}: " + ("; ".join(f"{i['case_id']} ({' / '.join(i['reasons'])})" for i in items) or "none"))
        lines.append("")
    return lines


def _render_baseline_check(check: dict[str, Any] | None) -> list[str]:
    if not check:
        return []
    lines = [
        "### Baseline check",
        "",
        f"Semantic results compared with `{check['baseline_file']}` (baseline run {check['baseline_started_at']}): "
        f"comparable {_fmt(check['comparable'])}, reproduced {_fmt(check['reproduced'])}.",
        "",
    ]
    lines += [f"- {difference}" for difference in check["differences"]] or ["No differences."]
    notes = check.get("notes") or []
    if notes:
        lines.append("")
        lines += [f"- Note: {note}" for note in notes]
    lines.append("")
    return lines


def _render_development_comparison(comparison: dict[str, Any] | None) -> list[str]:
    if not comparison:
        return []
    development, heldout = comparison["development"], comparison["heldout"]
    modes = [mode for mode in next(iter(comparison["overall"].values()))["recall"]["development"] if mode != "delta"]
    base, cand = modes
    lines = [
        "### Development versus held-out",
        "",
        f"> {comparison['note']}",
        "",
        f"- Development: `{development['file']}` (run {development['started_at']}), dataset version "
        f"{development['dataset_version']}, {development['answerable']} answerable questions.",
        f"- Held-out: this run, dataset version {heldout['dataset_version']}, {heldout['answerable']} answerable questions.",
        f"- Same dataset: {_fmt(comparison['same_dataset'])}; same hybrid settings: {_fmt(comparison['same_hybrid_settings'])}.",
        "",
        *_table(
            ["K", "Metric", f"Dev {base}", f"Dev {cand}", "Dev change", f"Held-out {base}", f"Held-out {cand}", "Held-out change"],
            [
                [
                    key.split("=")[1],
                    name,
                    values["development"][base],
                    values["development"][cand],
                    values["development"]["delta"],
                    values["heldout"][base],
                    values["heldout"][cand],
                    values["heldout"]["delta"],
                ]
                for key, metrics in comparison["overall"].items()
                for name, values in metrics.items()
            ],
        ),
        "",
        *_table(
            ["Dataset", "Improved", "Unchanged", "Regressed", "Regressed cases", "All criteria passed"],
            [
                [
                    label,
                    item["rank_change_counts"]["improved"],
                    item["rank_change_counts"]["unchanged"],
                    item["rank_change_counts"]["regressed"],
                    ", ".join(item["regressions"]) or "none",
                    item["acceptance_all_passed"],
                ]
                for label, item in (("Development", development), ("Held-out", heldout))
            ],
        ),
        "",
    ]
    return lines


def _truncate(text: str | None, limit: int) -> str | None:
    if text is None or len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def write_reports(
    run: EvaluationRun,
    output_dir: Path | None = None,
    baseline: dict[str, Any] | None = None,
    development: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into a new run directory and return their paths."""

    report = build_report(run, baseline=baseline, development=development)
    base = Path(output_dir or run.config.output_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = base / f"run-{stamp}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = base / f"run-{stamp}-{suffix}"
    run_dir.mkdir(parents=True)

    json_path = run_dir / "report.json"
    markdown_path = run_dir / "report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report) + "\n", encoding="utf-8")
    return json_path, markdown_path
