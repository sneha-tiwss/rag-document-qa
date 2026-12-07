"""Compare retrieval modes, and check a run against a frozen baseline report.

``compare_modes`` puts two modes' results side by side: overall and
per-document metrics at every K, each answerable question's first-relevant
rank in both modes (improved, unchanged or regressed), the unanswerable
questions listed separately, focus cases, and fixed acceptance criteria.

Ranks are compared within the retrieval depth: a question whose evidence is not
retrieved at all has rank ``None``, which counts as worse than any rank.
Metric definitions, including Precision@K's fixed denominator K, are those in
``evaluation.metrics``; nothing is recomputed differently here.

``load_baseline`` reads a report saved earlier (such as the Stage 20 semantic
baseline) without changing it, and ``compare_with_baseline`` checks that a
semantic run reproduces that baseline's per-question ranks and overall metrics.

``load_development_report`` reads a saved two-mode report (the Stage 21D run on
the development dataset v1.0.0) and ``compare_with_development`` puts its
comparison next to the current one, labelled development versus held-out.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

from evaluation.metrics import aggregate_retrieval_metrics
from evaluation.pipeline import EVALUATION_DIR, CaseResult


DEFAULT_BASELINE_PATH = EVALUATION_DIR / "baselines" / "stage20_semantic_minilm.json"
DEFAULT_DEVELOPMENT_REPORT_PATH = EVALUATION_DIR / "baselines" / "stage21d_dev_semantic_vs_hybrid.json"
DEFAULT_FOCUS_CASES = ("GW-001",)
FOCUS_REQUIRED_RANK = 5
FOCUS_TARGET_RANK = 3
METRIC_NAMES = ("precision", "recall", "mrr", "hit_rate")
_TOLERANCE = 1e-9


class BaselineError(ValueError):
    """Raised when a baseline report is missing or not in the expected format."""


def first_relevant_rank(result: CaseResult) -> int | None:
    """1-based rank of the first retrieved chunk that contains any evidence, or None."""

    wanted = {item.evidence_id for item in result.case.evidence}
    for rank, found in enumerate(result.evidence_matches, start=1):
        if found & wanted:
            return rank
    return None


def _rank_value(rank: int | None) -> float:
    return math.inf if rank is None else rank


def rank_status(baseline_rank: int | None, candidate_rank: int | None) -> str:
    """"improved", "regressed" or "unchanged"; a missing rank is worse than any rank."""

    before, after = _rank_value(baseline_rank), _rank_value(candidate_rank)
    if after < before:
        return "improved"
    if after > before:
        return "regressed"
    return "unchanged"


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _aggregate(results: Sequence[CaseResult], k: int) -> dict[str, Any]:
    raw = aggregate_retrieval_metrics([result.metrics[k] for result in results])
    return {key: (_round(value) if isinstance(value, float) else value) for key, value in raw.items()}


def _raw_aggregate(results: Sequence[CaseResult], k: int) -> dict[str, Any]:
    return aggregate_retrieval_metrics([result.metrics[k] for result in results])


def _delta(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return round(after - before, 4)


def compare_modes(
    baseline_results: Sequence[CaseResult],
    candidate_results: Sequence[CaseResult],
    k_values: Sequence[int],
    *,
    baseline_mode: str = "semantic",
    candidate_mode: str = "hybrid",
    focus_case_ids: Sequence[str] = DEFAULT_FOCUS_CASES,
) -> dict[str, Any]:
    """Side-by-side comparison of two modes evaluated on the same cases, in the same order."""

    base_ids = [result.case.case_id for result in baseline_results]
    if base_ids != [result.case.case_id for result in candidate_results]:
        raise ValueError("both modes must be evaluated on the same cases in the same order")
    k_values = sorted(set(k_values))
    modes = (baseline_mode, candidate_mode)
    pairs = list(zip(baseline_results, candidate_results))

    overall = {}
    for k in k_values:
        before, after = _raw_aggregate(baseline_results, k), _raw_aggregate(candidate_results, k)
        overall[f"k={k}"] = {
            baseline_mode: _aggregate(baseline_results, k),
            candidate_mode: _aggregate(candidate_results, k),
            "delta": {name: _delta(after[name], before[name]) for name in METRIC_NAMES},
        }

    per_document: dict[str, Any] = {}
    for document_key in dict.fromkeys(result.case.document_key for result in baseline_results):
        selected = [(b, c) for b, c in pairs if b.case.document_key == document_key]
        per_document[document_key] = {
            f"k={k}": {
                baseline_mode: _aggregate([b for b, _ in selected], k),
                candidate_mode: _aggregate([c for _, c in selected], k),
            }
            for k in k_values
        }

    per_category: dict[str, Any] = {}
    categories = sorted({category for result in baseline_results for category in result.case.categories})
    for category in categories:
        if category == "unanswerable":
            continue
        selected = [(b, c) for b, c in pairs if category in b.case.categories]
        per_category[category] = {
            "questions": len(selected),
            **{
                f"k={k}": {
                    baseline_mode: _aggregate([b for b, _ in selected], k),
                    candidate_mode: _aggregate([c for _, c in selected], k),
                }
                for k in k_values
            },
        }

    k_max = max(k_values)
    per_question = []
    unanswerable = []
    for base, candidate in pairs:
        case = base.case
        if not case.answerable:
            unanswerable.append(
                {
                    "case_id": case.case_id,
                    "document_key": case.document_key,
                    "question": case.question,
                    "top_similarity": {
                        mode: (_round(result.retrieved[0].similarity_score) if result.retrieved else None)
                        for mode, result in zip(modes, (base, candidate))
                    },
                    "retrieved_chunk_indexes": {
                        mode: [chunk.chunk_index for chunk in result.retrieved]
                        for mode, result in zip(modes, (base, candidate))
                    },
                }
            )
            continue
        base_rank, candidate_rank = first_relevant_rank(base), first_relevant_rank(candidate)
        per_question.append(
            {
                "case_id": case.case_id,
                "document_key": case.document_key,
                "categories": list(case.categories),
                "first_relevant_rank": {baseline_mode: base_rank, candidate_mode: candidate_rank},
                f"recall@{k_max}": {
                    baseline_mode: _round(base.metrics[k_max].recall),
                    candidate_mode: _round(candidate.metrics[k_max].recall),
                },
                "status": rank_status(base_rank, candidate_rank),
                "errors": {
                    mode: result.retrieval_error
                    for mode, result in zip(modes, (base, candidate))
                    if result.retrieval_error
                },
            }
        )

    by_status = {
        status: [item["case_id"] for item in per_question if item["status"] == status]
        for status in ("improved", "unchanged", "regressed")
    }

    # Every answerable case where the baseline mode does better on any measure:
    # an earlier first relevant rank, or higher recall at some K.
    baseline_better = []
    for base, candidate in pairs:
        if not base.case.answerable:
            continue
        reasons = []
        base_rank, candidate_rank = first_relevant_rank(base), first_relevant_rank(candidate)
        if rank_status(base_rank, candidate_rank) == "regressed":
            reasons.append(f"first relevant rank {_rank_label(base_rank)} -> {_rank_label(candidate_rank)}")
        for k in k_values:
            before, after = base.metrics[k].recall, candidate.metrics[k].recall
            if before is not None and after is not None and after < before - _TOLERANCE:
                reasons.append(f"recall@{k} {_round(before)} -> {_round(after)}")
        if reasons:
            baseline_better.append(
                {"case_id": base.case.case_id, "categories": list(base.case.categories), "reasons": reasons}
            )

    by_id = {item["case_id"]: item for item in per_question}
    focus = {}
    for case_id in focus_case_ids:
        item = by_id.get(case_id)
        if item is None:
            focus[case_id] = {"present": False}
            continue
        rank = item["first_relevant_rank"][candidate_mode]
        focus[case_id] = {
            "present": True,
            "first_relevant_rank": item["first_relevant_rank"],
            f"in_top_{FOCUS_REQUIRED_RANK}": rank is not None and rank <= FOCUS_REQUIRED_RANK,
            f"in_top_{FOCUS_TARGET_RANK}": rank is not None and rank <= FOCUS_TARGET_RANK,
            "status": item["status"],
        }

    acceptance = _acceptance(overall, focus, by_status, k_values, baseline_mode, candidate_mode)
    return {
        "modes": list(modes),
        "baseline_mode": baseline_mode,
        "candidate_mode": candidate_mode,
        "k_values": k_values,
        "note": (
            "Averages cover answerable questions only. Ranks are within the retrieval depth; "
            "'not retrieved' counts as worse than any rank. Precision@K always divides by K."
        ),
        "overall": overall,
        "per_document": per_document,
        "per_category": per_category,
        "per_question": per_question,
        "baseline_mode_better": baseline_better,
        "rank_changes": {status: ids for status, ids in by_status.items()},
        "rank_change_counts": {status: len(ids) for status, ids in by_status.items()},
        "focus_cases": focus,
        "unanswerable": unanswerable,
        "acceptance": acceptance,
    }


def _rank_label(rank: int | None) -> str:
    return "not retrieved" if rank is None else str(rank)


def _acceptance(overall, focus, by_status, k_values, baseline_mode, candidate_mode) -> dict[str, Any]:
    """The fixed Stage 21 acceptance criteria, decided before the real run."""

    criteria = []
    for case_id, item in focus.items():
        if not item.get("present"):
            criteria.append(
                {
                    "id": f"focus:{case_id}",
                    "description": f"{case_id} evidence in the top {FOCUS_REQUIRED_RANK} ({candidate_mode})",
                    "passed": None,
                    "details": "case not in the dataset; not evaluated",
                }
            )
            continue
        rank = item["first_relevant_rank"][candidate_mode]
        criteria.append(
            {
                "id": f"focus:{case_id}",
                "description": (
                    f"{case_id} evidence in the top {FOCUS_REQUIRED_RANK} ({candidate_mode}); "
                    f"top {FOCUS_TARGET_RANK} is the target"
                ),
                "passed": item[f"in_top_{FOCUS_REQUIRED_RANK}"],
                "target_met": item[f"in_top_{FOCUS_TARGET_RANK}"],
                "details": f"first relevant rank {rank if rank is not None else 'not retrieved'}",
            }
        )

    regressed = by_status["regressed"]
    criteria.append(
        {
            "id": "no_rank_regressions",
            "description": "No answerable question's first-relevant rank gets worse",
            "passed": not regressed,
            "details": "regressed: " + (", ".join(regressed) if regressed else "none"),
        }
    )

    drops = []
    for k in k_values:
        values = overall[f"k={k}"]
        for name in ("recall", "mrr"):
            before, after = values[baseline_mode][name], values[candidate_mode][name]
            if before is not None and after is not None and after < before - _TOLERANCE:
                drops.append(f"{name}@{k}: {before} -> {after}")
    criteria.append(
        {
            "id": "recall_and_mrr_do_not_decrease",
            "description": "Recall@K and MRR@K do not decrease at any evaluated K",
            "passed": not drops,
            "details": "decreases: " + ("; ".join(drops) if drops else "none"),
        }
    )

    decided = [criterion["passed"] for criterion in criteria if criterion["passed"] is not None]
    return {"criteria": criteria, "all_passed": all(decided) if decided else None, "regressions": regressed}


# ---------------------------------------------------------------- baseline


def load_baseline(path: Path = DEFAULT_BASELINE_PATH) -> dict[str, Any]:
    """Read a saved report (read-only) and return the parts used for comparison."""

    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BaselineError(f"Baseline report not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BaselineError("Baseline report is not valid JSON") from exc

    try:
        retrieval = report["deterministic"]["retrieval"]
        baseline = {
            "path": Path(path).name,
            "started_at": report["started_at"],
            "dataset_version": report["dataset"]["version"],
            "dataset_sha256": report["dataset"]["sha256"],
            "embedding_model": report["configuration"]["embedding_model"],
            # Absent from reports written before the revision was pinned.
            "embedding_model_revision": report["configuration"].get("embedding_model_revision"),
            "chunk_size": report["configuration"]["chunk_size"],
            "chunk_overlap": report["configuration"]["chunk_overlap"],
            "retrieval_mode": report["configuration"].get("retrieval_mode", "semantic"),
            "overall": retrieval["overall"],
            "first_relevant_rank": {
                item["case_id"]: item["first_relevant_rank"]
                for item in retrieval["per_question"]
                if item["answerable"]
            },
        }
    except (KeyError, TypeError) as exc:
        raise BaselineError("Baseline report does not have the expected structure") from exc
    return baseline


def compare_with_baseline(
    baseline: dict[str, Any],
    results: Sequence[CaseResult],
    k_values: Sequence[int],
    *,
    dataset_sha256: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model_revision: str | None = None,
) -> dict[str, Any]:
    """Check that ``results`` (semantic) reproduce the baseline's ranks and overall metrics.

    Embedding model revisions are compared only when both runs recorded one.
    Reports written before the revision was pinned do not record it; the check
    then says so in ``notes`` instead of treating the revisions as equal.
    """

    differences: list[str] = []
    notes: list[str] = []
    baseline_revision = baseline.get("embedding_model_revision")
    revision_differs = (
        baseline_revision is not None
        and embedding_model_revision is not None
        and baseline_revision != embedding_model_revision
    )
    comparable = (
        baseline["dataset_sha256"] == dataset_sha256
        and baseline["embedding_model"] == embedding_model
        and not revision_differs
        and baseline["chunk_size"] == chunk_size
        and baseline["chunk_overlap"] == chunk_overlap
    )
    if baseline["dataset_sha256"] != dataset_sha256:
        differences.append("dataset file differs from the baseline's")
    if baseline["embedding_model"] != embedding_model:
        differences.append(f"embedding model differs: {baseline['embedding_model']} vs {embedding_model}")
    if revision_differs:
        differences.append(
            f"embedding model revision differs: {baseline_revision} vs {embedding_model_revision}"
        )
    elif baseline_revision is None or embedding_model_revision is None:
        missing = "the baseline report" if baseline_revision is None else "this run"
        notes.append(
            f"{missing} does not record an embedding model revision, so the revisions were not compared"
        )
    if (baseline["chunk_size"], baseline["chunk_overlap"]) != (chunk_size, chunk_overlap):
        differences.append("chunk settings differ from the baseline's")

    for result in results:
        case_id = result.case.case_id
        if case_id in baseline["first_relevant_rank"]:
            expected, actual = baseline["first_relevant_rank"][case_id], first_relevant_rank(result)
            if expected != actual:
                differences.append(f"{case_id} first relevant rank: baseline {expected}, now {actual}")

    for k in sorted(set(k_values)):
        key = f"k={k}"
        if key not in baseline["overall"]:
            continue
        current = _aggregate(results, k)
        for name in METRIC_NAMES:
            if baseline["overall"][key][name] != current[name]:
                differences.append(f"{name}@{k}: baseline {baseline['overall'][key][name]}, now {current[name]}")

    return {
        "baseline_file": baseline["path"],
        "baseline_started_at": baseline["started_at"],
        "baseline_mode": baseline["retrieval_mode"],
        "comparable": comparable,
        "reproduced": comparable and not differences,
        "differences": differences,
        "notes": notes,
    }


# ---------------------------------------------------------------- development vs held-out


def load_development_report(path: Path = DEFAULT_DEVELOPMENT_REPORT_PATH) -> dict[str, Any]:
    """Read a saved two-mode report (read-only) and return its comparison summary."""

    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BaselineError(f"Development report not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BaselineError("Development report is not valid JSON") from exc

    try:
        comparison = report["comparison"]
        if not comparison:
            raise BaselineError("Development report has no mode comparison; it must come from --retrieval-mode both")
        return {
            "path": Path(path).name,
            "started_at": report["started_at"],
            "dataset_version": report["dataset"]["version"],
            "dataset_sha256": report["dataset"]["sha256"],
            "case_count": report["dataset"]["case_count"],
            "answerable_cases": report["dataset"]["answerable_cases"],
            "embedding_model": report["configuration"]["embedding_model"],
            "hybrid": report["configuration"].get("hybrid"),
            "baseline_mode": comparison["baseline_mode"],
            "candidate_mode": comparison["candidate_mode"],
            "overall": comparison["overall"],
            "rank_change_counts": comparison["rank_change_counts"],
            "regressions": comparison["acceptance"]["regressions"],
            "acceptance_all_passed": comparison["acceptance"]["all_passed"],
        }
    except (KeyError, TypeError) as exc:
        raise BaselineError("Development report does not have the expected structure") from exc


def compare_with_development(
    development: dict[str, Any],
    comparison: dict[str, Any],
    *,
    dataset_version: str,
    dataset_sha256: str,
    case_count: int,
    answerable_cases: int,
    hybrid_settings: dict[str, Any] | None,
) -> dict[str, Any]:
    """Development (tuning-time) results next to this run's held-out results, per K."""

    base, cand = comparison["baseline_mode"], comparison["candidate_mode"]
    if (development["baseline_mode"], development["candidate_mode"]) != (base, cand):
        raise ValueError("development report compares different modes")
    overall = {}
    for key, current in comparison["overall"].items():
        if key not in development["overall"]:
            continue
        previous = development["overall"][key]
        overall[key] = {
            name: {
                "development": {base: previous[base][name], cand: previous[cand][name], "delta": previous["delta"][name]},
                "heldout": {base: current[base][name], cand: current[cand][name], "delta": current["delta"][name]},
            }
            for name in METRIC_NAMES
        }

    def settings(hybrid):
        return None if not hybrid else (hybrid.get("candidate_k"), hybrid.get("rrf_k"))

    return {
        "note": (
            "Development: the dataset the hybrid design was checked on (its failure case motivated "
            "hybrid retrieval). Held-out: an independent dataset written before any retrieval was "
            "run on it and not used for tuning. Only the held-out figures test generalisation."
        ),
        "development": {
            "file": development["path"],
            "started_at": development["started_at"],
            "dataset_version": development["dataset_version"],
            "questions": development["case_count"],
            "answerable": development["answerable_cases"],
            "rank_change_counts": development["rank_change_counts"],
            "regressions": development["regressions"],
            "acceptance_all_passed": development["acceptance_all_passed"],
        },
        "heldout": {
            "dataset_version": dataset_version,
            "questions": case_count,
            "answerable": answerable_cases,
            "rank_change_counts": comparison["rank_change_counts"],
            "regressions": comparison["acceptance"]["regressions"],
            "acceptance_all_passed": comparison["acceptance"]["all_passed"],
        },
        "same_dataset": development["dataset_sha256"] == dataset_sha256,
        "same_hybrid_settings": settings(development["hybrid"]) == settings(hybrid_settings),
        "overall": overall,
    }
