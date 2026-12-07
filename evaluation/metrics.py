"""Deterministic retrieval metrics: Precision@K, Recall@K and MRR.

Definitions (for one question, given the ranked retrieved chunks):

* A retrieved chunk is **relevant** if it fully contains at least one of the
  question's evidence quotes (whitespace-insensitive, case-insensitive).
* **Precision@K** = relevant chunks among the top K / K. The denominator is
  always K, so when fewer than K chunks are retrieved the missing slots count
  as not relevant.
* **Recall@K** = evidence items found in at least one of the top K chunks /
  total evidence items. Recall counts evidence, not chunks, because chunk
  overlap can place the same quote in two chunks; it is 1.0 only when every
  piece of evidence was retrieved.
* **Reciprocal rank@K** = 1 / rank of the first relevant chunk within the top
  K, or 0 if none of the top K is relevant. **MRR@K** is its mean.
* **Hit@K** = 1 if any of the top K chunks is relevant, else 0.

Edge cases:

* **Zero relevant evidence** (unanswerable questions): every metric is
  undefined and reported as ``None``. These questions are excluded from the
  aggregates and counted separately.
* **Empty retrieval** for a question that has evidence: every metric is 0.

Aggregation: macro-average, i.e. the unweighted mean over the questions whose
metric is defined, so every question counts equally.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from evaluation.dataset import normalize_whitespace


@dataclass(frozen=True)
class RetrievalMetrics:
    """Metrics for one question at one K. ``None`` means undefined."""

    k: int
    precision: float | None
    recall: float | None
    reciprocal_rank: float | None
    hit: float | None
    relevant_retrieved: int
    evidence_found: int
    evidence_total: int


def evidence_in_chunk(chunk_text: str, evidence_texts: Mapping[str, str]) -> set[str]:
    """Return the IDs of the evidence quotes fully contained in ``chunk_text``."""

    normalized_chunk = normalize_whitespace(chunk_text)
    return {
        evidence_id
        for evidence_id, quote in evidence_texts.items()
        if normalize_whitespace(quote) in normalized_chunk
    }


def match_evidence(
    chunk_texts: Sequence[str],
    evidence_texts: Mapping[str, str],
) -> list[set[str]]:
    """For each ranked chunk, the set of evidence IDs it contains."""

    return [evidence_in_chunk(text, evidence_texts) for text in chunk_texts]


def compute_retrieval_metrics(
    matches: Sequence[set[str]],
    evidence_ids: Iterable[str],
    k: int,
) -> RetrievalMetrics:
    """Compute metrics at ``k`` from per-rank evidence matches (best rank first)."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    all_evidence = set(evidence_ids)
    top = list(matches[:k])
    relevant_flags = [bool(found & all_evidence) for found in top]
    found_evidence = set().union(*top) & all_evidence if top else set()

    if not all_evidence:
        return RetrievalMetrics(
            k=k,
            precision=None,
            recall=None,
            reciprocal_rank=None,
            hit=None,
            relevant_retrieved=sum(relevant_flags),
            evidence_found=0,
            evidence_total=0,
        )

    first_rank = next((rank for rank, flag in enumerate(relevant_flags, start=1) if flag), None)
    return RetrievalMetrics(
        k=k,
        precision=sum(relevant_flags) / k,
        recall=len(found_evidence) / len(all_evidence),
        reciprocal_rank=0.0 if first_rank is None else 1.0 / first_rank,
        hit=1.0 if first_rank is not None else 0.0,
        relevant_retrieved=sum(relevant_flags),
        evidence_found=len(found_evidence),
        evidence_total=len(all_evidence),
    )


def mean_defined(values: Iterable[float | None]) -> float | None:
    """Mean of the values that are not ``None``; ``None`` if there are none."""

    defined = [value for value in values if value is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


def aggregate_retrieval_metrics(per_question: Sequence[RetrievalMetrics]) -> dict[str, object]:
    """Macro-average metrics at one K across questions, skipping undefined ones."""

    defined = [metrics for metrics in per_question if metrics.evidence_total > 0]
    return {
        "questions_evaluated": len(defined),
        "questions_without_evidence": len(per_question) - len(defined),
        "precision": mean_defined(metrics.precision for metrics in defined),
        "recall": mean_defined(metrics.recall for metrics in defined),
        "mrr": mean_defined(metrics.reciprocal_rank for metrics in defined),
        "hit_rate": mean_defined(metrics.hit for metrics in defined),
    }
