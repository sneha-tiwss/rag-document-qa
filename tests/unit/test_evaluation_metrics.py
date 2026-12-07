"""Tests for Precision@K, Recall@K and MRR with hand-computed examples."""

import pytest

from evaluation.metrics import (
    RetrievalMetrics,
    aggregate_retrieval_metrics,
    compute_retrieval_metrics,
    evidence_in_chunk,
    match_evidence,
    mean_defined,
)


def test_single_relevant_chunk_at_rank_one() -> None:
    metrics = compute_retrieval_metrics([{"E1"}, set(), set()], ["E1"], k=3)

    assert metrics.precision == pytest.approx(1 / 3)
    assert metrics.recall == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.hit == 1.0


def test_first_relevant_chunk_at_rank_three() -> None:
    matches = [set(), set(), {"E1"}, set(), set()]

    assert compute_retrieval_metrics(matches, ["E1"], k=5).reciprocal_rank == pytest.approx(1 / 3)
    at_two = compute_retrieval_metrics(matches, ["E1"], k=2)
    assert (at_two.precision, at_two.recall, at_two.reciprocal_rank, at_two.hit) == (0.0, 0.0, 0.0, 0.0)


def test_multiple_relevant_chunks_and_partial_recall() -> None:
    # Two evidence items; ranks 2 and 3 hold E1 (overlapping chunks), E2 is never retrieved.
    matches = [set(), {"E1"}, {"E1"}, set()]
    metrics = compute_retrieval_metrics(matches, ["E1", "E2"], k=4)

    assert metrics.precision == pytest.approx(2 / 4)
    assert metrics.recall == pytest.approx(1 / 2)  # evidence counted once, not per chunk
    assert metrics.reciprocal_rank == pytest.approx(1 / 2)
    assert metrics.relevant_retrieved == 2
    assert (metrics.evidence_found, metrics.evidence_total) == (1, 2)


def test_one_chunk_containing_all_evidence() -> None:
    metrics = compute_retrieval_metrics([{"E1", "E2"}], ["E1", "E2"], k=1)

    assert (metrics.precision, metrics.recall, metrics.reciprocal_rank) == (1.0, 1.0, 1.0)


def test_empty_retrieval_scores_zero_when_evidence_exists() -> None:
    metrics = compute_retrieval_metrics([], ["E1"], k=5)

    assert (metrics.precision, metrics.recall, metrics.reciprocal_rank, metrics.hit) == (0.0, 0.0, 0.0, 0.0)


def test_fewer_results_than_k_count_missing_slots_as_not_relevant() -> None:
    assert compute_retrieval_metrics([{"E1"}], ["E1"], k=5).precision == pytest.approx(1 / 5)


@pytest.mark.parametrize("matches", [[], [set(), {"other"}]])
def test_zero_relevant_evidence_gives_undefined_metrics(matches) -> None:
    metrics = compute_retrieval_metrics(matches, [], k=3)

    assert (metrics.precision, metrics.recall, metrics.reciprocal_rank, metrics.hit) == (None, None, None, None)
    assert metrics.evidence_total == 0


def test_evidence_ids_not_in_the_case_are_ignored() -> None:
    metrics = compute_retrieval_metrics([{"OTHER"}, {"E1"}], ["E1"], k=2)

    assert metrics.reciprocal_rank == 0.5
    assert metrics.relevant_retrieved == 1


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_is_rejected(k) -> None:
    with pytest.raises(ValueError):
        compute_retrieval_metrics([], ["E1"], k=k)


def test_mrr_and_aggregation_are_macro_averages_that_skip_undefined_questions() -> None:
    per_question = [
        compute_retrieval_metrics([{"A"}], ["A"], k=2),  # RR 1, P 0.5, R 1
        compute_retrieval_metrics([set(), {"B"}], ["B"], k=2),  # RR 0.5, P 0.5, R 1
        compute_retrieval_metrics([set(), set()], ["C"], k=2),  # RR 0, P 0, R 0
        compute_retrieval_metrics([set()], [], k=2),  # undefined, excluded
    ]

    overall = aggregate_retrieval_metrics(per_question)

    assert overall["questions_evaluated"] == 3
    assert overall["questions_without_evidence"] == 1
    assert overall["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert overall["precision"] == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert overall["recall"] == pytest.approx(2 / 3)
    assert overall["hit_rate"] == pytest.approx(2 / 3)


def test_aggregation_with_only_undefined_questions() -> None:
    overall = aggregate_retrieval_metrics([compute_retrieval_metrics([], [], k=1)])

    assert overall["mrr"] is None and overall["questions_evaluated"] == 0


def test_mean_defined() -> None:
    assert mean_defined([1.0, None, 0.0]) == 0.5
    assert mean_defined([None]) is None


def test_evidence_matching_ignores_whitespace_and_case_but_needs_the_full_quote() -> None:
    evidence = {"E1": "The default polling interval is 30 seconds.", "E2": "Firmware 3.1 was released"}
    chunk = "Sensors are added.\nThe DEFAULT polling\ninterval is 30   seconds. Firmware 3.1"

    assert evidence_in_chunk(chunk, evidence) == {"E1"}
    assert match_evidence([chunk, "nothing", "firmware 3.1 was released today"], evidence) == [
        {"E1"},
        set(),
        {"E2"},
    ]


def test_metrics_are_frozen() -> None:
    metrics = compute_retrieval_metrics([{"E1"}], ["E1"], k=1)

    assert isinstance(metrics, RetrievalMetrics)
    with pytest.raises(AttributeError):
        metrics.precision = 0.0
