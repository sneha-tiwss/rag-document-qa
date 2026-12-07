"""Unit tests for Reciprocal Rank Fusion."""

import ast
import math
from pathlib import Path

import pytest

from app.services.retrieval import fusion
from app.services.retrieval.fusion import DEFAULT_RRF_K, FusedItem, reciprocal_rank_fusion


def items(results: list[FusedItem]) -> list:
    return [result.item for result in results]


def test_default_k_is_60() -> None:
    assert DEFAULT_RRF_K == 60


def test_known_scores_and_ranks() -> None:
    # semantic: a, b, c   keyword: c, a
    # a = 1/61 + 1/62, b = 1/62, c = 1/63 + 1/61
    results = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]])
    by_item = {result.item: result for result in results}

    assert items(results) == ["a", "c", "b"]
    assert by_item["a"].score == pytest.approx(1 / 61 + 1 / 62)
    assert by_item["c"].score == pytest.approx(1 / 63 + 1 / 61)
    assert by_item["b"].score == pytest.approx(1 / 62)
    assert by_item["a"].ranks == (1, 2)
    assert by_item["b"].ranks == (2, None)
    assert by_item["c"].ranks == (3, 1)


def test_custom_k_and_weights() -> None:
    results = reciprocal_rank_fusion([["a", "b"], ["b"]], k=10, weights=[1.0, 0.5])
    by_item = {result.item: result.score for result in results}

    assert by_item["a"] == pytest.approx(1 / 11)
    assert by_item["b"] == pytest.approx(1 / 12 + 0.5 / 11)
    assert items(results) == ["b", "a"]


def test_single_ranking_keeps_its_order() -> None:
    ranking = [7, 3, 9, 1]

    results = reciprocal_rank_fusion([ranking])

    assert items(results) == ranking
    assert [result.ranks for result in results] == [(1,), (2,), (3,), (4,)]


def test_empty_second_ranking_keeps_the_first_order() -> None:
    # Hybrid retrieval with no keyword matches must equal the semantic order.
    assert items(reciprocal_rank_fusion([[4, 2, 6], []])) == [4, 2, 6]


def test_all_rankings_empty_gives_no_results() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


def test_disjoint_rankings_interleave_by_rank_with_semantic_first_on_ties() -> None:
    results = reciprocal_rank_fusion([["s1", "s2", "s3"], ["k1", "k2"]])

    assert items(results) == ["s1", "k1", "s2", "k2", "s3"]
    assert results[0].score == results[1].score == pytest.approx(1 / 61)


def test_exact_ties_are_broken_by_semantic_rank() -> None:
    # Swapped top two: both get 1/61 + 1/62. The semantic winner stays first.
    results = reciprocal_rank_fusion([["semantic_top", "keyword_top"], ["keyword_top", "semantic_top"]])

    assert results[0].score == results[1].score
    assert items(results) == ["semantic_top", "keyword_top"]
    # Reversing which ranking is primary reverses the tie-break.
    assert items(reciprocal_rank_fusion([["keyword_top", "semantic_top"], ["semantic_top", "keyword_top"]])) == [
        "keyword_top",
        "semantic_top",
    ]


def test_item_missing_from_semantic_ranking_loses_ties_to_ranked_items() -> None:
    # x is 2nd semantically (1/62); y is only in keyword at rank 2 (1/62).
    results = reciprocal_rank_fusion([["a", "x"], ["a", "y"]])

    assert items(results) == ["a", "x", "y"]


def test_ties_among_items_absent_from_semantic_follow_later_rankings_then_appearance() -> None:
    results = reciprocal_rank_fusion([["a"], ["p", "q"], ["q", "p"]])

    # p and q tie on score; neither is in the semantic list; p ranks higher in ranking 2.
    assert items(results)[:2] == ["p", "q"]


def test_tie_break_survives_floating_point_summation_order() -> None:
    # Three rankings whose reciprocal sums are equal mathematically but are
    # added in different orders.
    rankings = [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]

    results = reciprocal_rank_fusion(rankings, k=1)

    assert items(results) == ["a", "b", "c"]


def test_output_is_deterministic() -> None:
    rankings = [[5, 1, 3, 8], [3, 9, 5], [8, 9]]

    assert reciprocal_rank_fusion(rankings) == reciprocal_rank_fusion(rankings)


def test_tuples_and_other_hashables_are_supported() -> None:
    results = reciprocal_rank_fusion([[("doc", 1), ("doc", 2)], [("doc", 2)]])

    assert items(results) == [("doc", 2), ("doc", 1)]


def test_zero_weight_ranking_records_ranks_but_adds_nothing() -> None:
    results = reciprocal_rank_fusion([["a", "b"], ["b"]], weights=[1.0, 0.0])

    assert items(results) == ["a", "b"]
    assert results[1].score == pytest.approx(1 / 62)
    assert results[1].ranks == (2, 1)


@pytest.mark.parametrize("k", [0, -1, math.nan, math.inf, True, "60", None])
def test_invalid_k_is_rejected(k) -> None:
    with pytest.raises(ValueError, match="k must"):
        reciprocal_rank_fusion([["a"]], k=k)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([1.0], "one value per ranking"),
        ([1.0, 1.0, 1.0], "one value per ranking"),
        ([1.0, -0.5], "non-negative"),
        ([1.0, math.nan], "non-negative"),
        ([1.0, True], "non-negative"),
        ([0.0, 0.0], "positive"),
    ],
)
def test_invalid_weights_are_rejected(weights, message) -> None:
    with pytest.raises(ValueError, match=message):
        reciprocal_rank_fusion([["a"], ["b"]], weights=weights)


@pytest.mark.parametrize("rankings", [[], (), "ab", [["a"], "bc"]])
def test_invalid_rankings_are_rejected(rankings) -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(rankings)


def test_duplicate_item_within_a_ranking_is_rejected() -> None:
    with pytest.raises(ValueError, match="more than once"):
        reciprocal_rank_fusion([["a", "b", "a"]])


def test_module_has_no_framework_or_service_imports() -> None:
    tree = ast.parse(Path(fusion.__file__).read_text(encoding="utf-8"))
    imported = {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}

    assert imported <= {"__future__", "collections", "dataclasses", "math"}
