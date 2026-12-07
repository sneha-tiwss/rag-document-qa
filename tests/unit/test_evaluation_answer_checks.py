"""Tests for deterministic answer normalisation, matching, abstention and source checks."""

import pytest

from app.api.routes.documents import NO_RELEVANT_INFORMATION_ANSWER
from app.services.rag.answer_prompt import INSUFFICIENT_CONTEXT_ANSWER
from evaluation.answer_checks import (
    check_answer,
    check_sources,
    citation_markers,
    contains_phrase,
    exact_match,
    is_abstention,
    key_facts_found,
    normalize_answer,
    token_f1,
    tokenize,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The budget is GBP 2.4 million.", "budget is gbp 2.4 million"),
        ("A learning budget of 1,500 per year", "learning budget of 1500 per year"),
        ("Accuracy rose to 99.3%!", "accuracy rose to 99.3 percent"),
        ("Core hours: 10:00-15:00", "core hours 10 00 15 00"),
        ("IP 192.168.50.1, port 8443.", "ip 192.168.50.1 port 8443"),
        ("ＣＦＯ approval", "cfo approval"),  # full-width characters (NFKC)
        ("  ", ""),
    ],
)
def test_normalisation_rules(text, expected) -> None:
    assert normalize_answer(text) == expected


def test_thousands_separator_only_removed_between_digits() -> None:
    assert tokenize("1,500 and 2, 3") == ["1500", "and", "2", "3"]


def test_exact_match_ignores_case_punctuation_and_articles() -> None:
    assert exact_match("The CFO.", "cfo")
    assert not exact_match("The CFO approves.", "cfo")


def test_token_f1_known_values() -> None:
    assert token_f1("72 hours", "up to 72 hours") == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert token_f1("nothing shared", "72 hours") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("", "x") == 0.0


def test_key_facts_need_a_contiguous_token_run_from_any_alternative() -> None:
    answer = "Probation lasts six months; notice is 2 weeks during probation."
    facts = [["6 months", "six months"], ["2 weeks"], ["4 weeks"], ["weeks 2"]]

    assert key_facts_found(answer, facts) == [True, True, False, False]


def test_key_fact_numbers_do_not_match_inside_larger_numbers() -> None:
    assert key_facts_found("The limit is 2600 USD", [["260"]]) == [False]
    assert key_facts_found("It costs 1,500 GBP", [["1500"], ["1,500"]]) == [True, True]


def test_contains_phrase_with_empty_phrase_is_false() -> None:
    assert not contains_phrase("anything", "!!")


@pytest.mark.parametrize(
    "answer",
    [
        INSUFFICIENT_CONTEXT_ANSWER,
        NO_RELEVANT_INFORMATION_ANSWER,
        "The document does not specify the price.",
        "This is not mentioned in the excerpts.",
        "I could not find that information.",
    ],
)
def test_abstentions_are_detected(answer) -> None:
    assert is_abstention(answer)


@pytest.mark.parametrize("answer", ["The CFO must approve it.", "Up to 72 hours of readings.", "Mention it to HR."])
def test_direct_answers_are_not_abstentions(answer) -> None:
    assert not is_abstention(answer)


@pytest.mark.parametrize(
    "answer", ["See page 3.", "As stated on p. 2", "Budget is 2.4m [1].", "Excerpt 2 says so.", "Sources: excerpt"]
)
def test_citation_like_text_is_flagged(answer) -> None:
    assert citation_markers(answer)


def test_plain_answer_has_no_citation_markers() -> None:
    assert citation_markers("The budget is GBP 2.4 million, approved in 2026.") == []


def sources(**overrides):
    values = dict(
        answer="The budget is GBP 2.4 million.",
        source_document_ids=["doc", "doc"],
        source_pages=[1, 2],
        source_evidence=[{"E1"}, {"E2"}],
        document_id="doc",
        evidence_ids=["E1", "E2"],
        expected_pages=[1],
    )
    values.update(overrides)
    return check_sources(**values)


def test_source_check_passes_with_full_evidence_coverage() -> None:
    check = sources()

    assert check.passed
    assert check.supporting_source_present is True
    assert check.all_evidence_present is True
    assert check.evidence_coverage == 1.0
    assert check.missing_evidence_ids == []
    assert check.source_pages == [1, 2]


def test_full_coverage_can_come_from_one_chunk_holding_all_evidence() -> None:
    check = sources(source_evidence=[{"E1", "E2"}, set()])

    assert check.all_evidence_present is True and check.passed


def test_partial_evidence_coverage_fails_but_stays_distinguishable_from_none() -> None:
    check = sources(source_evidence=[{"E1"}, set()])

    assert not check.passed
    assert check.supporting_source_present is True
    assert check.all_evidence_present is False
    assert check.evidence_coverage == 0.5
    assert check.missing_evidence_ids == ["E2"]


def test_source_check_fails_without_supporting_source() -> None:
    check = sources(source_evidence=[set(), set()])

    assert check.supporting_source_present is False
    assert check.all_evidence_present is False
    assert check.missing_evidence_ids == ["E1", "E2"]
    assert not check.passed


def test_source_check_fails_on_foreign_document_or_citation_text() -> None:
    assert not sources(source_document_ids=["doc", "other"]).passed
    assert not sources(answer="The budget is GBP 2.4 million (page 1).").passed


def test_source_check_for_unanswerable_question_and_empty_sources() -> None:
    check = sources(source_document_ids=[], source_pages=[], source_evidence=[], evidence_ids=[], expected_pages=[])

    assert check.supporting_source_present is None
    assert check.all_evidence_present is None
    assert check.evidence_coverage is None
    assert check.missing_evidence_ids == []
    assert check.passed


def test_answerable_case_passes_with_all_key_facts() -> None:
    check = check_answer(
        answer="Up to 72 hours.",
        expected_answer="Up to 72 hours of readings.",
        key_facts=[["72 hours"]],
        answerable=True,
        sources=sources(),
    )

    assert check.passed and check.abstention_correct
    assert check.key_fact_recall == 1.0
    assert not check.exact_match


def test_answerable_case_with_all_key_facts_fails_on_partial_evidence_coverage() -> None:
    check = check_answer(
        answer="Up to 72 hours.",
        expected_answer="Up to 72 hours of readings.",
        key_facts=[["72 hours"]],
        answerable=True,
        sources=sources(source_evidence=[{"E1"}, set()]),
    )

    assert check.key_fact_recall == 1.0
    assert not check.passed


def test_answerable_case_fails_on_missing_fact_or_abstention() -> None:
    missing = check_answer(
        answer="24 hours.", expected_answer="72 hours", key_facts=[["72 hours"]], answerable=True, sources=sources()
    )
    abstained = check_answer(
        answer=f"72 hours. {INSUFFICIENT_CONTEXT_ANSWER}",
        expected_answer="72 hours",
        key_facts=[["72 hours"]],
        answerable=True,
        sources=sources(),
    )

    assert not missing.passed and missing.key_fact_recall == 0.0
    assert not abstained.passed and not abstained.abstention_correct


def test_unanswerable_case_requires_abstention() -> None:
    empty_sources = sources(evidence_ids=[], expected_pages=[])
    good = check_answer(
        answer=NO_RELEVANT_INFORMATION_ANSWER,
        expected_answer="Not stated.",
        key_facts=[],
        answerable=False,
        sources=empty_sources,
    )
    bad = check_answer(
        answer="It costs 499 USD.", expected_answer="Not stated.", key_facts=[], answerable=False, sources=empty_sources
    )

    assert good.passed and good.abstention_correct and good.key_fact_recall is None
    assert not bad.passed and not bad.abstention_correct
