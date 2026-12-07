"""Unit tests for keyword tokenisation and BM25 scoring."""

import ast
import math
from pathlib import Path

import pytest

from app.services.retrieval import keyword_search
from app.services.retrieval.keyword_search import (
    DEFAULT_B,
    DEFAULT_K1,
    STOPWORDS,
    bm25_scores,
    bm25_scores_from_tokens,
    rank_by_score,
    tokenize,
)


# ---------------------------------------------------------------- tokenizer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The default management IP address is 192.168.50.1.", ["default", "management", "ip", "address", "192.168.50.1"]),
        ("served over HTTPS on port 8443", ["served", "https", "port", "8443"]),
        ("core hours from 10:00 to 15:00", ["core", "hours", "10:00", "15:00"]),
        ("10:00-15:00", ["10:00", "15:00"]),
        ("budget of GBP 2.4 million", ["budget", "gbp", "2.4", "million"]),
        ("Firmware 3.1 was released", ["firmware", "3.1", "released"]),
        ("raised from 97.1 to 99.3 percent", ["raised", "97.1", "99.3", "percent"]),
    ],
)
def test_dotted_identifiers_ips_ports_times_and_decimals_are_preserved(text, expected) -> None:
    assert tokenize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GBP 1,500 per year", ["gbp", "1500", "per", "year"]),
        ("1,800,000 records", ["1800000", "records"]),
        ("totals 2, 3 and 45,6789", ["totals", "2", "3", "45", "6789"]),
        ("item 12,34", ["item", "12", "34"]),
    ],
)
def test_thousands_separators_are_removed_only_between_three_digit_groups(text, expected) -> None:
    assert tokenize(text) == expected


def test_hyphenated_identifiers_keep_the_whole_token_and_its_parts() -> None:
    assert tokenize("The LG-400 replaces the LG-300") == ["lg-400", "lg", "400", "replaces", "lg-300", "lg", "300"]
    assert tokenize("Cortex-A53 and LTE Cat-M1") == ["cortex-a53", "cortex", "a53", "lte", "cat-m1", "cat", "m1"]
    assert tokenize("FIN-07 and D-07") == ["fin-07", "fin", "07", "d-07", "d", "07"]


def test_stopword_parts_of_hyphenated_identifiers_are_dropped_but_identifier_kept() -> None:
    assert tokenize("state-of-the-art") == ["state-of-the-art", "state", "art"]


def test_stray_hyphens_and_punctuation_separate_tokens() -> None:
    assert tokenize("well- known -- sensor_id/port@host!") == ["well", "known", "sensor", "id", "port", "host"]


def test_lowercasing_and_stopword_removal() -> None:
    assert tokenize("What IS the Notice Period for an Employee?") == ["notice", "period", "employee"]
    assert {"the", "is", "what", "and", "of"} <= STOPWORDS


def test_unicode_is_normalised_and_case_folded() -> None:
    assert tokenize("Café ÉTÉ Straße") == ["café", "été", "strasse"]
    assert tokenize("ＬＧ－４００ ８４４３") == ["lg-400", "lg", "400", "8443"]  # full-width forms (NFKC)
    assert tokenize("Zürich, 東京") == ["zürich", "東京"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "...", "the a of", "-- , ."])
def test_empty_or_stopword_only_input_gives_no_tokens(text) -> None:
    assert tokenize(text) == []


def test_tokens_keep_document_order_and_duplicates() -> None:
    text = "port 8443 port 8443"

    assert tokenize(text) == ["port", "8443", "port", "8443"]
    assert tokenize(text) == tokenize(text)


def test_possessives_and_contractions_do_not_leave_letter_tokens() -> None:
    assert tokenize("employee's manager couldn't") == ["employee", "manager", "couldn"]


def test_tokenize_rejects_non_strings() -> None:
    with pytest.raises(TypeError):
        tokenize(None)


# ---------------------------------------------------------------- BM25


def test_hand_computed_score() -> None:
    # N=3 chunks with token lengths 2, 1, 1 -> avgdl = 4/3; "banana" is in one chunk.
    # idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(8/3) = 0.980829
    # chunk 1: tf=1, len=2 -> 0.980829 * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / (4/3)))
    #                      = 0.980829 * 2.5 / 3.0625 = 0.800677
    scores = bm25_scores("banana", ["apple banana", "apple", "cherry"])

    assert scores[0] == pytest.approx(0.800677, abs=1e-6)
    assert scores[1:] == [0.0, 0.0]


def test_hand_computed_score_with_two_query_terms_and_no_length_normalisation() -> None:
    # b=0, k1=1.2. Chunks: [x, x, y], [y], [z]. Query: x y.
    # idf(x) = ln(1 + 2.5/1.5) = ln(8/3); idf(y) = ln(1 + 1.5/2.5) = ln(1.6)
    # chunk 1: x tf=2 -> ln(8/3) * 2 * 2.2 / (2 + 1.2); y tf=1 -> ln(1.6) * 2.2 / 2.2
    # chunk 2: y tf=1 -> ln(1.6)
    scores = bm25_scores_from_tokens(["x", "y"], [["x", "x", "y"], ["y"], ["z"]], k1=1.2, b=0.0)

    assert scores[0] == pytest.approx(math.log(8 / 3) * 4.4 / 3.2 + math.log(1.6))
    assert scores[1] == pytest.approx(math.log(1.6))
    assert scores[2] == 0.0


def test_defaults_are_the_documented_values() -> None:
    assert (DEFAULT_K1, DEFAULT_B) == (1.5, 0.75)


def test_repeated_query_terms_count_once() -> None:
    documents = [["port"], ["other"]]

    assert bm25_scores_from_tokens(["port", "port"], documents) == bm25_scores_from_tokens(["port"], documents)


def test_zero_matches_give_zero_scores_and_an_empty_ranking() -> None:
    scores = bm25_scores("warranty", ["apple banana", "cherry"])

    assert scores == [0.0, 0.0]
    assert rank_by_score(scores) == []


@pytest.mark.parametrize("query", ["", "the of and", "!!!"])
def test_query_without_tokens_gives_zero_scores(query) -> None:
    assert bm25_scores(query, ["the port", "a gateway"]) == [0.0, 0.0]


def test_no_documents_gives_no_scores() -> None:
    assert bm25_scores("port", []) == []
    assert rank_by_score([]) == []


def test_documents_without_tokens_score_zero() -> None:
    assert bm25_scores("port", ["", "the of"]) == [0.0, 0.0]
    assert bm25_scores("port", ["", "port 8443"])[1] > 0


def test_single_chunk_still_scores_positively() -> None:
    # N=1, df=1 -> idf = ln(1 + 0.5/1.5) = ln(4/3); len = avgdl, so the normaliser is k1.
    (score,) = bm25_scores("port", ["port 8443"])

    assert score == pytest.approx(math.log(4 / 3) * 2.5 / (1 + 1.5))


def test_term_frequency_saturates() -> None:
    # b=0 removes length effects; the gain from each extra occurrence shrinks
    # and the score stays below idf * (k1 + 1).
    documents = [["port"] * tf for tf in (1, 2, 3, 50)] + [["other"]]
    scores = bm25_scores_from_tokens(["port"], documents, b=0.0)
    idf = math.log(1 + (5 - 4 + 0.5) / (4 + 0.5))

    assert scores[0] < scores[1] < scores[2] < scores[3] < idf * (DEFAULT_K1 + 1)
    assert scores[1] - scores[0] > scores[2] - scores[1] > 0
    assert scores[3] == pytest.approx(idf * 2.5 * 50 / (50 + 1.5))


def test_k1_zero_ignores_term_frequency() -> None:
    scores = bm25_scores_from_tokens(["port"], [["port"], ["port"] * 9, ["x"]], k1=0.0)

    assert scores[0] == pytest.approx(scores[1])


def test_length_normalisation_penalises_longer_chunks() -> None:
    documents = [["port", "a1"], ["port", "a1", "a2", "a3", "a4", "a5", "a6", "a7"], ["other"]]

    normalised = bm25_scores_from_tokens(["port"], documents, b=0.75)
    unnormalised = bm25_scores_from_tokens(["port"], documents, b=0.0)

    assert normalised[0] > normalised[1] > 0
    assert unnormalised[0] == pytest.approx(unnormalised[1])


def test_rare_terms_outweigh_common_terms() -> None:
    # "gateway" is in every chunk; "8443" only in the last.
    documents = ["gateway gateway gateway setup", "gateway overview", "gateway port 8443"]

    scores = bm25_scores("gateway 8443", documents)

    assert rank_by_score(scores)[0] == 2


def test_identifier_query_matches_the_exact_chunk() -> None:
    documents = [
        "Network interfaces: two Gigabit Ethernet ports and an RS-485 serial port.",
        "The default management IP address is 192.168.50.1. The web management interface is served over HTTPS on port 8443.",
        "The LG-300 supports a maximum of 64 sensors.",
    ]

    scores = bm25_scores("What is the default management IP address and web interface port?", documents)

    assert rank_by_score(scores)[0] == 1


def test_ties_are_ranked_by_input_order_and_results_are_repeatable() -> None:
    documents = ["port 8443", "unrelated text", "port 8443", "port 8443"]

    first = bm25_scores("port", documents)
    second = bm25_scores("port", documents)

    assert first == second
    assert first[0] == first[2] == first[3]
    assert rank_by_score(first) == [0, 2, 3]


def test_rank_by_score_orders_best_first_and_drops_non_positive() -> None:
    assert rank_by_score([0.5, 0.0, 2.0, 0.5, -1.0]) == [2, 0, 3]


@pytest.mark.parametrize(
    ("k1", "b"),
    [(-0.1, 0.75), (1.5, -0.1), (1.5, 1.1), (math.nan, 0.75), (1.5, math.inf), (True, 0.75), ("1.5", 0.75)],
)
def test_invalid_parameters_are_rejected(k1, b) -> None:
    with pytest.raises(ValueError):
        bm25_scores("port", ["port"], k1=k1, b=b)


def test_string_inputs_where_sequences_are_expected_are_rejected() -> None:
    with pytest.raises(TypeError):
        bm25_scores("port", "port 8443")
    with pytest.raises(TypeError):
        bm25_scores_from_tokens("port", [["port"]])


def test_module_has_no_framework_or_service_imports() -> None:
    source = Path(keyword_search.__file__).read_text(encoding="utf-8")
    imported = {
        (node.module or "").split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert imported <= {"__future__", "collections", "math", "re", "unicodedata"}
