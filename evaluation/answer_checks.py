"""Deterministic answer checks.

These are transparent **proxy** checks. They look for exact strings and
tokens, so they can confirm that an expected fact or phrase is present. They
cannot prove that an answer is semantically correct or faithful to the
document: a correct paraphrase can fail, and an answer that contains the right
number in a wrong statement can pass.

Normalisation, used for every comparison:

1. Unicode NFKC, then lower case.
2. Thousands separators between digits are removed ("1,500" -> "1500").
3. "%" becomes the word "percent".
4. Text is split into tokens: numbers, including decimals and dotted values
   ("2.4", "192.168.50.1"), and runs of letters and digits. All other
   punctuation is dropped, so "10:00" becomes "10 00".
5. The articles "a", "an" and "the" are removed.

Checks:

* **Exact match**: the normalised answer equals the normalised expected answer.
* **Token F1**: SQuAD-style overlap between answer and expected answer tokens.
* **Key facts**: each key fact lists acceptable alternatives. It is found if any
  alternative's tokens appear as a contiguous run in the answer's tokens.
* **Abstention**: the answer contains one of ``ABSTENTION_PHRASES``.
* **Source references**: sources are the retrieved chunks returned with the
  answer. They must all belong to the asked document, together they must contain
  every evidence item when the question is answerable, and the answer text must
  not contain citation-like markers, which the answer prompt forbids.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import re
import unicodedata

from app.api.routes.documents import NO_RELEVANT_INFORMATION_ANSWER
from app.services.rag.answer_prompt import INSUFFICIENT_CONTEXT_ANSWER


ARTICLES = frozenset({"a", "an", "the"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"\d+(?:\.\d+)*|[a-z0-9]+")

ABSTENTION_PHRASES: tuple[str, ...] = (
    INSUFFICIENT_CONTEXT_ANSWER,
    NO_RELEVANT_INFORMATION_ANSWER,
    "not contain enough information",
    "does not contain information",
    "do not contain information",
    "not enough information",
    "no information",
    "couldn't find",
    "could not find",
    "cannot find",
    "not mentioned",
    "is not stated",
    "are not stated",
    "not specified",
    "does not specify",
    "do not specify",
    "does not say",
    "do not say",
    "does not state",
    "do not state",
    "not provided",
    "cannot be determined",
    "cannot answer",
    "unable to answer",
)

_CITATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpages?\s*\d+", re.IGNORECASE),
    re.compile(r"\bp{1,2}\.\s*\d+", re.IGNORECASE),
    re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]"),
    re.compile(r"\bexcerpts?\s*#?\s*\d+", re.IGNORECASE),
    re.compile(r"\bsources?\s*:", re.IGNORECASE),
    re.compile(r"</?\s*document_excerpt", re.IGNORECASE),
)


def tokenize(text: str) -> list[str]:
    """Apply the normalisation rules above and return the tokens."""

    text = unicodedata.normalize("NFKC", text).lower()
    text = _THOUSANDS.sub("", text)
    text = text.replace("%", " percent ")
    return [token for token in _TOKEN.findall(text) if token not in ARTICLES]


def normalize_answer(text: str) -> str:
    return " ".join(tokenize(text))


def exact_match(answer: str, expected: str) -> bool:
    return normalize_answer(answer) == normalize_answer(expected)


def token_f1(answer: str, expected: str) -> float:
    answer_tokens = tokenize(answer)
    expected_tokens = tokenize(expected)
    if not answer_tokens or not expected_tokens:
        return float(answer_tokens == expected_tokens)
    common = Counter(answer_tokens) & Counter(expected_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(answer_tokens)
    recall = overlap / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def _contains_run(tokens: Sequence[str], run: Sequence[str]) -> bool:
    if not run:
        return False
    width = len(run)
    return any(list(tokens[index : index + width]) == list(run) for index in range(len(tokens) - width + 1))


def contains_phrase(answer: str, phrase: str) -> bool:
    """True if the phrase's tokens appear contiguously in the answer's tokens."""

    return _contains_run(tokenize(answer), tokenize(phrase))


def key_facts_found(answer: str, key_facts: Iterable[Sequence[str]]) -> list[bool]:
    tokens = tokenize(answer)
    return [
        any(_contains_run(tokens, tokenize(alternative)) for alternative in alternatives)
        for alternatives in key_facts
    ]


def is_abstention(answer: str) -> bool:
    return any(contains_phrase(answer, phrase) for phrase in ABSTENTION_PHRASES)


def citation_markers(answer: str) -> list[str]:
    """Citation-like text in the answer (page numbers, [1], "Sources:" and so on)."""

    return [match.group(0) for pattern in _CITATION_PATTERNS for match in pattern.finditer(answer)]


@dataclass(frozen=True)
class SourceCheck:
    """Checks on the sources returned with an answer (the retrieved chunks)."""

    source_count: int
    all_from_document: bool
    supporting_source_present: bool | None
    evidence_coverage: float | None
    source_pages: list[int]
    expected_pages: list[int]
    citation_markers: list[str] = field(default_factory=list)
    missing_evidence_ids: list[str] = field(default_factory=list)

    @property
    def all_evidence_present(self) -> bool | None:
        """True if the sources contain every evidence item; None when there is no evidence."""

        if self.evidence_coverage is None:
            return None
        return self.evidence_coverage == 1.0

    @property
    def passed(self) -> bool:
        """Answerable questions need every evidence item in the sources, not just one."""

        return (
            self.all_from_document
            and self.all_evidence_present is not False
            and not self.citation_markers
        )


def check_sources(
    *,
    answer: str,
    source_document_ids: Sequence[str],
    source_pages: Sequence[int],
    source_evidence: Sequence[set[str]],
    document_id: str,
    evidence_ids: Sequence[str],
    expected_pages: Sequence[int],
) -> SourceCheck:
    """Validate the answer's sources against the case's document and evidence."""

    found = set().union(*source_evidence) if source_evidence else set()
    wanted = set(evidence_ids)
    return SourceCheck(
        source_count=len(source_document_ids),
        all_from_document=all(source_id == document_id for source_id in source_document_ids),
        supporting_source_present=(bool(found & wanted) if wanted else None),
        evidence_coverage=(len(found & wanted) / len(wanted) if wanted else None),
        source_pages=sorted(set(source_pages)),
        expected_pages=sorted(set(expected_pages)),
        citation_markers=citation_markers(answer),
        missing_evidence_ids=[evidence_id for evidence_id in evidence_ids if evidence_id not in found],
    )


@dataclass(frozen=True)
class AnswerCheck:
    """Deterministic proxy results for one generated answer."""

    exact_match: bool
    token_f1: float
    key_facts_found: list[bool]
    abstained: bool
    sources: SourceCheck
    answerable: bool

    @property
    def key_fact_recall(self) -> float | None:
        if not self.key_facts_found:
            return None
        return sum(self.key_facts_found) / len(self.key_facts_found)

    @property
    def abstention_correct(self) -> bool:
        """Unanswerable: must abstain. Answerable: must not abstain."""

        return self.abstained != self.answerable

    @property
    def passed(self) -> bool:
        """Answerable: every key fact present and no abstention. Unanswerable: abstained.

        Both also require the source checks to pass.
        """

        if self.answerable:
            content_ok = all(self.key_facts_found) and not self.abstained
        else:
            content_ok = self.abstained
        return content_ok and self.sources.passed


def check_answer(
    *,
    answer: str,
    expected_answer: str,
    key_facts: Sequence[Sequence[str]],
    answerable: bool,
    sources: SourceCheck,
) -> AnswerCheck:
    return AnswerCheck(
        exact_match=exact_match(answer, expected_answer),
        token_f1=token_f1(answer, expected_answer),
        key_facts_found=key_facts_found(answer, key_facts),
        abstained=is_abstention(answer),
        sources=sources,
        answerable=answerable,
    )
