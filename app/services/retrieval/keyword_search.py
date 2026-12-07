"""Keyword tokenisation and BM25 scoring, as pure functions.

Nothing here depends on FastAPI, Qdrant, the embedding model or other
retrieval services. Callers supply chunk texts and receive scores.

Tokenisation rules (``tokenize``):

1. Unicode NFKC normalisation, then case folding (a Unicode-aware lower case),
   so full-width characters and letter case do not split terms.
2. Thousands separators between digit groups are removed: "1,500" -> "1500".
   A comma not followed by exactly three digits is a separator, so "2, 3" stays
   two numbers.
3. Numbers joined by "." or ":" are kept whole, which preserves IP addresses,
   versions, decimals and times: "192.168.50.1", "3.1", "2.4", "10:00".
4. Words are runs of Unicode letters and digits. Words joined by hyphens are
   kept as one identifier and their parts are also emitted, in order:
   "LG-400" -> "lg-400", "lg", "400".
5. Every other character, including "_", "/", "@" and trailing sentence
   punctuation, separates tokens.
6. Tokens in ``STOPWORDS`` (a small built-in English list) are dropped. A
   hyphenated identifier is kept even if one of its parts is a stopword; that
   part is dropped.

Tokens are returned in document order, so output is deterministic.

BM25 (``bm25_scores``) uses the Okapi formula with Lucene's always-positive
IDF, computed over the chunks passed in (normally one document's chunks):

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(d, q) = sum over unique query terms t of
                  idf(t) * tf(t, d) * (k1 + 1)
                  / (tf(t, d) + k1 * (1 - b + b * len(d) / avgdl))

where N is the number of chunks, df(t) the number of chunks containing t,
tf(t, d) the count of t in chunk d, len(d) its token count and avgdl the mean
token count. Repeated query terms count once.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re
import unicodedata


DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after all also am an and any are as at be been before being
    below between both but by can could did do does doing down during each few
    for from further had has have having he her here hers him his how i if in
    into is it its itself just me more most my no nor not of off on once only or
    other our ours out over own same she should so some such than that the their
    theirs them then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would
    you your yours s t
    """.split()
)

_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"\d+(?:[.:]\d+)+|[^\W_]+(?:-[^\W_]+)*")


def tokenize(text: str) -> list[str]:
    """Split text into normalised keyword tokens following the module rules."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _THOUSANDS_SEPARATOR.sub("", normalized)

    tokens: list[str] = []
    for match in _TOKEN.finditer(normalized):
        token = match.group(0)
        if "-" in token:
            tokens.append(token)
            tokens.extend(part for part in token.split("-") if part not in STOPWORDS)
        elif token not in STOPWORDS:
            tokens.append(token)
    return tokens


def _validate_parameters(k1: float, b: float) -> None:
    for name, value in (("k1", k1), ("b", b)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if k1 < 0:
        raise ValueError("k1 must be non-negative")
    if not 0 <= b <= 1:
        raise ValueError("b must be between 0 and 1")


def bm25_scores_from_tokens(
    query_tokens: Sequence[str],
    document_tokens: Sequence[Sequence[str]],
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> list[float]:
    """BM25 score of every tokenised document for the tokenised query, in input order."""

    _validate_parameters(k1, b)
    if isinstance(query_tokens, str) or any(isinstance(tokens, str) for tokens in document_tokens):
        raise TypeError("tokens must be sequences of strings, not strings")

    count = len(document_tokens)
    if count == 0:
        return []

    lengths = [len(tokens) for tokens in document_tokens]
    average_length = sum(lengths) / count
    query_terms = list(dict.fromkeys(query_tokens))
    if not query_terms or average_length == 0:
        return [0.0] * count

    frequencies = [Counter(tokens) for tokens in document_tokens]
    document_frequency = {
        term: sum(1 for frequency in frequencies if term in frequency) for term in query_terms
    }
    idf = {
        term: math.log(1 + (count - df + 0.5) / (df + 0.5))
        for term, df in document_frequency.items()
    }

    scores: list[float] = []
    for frequency, length in zip(frequencies, lengths):
        normalizer = k1 * (1 - b + b * length / average_length)
        score = 0.0
        for term in query_terms:
            tf = frequency.get(term, 0)
            if tf:
                score += idf[term] * tf * (k1 + 1) / (tf + normalizer)
        scores.append(score)
    return scores


def bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> list[float]:
    """Tokenise the query and documents with ``tokenize`` and return BM25 scores."""

    if isinstance(documents, str):
        raise TypeError("documents must be a sequence of strings, not a string")
    return bm25_scores_from_tokens(
        tokenize(query),
        [tokenize(document) for document in documents],
        k1=k1,
        b=b,
    )


def rank_by_score(scores: Sequence[float]) -> list[int]:
    """Indexes of documents with a positive score, best first.

    Ties keep input order (lower index first), so the ranking is deterministic.
    Documents scoring zero matched no query term and are left out.
    """

    return sorted((index for index, score in enumerate(scores) if score > 0), key=lambda index: (-scores[index], index))
