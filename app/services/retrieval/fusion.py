"""Reciprocal Rank Fusion (RRF), as a pure function.

Each item's fused score is the weighted sum, over the rankings it appears in,
of ``1 / (k + rank)``, with ranks starting at 1:

    score(item) = sum over rankings i containing item of weight_i / (k + rank_i(item))

Items are ordered by fused score, highest first; scores equal to 12 decimal
places count as ties. Ties are broken deterministically, in this order:

1. rank in the first ranking (items missing from it come after those present);
2. rank in each following ranking, in order;
3. order of first appearance across the rankings.

The first ranking is the primary one. Hybrid retrieval passes the semantic
ranking first, so ties resolve in favour of the semantic order, and with a
single ranking the output order equals the input order.

Only ranks are used; raw scores from different retrievers are never compared.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
import math


DEFAULT_RRF_K = 60
# Scores are compared after rounding, so floating-point noise from summing in a
# different order cannot override the deterministic tie-break.
_SCORE_DECIMALS = 12


@dataclass(frozen=True)
class FusedItem:
    """One fused result: the item, its fused score and its 1-based rank in each input ranking."""

    item: Hashable
    score: float
    ranks: tuple[int | None, ...]


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]],
    *,
    k: float = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
) -> list[FusedItem]:
    """Fuse ranked lists of items (best first) into one ranking.

    Args:
        rankings: One or more rankings. The first is primary for tie-breaking.
            An empty ranking is allowed and contributes nothing.
        k: The RRF constant; must be a finite number greater than 0.
        weights: Optional non-negative weight per ranking (default 1.0 each);
            at least one must be positive.

    Raises:
        ValueError: For invalid ``k`` or ``weights``, no rankings, a ranking
            that is a string, or an item repeated within one ranking.
    """

    if not _is_number(k) or k <= 0:
        raise ValueError("k must be a finite number greater than 0")
    if isinstance(rankings, (str, bytes)) or len(rankings) == 0:
        raise ValueError("at least one ranking is required")
    for ranking in rankings:
        if isinstance(ranking, (str, bytes)):
            raise ValueError("each ranking must be a sequence of items, not a string")

    if weights is None:
        weights = [1.0] * len(rankings)
    elif len(weights) != len(rankings):
        raise ValueError("weights must have one value per ranking")
    if any(not _is_number(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite and non-negative")
    if not any(weight > 0 for weight in weights):
        raise ValueError("at least one weight must be positive")

    rank_maps: list[dict[Hashable, int]] = []
    first_seen: dict[Hashable, int] = {}
    for ranking in rankings:
        ranks: dict[Hashable, int] = {}
        for position, item in enumerate(ranking, start=1):
            if item in ranks:
                raise ValueError(f"item {item!r} appears more than once in a ranking")
            ranks[item] = position
            first_seen.setdefault(item, len(first_seen))
        rank_maps.append(ranks)

    fused = [
        FusedItem(
            item=item,
            score=sum(
                weight / (k + ranks[item]) for ranks, weight in zip(rank_maps, weights) if item in ranks
            ),
            ranks=tuple(ranks.get(item) for ranks in rank_maps),
        )
        for item in first_seen
    ]
    fused.sort(
        key=lambda result: (
            -round(result.score, _SCORE_DECIMALS),
            tuple(math.inf if rank is None else rank for rank in result.ranks),
            first_seen[result.item],
        )
    )
    return fused
