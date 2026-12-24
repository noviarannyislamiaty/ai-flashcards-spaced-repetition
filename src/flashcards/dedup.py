"""Deduplication: exact (normalised) and near-duplicate (token Jaccard) removal."""
from __future__ import annotations

from dataclasses import dataclass

from .models import Card
from .text import STOPWORDS, normalize, tokenize


@dataclass
class DedupReport:
    kept: list[Card]
    removed: list[tuple[Card, str, str]]  # (card, reason, id of the card it duplicates)

    @property
    def n_removed(self) -> int:
        return len(self.removed)


def _content_tokens(card: Card) -> set[str]:
    text = card.front.replace("{{c1::", " ").replace("}}", " ") + " " + card.back
    return {t for t in tokenize(text) if t not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def deduplicate(cards: list[Card], threshold: float = 0.8) -> DedupReport:
    """Keep the first occurrence; drop exact normalised duplicates and near-duplicates of the same type."""
    kept: list[Card] = []
    kept_tokens: list[set[str]] = []
    seen_exact: dict[tuple[str, str], str] = {}
    removed: list[tuple[Card, str, str]] = []
    for card in cards:
        key = (card.card_type.value, normalize(card.front))
        if key in seen_exact:
            removed.append((card, "exact", seen_exact[key]))
            continue
        toks = _content_tokens(card)
        dup_of = None
        for other, otoks in zip(kept, kept_tokens):
            if other.card_type == card.card_type and jaccard(toks, otoks) >= threshold:
                dup_of = other.card_id
                break
        if dup_of:
            removed.append((card, "near", dup_of))
            continue
        seen_exact[key] = card.card_id
        kept.append(card)
        kept_tokens.append(toks)
    return DedupReport(kept=kept, removed=removed)
