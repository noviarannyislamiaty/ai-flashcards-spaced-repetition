"""Deterministic difficulty tagging for cards."""
from __future__ import annotations

import re

from .models import Card, CardType, Difficulty
from .text import tokenize

EASY_MAX = 0.50
MEDIUM_MAX = 0.62


def difficulty_score(card: Card, rarity: float) -> float:
    """Heuristic in [0, 1]: longer answers, longer contexts, rarer terms and numbers are harder."""
    answer_words = len(tokenize(card.back if card.card_type != CardType.CLOZE else card.key_term))
    context_words = len(tokenize(card.source_sentence or card.front))
    has_number = 1.0 if re.search(r"\d", card.front + card.back) else 0.0
    if card.card_type == CardType.CLOZE:
        answer_part = min(answer_words / 3.0, 1.0) * 0.5
    elif card.card_type == CardType.CONCEPT:
        answer_part = min(answer_words / 3.0, 1.0) * 0.6  # recalling a term from its meaning
    else:
        answer_part = min(answer_words / 20.0, 1.0)
    score = 0.35 * answer_part + 0.25 * min(context_words / 30.0, 1.0) + 0.30 * rarity + 0.10 * has_number
    return round(min(max(score, 0.0), 1.0), 4)


def bucket(score: float) -> Difficulty:
    if score < EASY_MAX:
        return Difficulty.EASY
    if score < MEDIUM_MAX:
        return Difficulty.MEDIUM
    return Difficulty.HARD


def tag_difficulty(card: Card, rarity: float) -> Card:
    card.difficulty_score = difficulty_score(card, rarity)
    card.difficulty = bucket(card.difficulty_score)
    return card
