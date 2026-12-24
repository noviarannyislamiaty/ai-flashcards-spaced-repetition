"""Core data model for flashcards."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum


class CardType(str, Enum):
    QA = "qa"              # question -> answer
    CLOZE = "cloze"        # sentence with {{c1::...}} deletion
    CONCEPT = "concept"    # definition -> term (reverse direction)


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class Card:
    card_type: CardType
    front: str
    back: str
    topic: str = ""
    source_sentence: str = ""
    key_term: str = ""
    difficulty: Difficulty = Difficulty.MEDIUM
    difficulty_score: float = 0.5
    tags: list[str] = field(default_factory=list)
    origin: str = "offline"  # "offline" or "llm"

    @property
    def card_id(self) -> str:
        raw = f"{self.card_type.value}|{self.front.strip().lower()}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["card_type"] = self.card_type.value
        d["difficulty"] = self.difficulty.value
        d["card_id"] = self.card_id
        return d
