"""Optional Claude adapter for flashcard generation.

Only used when ANTHROPIC_API_KEY is set and the `anthropic` package is installed. Every response is
validated against a JSON schema (structured outputs on the request side, Pydantic on our side) before it
becomes a Card. Tests run against a mock client only; no network calls are made in this repository's tests.
"""
from __future__ import annotations

import json
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .dedup import deduplicate
from .difficulty import difficulty_score
from .models import Card, CardType, Difficulty

DEFAULT_MODEL = "claude-opus-5-5"

CARD_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["qa", "cloze", "concept"]},
                    "front": {"type": "string"},
                    "back": {"type": "string"},
                    "key_term": {"type": "string"},
                    "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
                },
                "required": ["type", "front", "back", "key_term", "difficulty"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cards"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You write study flashcards for school students from their own notes. Use only facts stated in the "
    "notes. Produce three kinds of cards: 'qa' (a direct question and a short answer), 'cloze' (one sentence "
    "from the notes with exactly one key term wrapped as {{c1::term}}; put the hidden term in 'back'), and "
    "'concept' (a definition on the front, the term on the back). Keep answers under 40 words, avoid "
    "duplicates, and rate each card easy, medium or hard for a 10-14 year old."
)


class LLMOutputError(ValueError):
    """Raised when the model's output is missing, refused or fails schema validation."""


class LLMCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["qa", "cloze", "concept"]
    front: str = Field(min_length=3, max_length=500)
    back: str = Field(min_length=1, max_length=300)
    key_term: str = Field(min_length=1, max_length=80)
    difficulty: Literal["easy", "medium", "hard"]

    @field_validator("front", "back", "key_term")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @model_validator(mode="after")
    def _cloze_shape(self) -> "LLMCard":
        if self.type == "cloze":
            if self.front.count("{{c1::") != 1 or "}}" not in self.front:
                raise ValueError("cloze front must contain exactly one {{c1::...}} deletion")
            hidden = self.front.split("{{c1::", 1)[1].split("}}", 1)[0]
            if hidden.strip().lower() != self.back.strip().lower():
                raise ValueError("cloze back must equal the hidden term")
        return self


class LLMDeck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cards: list[LLMCard] = Field(min_length=1, max_length=200)


def parse_llm_output(text: str) -> LLMDeck:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"model output is not valid JSON: {exc}") from exc
    try:
        return LLMDeck.model_validate(data)
    except ValidationError as exc:
        raise LLMOutputError(f"model output failed schema validation: {exc.error_count()} error(s)") from exc


def _default_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    try:
        import anthropic  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("install the 'anthropic' package to use the Claude adapter") from exc
    return anthropic.Anthropic()


class ClaudeFlashcardGenerator:
    """Generates cards with Claude; `client` can be any object exposing `.beta.messages.create(**kwargs)`."""

    def __init__(self, client=None, model: str = DEFAULT_MODEL, max_attempts: int = 2, effort: str = "medium"):
        self._client = client
        self.model = model
        self.max_attempts = max_attempts
        self.effort = effort
        self.calls = 0

    @property
    def client(self):
        if self._client is None:
            self._client = _default_client()
        return self._client

    def build_request(self, notes: str) -> dict:
        return {
            "model": self.model,
            "max_tokens": 16000,
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
            "system": SYSTEM_PROMPT,
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": CARD_JSON_SCHEMA},
            },
            "messages": [{"role": "user", "content": f"<notes>\n{notes}\n</notes>\nCreate flashcards."}],
        }

    def _call(self, notes: str) -> LLMDeck:
        self.calls += 1
        response = self.client.beta.messages.create(**self.build_request(notes))
        if getattr(response, "stop_reason", None) == "refusal":
            raise LLMOutputError("model declined the request")
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise LLMOutputError("model output was truncated (max_tokens)")
        texts = [b.text for b in getattr(response, "content", []) if getattr(b, "type", None) == "text"]
        if not texts:
            raise LLMOutputError("model returned no text block")
        return parse_llm_output(texts[0])

    def generate(self, notes: str, topic: str = "") -> list[Card]:
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                deck = self._call(notes)
                break
            except LLMOutputError as exc:
                last_error = exc
        else:
            raise LLMOutputError(f"no valid output after {self.max_attempts} attempt(s): {last_error}")
        cards = []
        for item in deck.cards:
            card = Card(CardType(item.type), front=item.front, back=item.back, topic=topic, key_term=item.key_term,
                        difficulty=Difficulty(item.difficulty), tags=["llm"] + ([topic] if topic else []),
                        origin="llm", source_sentence="")
            card.difficulty_score = difficulty_score(card, rarity=0.5)
            cards.append(card)
        return deduplicate(cards).kept


def llm_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401  # type: ignore
    except ImportError:
        return False
    return True
