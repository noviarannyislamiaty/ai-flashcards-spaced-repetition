import json
from types import SimpleNamespace

import pytest

from flashcards.llm import (CARD_JSON_SCHEMA, ClaudeFlashcardGenerator, LLMOutputError, llm_available,
                            parse_llm_output)
from flashcards.models import CardType

VALID = {"cards": [
    {"type": "qa", "front": "What is evaporation?", "back": "Liquid water turning into vapour.",
     "key_term": "evaporation", "difficulty": "easy"},
    {"type": "cloze", "front": "{{c1::Condensation}} forms clouds.", "back": "Condensation",
     "key_term": "condensation", "difficulty": "medium"},
    {"type": "concept", "front": "Water falling from clouds", "back": "precipitation",
     "key_term": "precipitation", "difficulty": "easy"},
    {"type": "qa", "front": "What is evaporation?", "back": "Liquid water turning into vapour.",
     "key_term": "evaporation", "difficulty": "easy"},
]}


class MockMessages:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, SimpleNamespace):
            return out
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=out)])


class MockClient:
    def __init__(self, outputs):
        self.beta = SimpleNamespace(messages=MockMessages(outputs))


def test_generate_with_mock_client_validates_and_dedups():
    client = MockClient([json.dumps(VALID)])
    cards = ClaudeFlashcardGenerator(client=client).generate("notes about water", topic="water_cycle")
    assert len(cards) == 3  # duplicate removed
    assert {c.card_type for c in cards} == {CardType.QA, CardType.CLOZE, CardType.CONCEPT}
    assert all(c.origin == "llm" and "llm" in c.tags for c in cards)


def test_request_shape():
    client = MockClient([json.dumps(VALID)])
    ClaudeFlashcardGenerator(client=client).generate("my notes")
    req = client.beta.messages.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"] == {"type": "json_schema", "schema": CARD_JSON_SCHEMA}
    assert "my notes" in req["messages"][0]["content"]
    assert req["fallbacks"] == "default"


def test_retry_after_invalid_json_then_success():
    client = MockClient(["not json", json.dumps(VALID)])
    gen = ClaudeFlashcardGenerator(client=client, max_attempts=2)
    assert len(gen.generate("n")) == 3
    assert gen.calls == 2


def test_gives_up_after_max_attempts():
    client = MockClient(["{}", "{}"])
    with pytest.raises(LLMOutputError):
        ClaudeFlashcardGenerator(client=client, max_attempts=2).generate("n")


def test_refusal_and_truncation_are_errors():
    refusal = SimpleNamespace(stop_reason="refusal", content=[])
    with pytest.raises(LLMOutputError):
        ClaudeFlashcardGenerator(client=MockClient([refusal]), max_attempts=1).generate("n")
    trunc = SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text="{")])
    with pytest.raises(LLMOutputError):
        ClaudeFlashcardGenerator(client=MockClient([trunc]), max_attempts=1).generate("n")


def test_no_text_block_is_error():
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking="")])
    with pytest.raises(LLMOutputError):
        ClaudeFlashcardGenerator(client=MockClient([resp]), max_attempts=1).generate("n")


@pytest.mark.parametrize("bad_card", [
    {"type": "mcq", "front": "Q?", "back": "A", "key_term": "k", "difficulty": "easy"},
    {"type": "qa", "front": "Q?", "back": "A", "key_term": "k", "difficulty": "trivial"},
    {"type": "qa", "front": "Q?", "back": "A", "key_term": "k", "difficulty": "easy", "extra": 1},
    {"type": "qa", "front": "   ", "back": "A", "key_term": "k", "difficulty": "easy"},
    {"type": "qa", "front": "What?", "back": "A", "difficulty": "easy"},
    {"type": "cloze", "front": "No deletion here", "back": "x", "key_term": "x", "difficulty": "easy"},
    {"type": "cloze", "front": "{{c1::Rain}} and {{c1::snow}}", "back": "Rain", "key_term": "r",
     "difficulty": "easy"},
    {"type": "cloze", "front": "{{c1::Rain}} falls", "back": "Snow", "key_term": "r", "difficulty": "easy"},
])
def test_schema_violations_rejected(bad_card):
    with pytest.raises(LLMOutputError):
        parse_llm_output(json.dumps({"cards": [bad_card]}))


def test_empty_deck_rejected():
    with pytest.raises(LLMOutputError):
        parse_llm_output('{"cards": []}')


def test_llm_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm_available() is False
    gen = ClaudeFlashcardGenerator()
    with pytest.raises(RuntimeError):
        _ = gen.client


def test_schema_is_strict():
    item = CARD_JSON_SCHEMA["properties"]["cards"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])
