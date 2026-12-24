import pytest

from flashcards.generator import OfflineGenerator, generate_deck, make_cloze, parse_definition
from flashcards.models import CardType
from flashcards.text import Sentence


def S(t):
    return Sentence(t, "topic")


@pytest.mark.parametrize("text,term,article,plural", [
    ("Evaporation is the change of liquid water into water vapour.", "evaporation", "", False),
    ("The numerator is the top number of a fraction.", "numerator", "the", False),
    ("Stomata are tiny pores on the leaf surface.", "stomata", "", True),
    ("An aquifer is a layer of rock that holds groundwater.", "aquifer", "an", False),
    ("The Calvin cycle is the set of reactions in the stroma.", "Calvin cycle", "the", False),
    ("Density refers to the mass of a substance per unit volume.", "density", "", False),
])
def test_parse_definition_positive(text, term, article, plural):
    d = parse_definition(S(text))
    assert d is not None
    assert (d.term, d.article, d.plural) == (term, article, plural)


def test_parse_called_pattern():
    d = parse_definition(S("The process by which water soaks into the soil is called infiltration."))
    assert d.term == "infiltration"
    assert d.definition.startswith("the process by which water soaks")


@pytest.mark.parametrize("text", [
    "It is important to water plants every day.",
    "A fraction is in simplest form when the numerator and denominator share no factor.",
    "This is a test.",
    "Rain falls from clouds.",
    "Water is wet.",  # definition too short
])
def test_parse_definition_negative(text):
    assert parse_definition(S(text)) is None


def test_make_cloze_whole_word_and_case_preserved():
    assert make_cloze("Photosynthesis needs light.", "photosynthesis") == "{{c1::Photosynthesis}} needs light."
    assert make_cloze("Evaporation needs heat.", "ration") is None


def test_make_cloze_only_first_occurrence():
    out = make_cloze("Water moves water.", "water")
    assert out.count("{{c1::") == 1 and out.startswith("{{c1::Water}}")


def test_definition_yields_qa_concept_and_cloze(generator):
    cards = generator.generate("Condensation is the process in which water vapour cools into droplets.")
    types = sorted(c.card_type.value for c in cards)
    assert types == ["cloze", "concept", "qa"]
    qa = next(c for c in cards if c.card_type == CardType.QA)
    assert qa.front == "What is condensation?"
    assert qa.back.startswith("The process in which")


def test_concept_card_masks_term_in_description(generator):
    cards = generator.generate("A proper fraction is a fraction whose numerator is smaller than its "
                               "denominator. A proper fraction looks like 3/4 in proper fraction notation.")
    concept = next(c for c in cards if c.card_type == CardType.CONCEPT)
    assert "proper fraction" not in concept.front.lower()
    assert concept.back == "proper fraction"


def test_plural_question(generator):
    cards = generator.generate("Equivalent fractions are fractions that name the same amount.")
    assert any(c.front == "What are equivalent fractions?" for c in cards)


def test_cloze_skips_short_sentences(generator):
    assert generator.generate("Rain falls down.") == []


def test_cloze_answers_are_not_verbs(sample_notes, generator):
    cards = generator.generate(sample_notes)
    bad = {"keeps", "provides", "store", "share", "called", "almost", "every"}
    for c in cards:
        if c.card_type == CardType.CLOZE:
            assert not set(c.back.lower().split()) & bad, c.front


def test_cloze_back_matches_hidden_text(sample_notes, generator):
    for c in generator.generate(sample_notes):
        if c.card_type == CardType.CLOZE:
            hidden = c.front.split("{{c1::")[1].split("}}")[0]
            assert hidden == c.back
            assert c.front.count("{{c1::") == 1


def test_sample_deck_shape(sample_notes, generator):
    cards = generator.generate(sample_notes)
    assert len(cards) >= 60
    types = {c.card_type for c in cards}
    assert types == {CardType.QA, CardType.CLOZE, CardType.CONCEPT}
    assert len({c.card_id for c in cards}) == len(cards)


def test_tags_include_note_and_topic(generator):
    cards = generator.generate({"Water Cycle": "# Main processes\nTranspiration is the release of water "
                                               "vapour from the leaves of plants."})
    assert all(c.tags[:2] == ["water_cycle", "main_processes"] for c in cards)


def test_deterministic_output(sample_notes):
    a = [c.to_dict() for c in generate_deck(sample_notes)]
    b = [c.to_dict() for c in generate_deck(sample_notes)]
    assert a == b


def test_empty_notes_return_empty(generator):
    assert generator.generate("   ") == []
    assert generator.last_report.n_removed == 0


def test_glossary_term_preferred_for_cloze(generator):
    notes = ("Photosynthesis is the process plants use to make glucose from light. "
             "Almost every food chain on Earth depends on photosynthesis in green leaves.")
    cards = generator.generate(notes)
    second = [c for c in cards if c.card_type == CardType.CLOZE and c.front.startswith("Almost")]
    assert second and second[0].back == "photosynthesis"


def test_tags_have_no_duplicates(generator):
    cards = generator.generate({"Fractions basics": "# Fractions basics\nA fraction is a number that "
                                                    "represents a part of a whole."})
    assert all(c.tags == ["fractions_basics"] for c in cards)
