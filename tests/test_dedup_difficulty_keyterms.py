import pytest

from flashcards.dedup import deduplicate, jaccard
from flashcards.difficulty import EASY_MAX, MEDIUM_MAX, bucket, difficulty_score
from flashcards.keyterms import KeyTermModel
from flashcards.models import Card, CardType, Difficulty


def card(front, back="x", t=CardType.QA):
    return Card(t, front, back)


def test_jaccard_bounds():
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard(set(), set()) == 1.0


def test_exact_duplicates_removed_case_and_punct_insensitive():
    rep = deduplicate([card("What is a cell?"), card("what is a CELL")])
    assert len(rep.kept) == 1 and rep.removed[0][1] == "exact"


def test_near_duplicates_removed():
    a = card("What are stomata?", "Tiny pores on the leaf surface that let carbon dioxide in and oxygen out.")
    b = card("What are the stomata?", "Tiny pores on the surface of the leaf that let carbon dioxide in and oxygen out")
    rep = deduplicate([a, b])
    assert len(rep.kept) == 1
    assert rep.removed[0][2] == a.card_id


def test_different_types_not_merged():
    rep = deduplicate([card("Cells divide by mitosis daily", t=CardType.QA),
                       card("Cells divide by mitosis daily", t=CardType.CLOZE)])
    assert len(rep.kept) == 2


def test_distinct_cards_kept():
    rep = deduplicate([card("What is evaporation?", "Liquid to gas"), card("What is runoff?", "Water over land")])
    assert rep.n_removed == 0


def test_threshold_controls_strictness():
    a = card("What is mass?", "amount of matter in an object")
    b = card("What is mass?!", "the amount of matter inside any object")
    assert deduplicate([a, b], threshold=0.99).n_removed == 1  # exact on front
    c = card("Define weight", "amount of matter in an object pulled by gravity")
    assert deduplicate([a, c], threshold=0.95).n_removed == 0
    assert deduplicate([a, c], threshold=0.3).n_removed == 1


@pytest.mark.parametrize("score,expected", [(0.0, Difficulty.EASY), (EASY_MAX - 1e-6, Difficulty.EASY),
                                            (EASY_MAX, Difficulty.MEDIUM), (MEDIUM_MAX, Difficulty.HARD),
                                            (1.0, Difficulty.HARD)])
def test_bucket_thresholds(score, expected):
    assert bucket(score) == expected


def test_difficulty_increases_with_rarity_and_length():
    short = Card(CardType.QA, "What is ice?", "Frozen water.", source_sentence="Ice is frozen water.")
    long = Card(CardType.QA, "What is an improper fraction?",
                "A fraction whose numerator is equal to or larger than its denominator, such as 7/4.",
                source_sentence="An improper fraction is a fraction whose numerator is equal to or larger than "
                                "its denominator, such as 7/4.")
    assert difficulty_score(long, 0.9) > difficulty_score(short, 0.9)
    assert difficulty_score(short, 0.9) > difficulty_score(short, 0.1)
    assert 0.0 <= difficulty_score(long, 1.0) <= 1.0


def test_sample_deck_difficulty_is_balanced(sample_notes, generator):
    cards = generator.generate(sample_notes)
    counts = {d: sum(c.difficulty == d for c in cards) for d in Difficulty}
    assert all(v >= len(cards) * 0.15 for v in counts.values()), counts


def test_keyterm_model_scores_and_rarity():
    m = KeyTermModel().fit(["Water evaporates from oceans.", "Water condenses in clouds.",
                            "Glaciers store fresh water."])
    assert m.rarity("glaciers") > m.rarity("water")
    assert m.rarity("unknownword") == 1.0
    terms = [t for t, _ in m.terms_for(2)]
    assert "glaciers" in terms
    assert m.doc_freq("water") == 3


def test_keyterm_filters_verbs():
    assert not KeyTermModel.is_good_term("algae keeps")
    assert not KeyTermModel.is_good_term("mainly")
    assert KeyTermModel.is_good_term("carbon dioxide")


def test_keyterm_empty_corpus_raises():
    with pytest.raises(ValueError):
        KeyTermModel().fit([])
