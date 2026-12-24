from flashcards.text import clean_inline_markdown, normalize, segment_notes, split_sentences, tokenize


def test_split_basic_sentences():
    assert split_sentences("Water evaporates. Clouds form! Does it rain?") == [
        "Water evaporates.", "Clouds form!", "Does it rain?"]


def test_split_protects_abbreviations_and_decimals():
    s = split_sentences("Some gases, e.g. oxygen, are released. The value is 3.5 units. Next one.")
    assert s == ["Some gases, e.g. oxygen, are released.", "The value is 3.5 units.", "Next one."]


def test_segment_tracks_headings_as_topics():
    notes = "# Cells\nA cell is the basic unit of life.\n\n## Parts\nThe nucleus is the control centre."
    sents = segment_notes(notes)
    assert [s.topic for s in sents] == ["Cells", "Parts"]
    assert sents[1].text == "The nucleus is the control centre."


def test_segment_bullets_get_terminal_punctuation():
    sents = segment_notes("- Ice is frozen water\n- Steam is water vapour.")
    assert [s.text for s in sents] == ["Ice is frozen water.", "Steam is water vapour."]


def test_inline_markdown_removed():
    assert clean_inline_markdown("**Mass** is `measured` in [kg](http://x)") == "Mass is measured in kg"


def test_multiline_paragraph_joined():
    sents = segment_notes("Rain falls from\nclouds onto the ground.")
    assert [s.text for s in sents] == ["Rain falls from clouds onto the ground."]


def test_tokenize_and_normalize():
    assert tokenize("Light-dependent reactions, ATP!") == ["light-dependent", "reactions", "atp"]
    assert normalize("  The  CAT, sat. ") == "the cat sat"


def test_empty_notes():
    assert segment_notes("") == []
