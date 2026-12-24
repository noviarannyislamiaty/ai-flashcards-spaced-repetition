import csv
import io

from flashcards.export import to_anki_basic_tsv, to_anki_cloze_tsv, to_csv, write_exports
from flashcards.models import Card, CardType, Difficulty


def deck():
    return [
        Card(CardType.QA, "What is runoff?", "Water that flows\tover land.", tags=["water_cycle"],
             difficulty=Difficulty.EASY),
        Card(CardType.CONCEPT, "Which term matches: water over land?", "runoff", tags=["water_cycle"]),
        Card(CardType.CLOZE, "{{c1::Runoff}} flows into rivers.", "Runoff", topic="Main processes",
             tags=["water_cycle"], difficulty=Difficulty.HARD),
    ]


def test_basic_tsv_headers_and_rows():
    out = to_anki_basic_tsv(deck()).splitlines()
    assert out[:3] == ["#separator:tab", "#html:false", "#tags column:3"]
    rows = [l.split("\t") for l in out[3:]]
    assert len(rows) == 2 and all(len(r) == 3 for r in rows)
    assert rows[0][1] == "Water that flows over land."  # tab sanitised
    assert "difficulty::easy" in rows[0][2] and "type::qa" in rows[0][2]


def test_cloze_tsv_only_cloze():
    out = to_anki_cloze_tsv(deck()).splitlines()
    rows = out[3:]
    assert len(rows) == 1
    text, extra, tags = rows[0].split("\t")
    assert text == "{{c1::Runoff}} flows into rivers."
    assert extra == "Main processes"
    assert "difficulty::hard" in tags


def test_csv_roundtrip():
    rows = list(csv.DictReader(io.StringIO(to_csv(deck()))))
    assert len(rows) == 3
    assert rows[2]["card_type"] == "cloze"
    assert rows[0]["card_id"] == deck()[0].card_id


def test_write_exports(tmp_path, sample_notes, generator):
    cards = generator.generate(sample_notes)
    paths = write_exports(cards, tmp_path / "out")
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
    basic = paths["anki_basic"].read_text().splitlines()[3:]
    cloze = paths["anki_cloze"].read_text().splitlines()[3:]
    assert len(basic) + len(cloze) == len(cards)
