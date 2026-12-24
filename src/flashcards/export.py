"""Anki-compatible TSV export and a full CSV export with metadata."""
from __future__ import annotations

import csv
import io
from pathlib import Path

from .models import Card, CardType

ANKI_HEADER = "#separator:tab\n#html:false\n#tags column:{col}\n"


def _clean(field: str) -> str:
    return field.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def _tags(card: Card) -> str:
    tags = list(card.tags) + [f"difficulty::{card.difficulty.value}", f"type::{card.card_type.value}"]
    return " ".join(t.replace(" ", "_") for t in tags)


def to_anki_basic_tsv(cards: list[Card]) -> str:
    """Front<TAB>Back<TAB>Tags for Basic note type (Q/A and concept cards)."""
    lines = [ANKI_HEADER.format(col=3).rstrip("\n")]
    for c in cards:
        if c.card_type == CardType.CLOZE:
            continue
        lines.append("\t".join([_clean(c.front), _clean(c.back), _tags(c)]))
    return "\n".join(lines) + "\n"


def to_anki_cloze_tsv(cards: list[Card]) -> str:
    """Text<TAB>Back Extra<TAB>Tags for the Cloze note type."""
    lines = [ANKI_HEADER.format(col=3).rstrip("\n")]
    for c in cards:
        if c.card_type != CardType.CLOZE:
            continue
        lines.append("\t".join([_clean(c.front), _clean(c.topic), _tags(c)]))
    return "\n".join(lines) + "\n"


CSV_FIELDS = ["card_id", "card_type", "front", "back", "key_term", "topic", "difficulty", "difficulty_score",
              "tags", "origin", "source_sentence"]


def to_csv(cards: list[Card]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for c in cards:
        d = c.to_dict()
        d["tags"] = " ".join(c.tags)
        w.writerow({k: d[k] for k in CSV_FIELDS})
    return buf.getvalue()


def write_exports(cards: list[Card], out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "anki_basic": out / "anki_basic.tsv",
        "anki_cloze": out / "anki_cloze.tsv",
        "csv": out / "deck.csv",
    }
    paths["anki_basic"].write_text(to_anki_basic_tsv(cards), encoding="utf-8")
    paths["anki_cloze"].write_text(to_anki_cloze_tsv(cards), encoding="utf-8")
    paths["csv"].write_text(to_csv(cards), encoding="utf-8")
    return paths
