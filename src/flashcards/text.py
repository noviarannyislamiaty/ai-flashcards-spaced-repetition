"""Lightweight, dependency-free text utilities: Markdown cleanup, sentence segmentation."""
from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREVIATIONS = ["e.g.", "i.e.", "etc.", "vs.", "Dr.", "Mr.", "Mrs.", "Ms.", "approx.", "Fig.", "No."]
_PLACEHOLDER = "\u2063"  # invisible separator used to protect abbreviation dots

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from into onto over under is are was were be been
    being this that these those it its as such than then there their they them which who whom whose what when
    where why how all any each few more most other some no nor not only own same so too very can will just
    do does did doing have has had having also about between both during before after above below up down out
    off again further once here like let lets make makes many much one two three tiny small""".split()
)


@dataclass(frozen=True)
class Sentence:
    text: str
    topic: str


def clean_inline_markdown(line: str) -> str:
    line = re.sub(r"`([^`]*)`", r"\1", line)
    line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
    line = re.sub(r"__([^_]+)__", r"\1", line)
    line = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
    return line.strip()


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences, protecting abbreviations and decimals."""
    text = paragraph
    for abbr in _ABBREVIATIONS:
        text = text.replace(abbr, abbr.replace(".", _PLACEHOLDER))
    text = re.sub(r"(\d)\.(\d)", rf"\1{_PLACEHOLDER}\2", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    out = []
    for p in parts:
        p = p.replace(_PLACEHOLDER, ".").strip()
        if p:
            out.append(p)
    return out


def segment_notes(notes: str) -> list[Sentence]:
    """Turn Markdown/plain notes into sentences tagged with the nearest heading as topic."""
    topic = ""
    sentences: list[Sentence] = []
    buffer: list[str] = []

    def flush():
        if buffer:
            for s in split_sentences(" ".join(buffer)):
                sentences.append(Sentence(s, topic))
            buffer.clear()

    for raw in notes.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        if heading:
            flush()
            topic = clean_inline_markdown(heading.group(1))
            continue
        bullet = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)$", line)
        if bullet:
            flush()
            item = clean_inline_markdown(bullet.group(1))
            if item and item[-1] not in ".!?":
                item += "."
            buffer.append(item)
            flush()
            continue
        buffer.append(clean_inline_markdown(line))
    flush()
    return sentences


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


def normalize(text: str) -> str:
    return " ".join(tokenize(text))
