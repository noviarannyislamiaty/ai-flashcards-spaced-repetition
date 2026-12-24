"""Deterministic, offline flashcard generator (no API key required)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .dedup import DedupReport, deduplicate
from .difficulty import tag_difficulty
from .keyterms import KeyTermModel
from .models import Card, CardType
from .text import Sentence, segment_notes, tokenize

_DEF_RE = re.compile(
    r"^(?P<term>[A-Za-z][\w\-' ]{1,60}?)\s+(?P<verb>is defined as|refers to|means|is|are)\s+(?P<defn>.+?)[.!]?$"
)
_CALLED_RE = re.compile(r"^(?P<defn>.+?)\s+(?:is|are)\s+called\s+(?P<term>[A-Za-z][\w\- ]{1,40}?)[.!]?$")

_BAD_TERM_START = {"it", "this", "that", "these", "those", "they", "there", "here", "what", "which", "who",
                   "almost", "to", "when", "if", "how", "why", "so", "each", "every", "all", "some"}
_BAD_DEF_START = {"in", "on", "at", "not", "very", "when", "often", "usually", "mainly", "also", "too",
                  "always", "never", "by", "to", "from", "with", "made", "used", "found", "important"}
_ARTICLES = {"a", "an", "the"}


@dataclass
class Definition:
    term: str          # display form without leading article, e.g. "proper fraction"
    article: str       # "a", "an", "the" or ""
    plural: bool
    definition: str
    sentence: Sentence


def _lower_first(word: str) -> str:
    if len(word) > 1 and word[1:].islower():
        return word[0].lower() + word[1:]
    return word


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def parse_definition(sentence: Sentence) -> Definition | None:
    """Detect "X is/are/means/refers to ..." and "... is called X" definitions."""
    text = sentence.text.strip()
    m = _CALLED_RE.match(text)
    if m:
        term = m.group("term").strip()
        defn = m.group("defn").strip()
        if 1 <= len(term.split()) <= 4 and len(tokenize(defn)) >= 3:
            words = defn.split()
            words[0] = _lower_first(words[0])
            return Definition(term=term, article="", plural=False, definition=" ".join(words), sentence=sentence)
    m = _DEF_RE.match(text)
    if not m:
        return None
    term, verb, defn = m.group("term").strip(), m.group("verb"), m.group("defn").strip()
    words = term.split()
    if not 1 <= len(words) <= 6 or words[0].lower() in _BAD_TERM_START:
        return None
    if "," in term or len(tokenize(defn)) < 3:
        return None
    if defn.split()[0].lower() in _BAD_DEF_START:
        return None
    article = ""
    if words[0].lower() in _ARTICLES:
        article = words[0].lower()
        words = words[1:]
        if not words:
            return None
    else:
        words[0] = _lower_first(words[0])
    return Definition(term=" ".join(words), article=article, plural=(verb == "are"), definition=defn,
                      sentence=sentence)


def _mask_term(text: str, term: str) -> str:
    pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
    return pattern.sub("___", text)


def make_cloze(sentence: str, term: str) -> str | None:
    """Replace the first whole-word occurrence of `term` with an Anki cloze deletion."""
    pattern = re.compile(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", re.IGNORECASE)
    m = pattern.search(sentence)
    if not m:
        return None
    return sentence[: m.start()] + "{{c1::" + m.group(0) + "}}" + sentence[m.end():]


class OfflineGenerator:
    """Rule-based generator: definitions -> Q/A + concept cards; TF-IDF key terms -> cloze cards."""

    def __init__(self, min_cloze_words: int = 7, dedup_threshold: float = 0.8):
        self.min_cloze_words = min_cloze_words
        self.dedup_threshold = dedup_threshold
        self.last_report: DedupReport | None = None
        self.glossary: list[str] = []
        self.keyterms: KeyTermModel | None = None

    def generate(self, notes: dict[str, str] | str, deduplicate_cards: bool = True) -> list[Card]:
        if isinstance(notes, str):
            notes = {"notes": notes}
        tagged: list[tuple[str, Sentence]] = []
        for name, text in notes.items():
            for s in segment_notes(text):
                tagged.append((name, s))
        if not tagged:
            self.last_report = DedupReport([], [])
            return []
        self.keyterms = KeyTermModel().fit([s.text for _, s in tagged])
        definitions = [parse_definition(s) for _, s in tagged]
        # glossary of all defined terms, longest first, so clozes prefer real concepts
        self.glossary = sorted({d.term.lower() for d in definitions if d}, key=lambda t: (-len(t), t))
        cards: list[Card] = []
        for idx, (name, sent) in enumerate(tagged):
            tags = list(dict.fromkeys([_slug(name)] + ([_slug(sent.topic)] if sent.topic else [])))
            d = definitions[idx]
            if d:
                cards.extend(self._definition_cards(d, tags))
            cloze = self._cloze_card(idx, sent, d, tags)
            if cloze:
                cards.append(cloze)
        for c in cards:
            tag_difficulty(c, self.keyterms.rarity(c.key_term))
        if deduplicate_cards:
            self.last_report = deduplicate(cards, self.dedup_threshold)
            return self.last_report.kept
        self.last_report = DedupReport(cards, [])
        return cards

    def _definition_cards(self, d: Definition, tags: list[str]) -> list[Card]:
        verb = "are" if d.plural else "is"
        subject = f"{d.article} {d.term}".strip()
        qa = Card(CardType.QA, front=f"What {verb} {subject}?", back=_capitalize(d.definition.rstrip(".")) + ".",
                  topic=d.sentence.topic, source_sentence=d.sentence.text, key_term=d.term, tags=list(tags))
        masked = _mask_term(d.definition.rstrip("."), d.term)
        concept = Card(CardType.CONCEPT, front=f"Which term matches this description: {masked}?",
                       back=d.term, topic=d.sentence.topic, source_sentence=d.sentence.text,
                       key_term=d.term, tags=list(tags))
        return [qa, concept]

    def _cloze_card(self, idx: int, sent: Sentence, d: Definition | None, tags: list[str]) -> Card | None:
        n_words = len(tokenize(sent.text))
        if n_words < self.min_cloze_words:
            return None
        candidates: list[str] = []
        if d:
            candidates.append(d.term)
        lowered = sent.text.lower()
        candidates += [g for g in self.glossary if re.search(r"(?<![\w-])" + re.escape(g) + r"(?![\w-])", lowered)]
        candidates += [t for t, _ in self.keyterms.terms_for(idx, top_k=8)]
        for term in candidates:
            if len(tokenize(term)) * 2 > n_words:
                continue
            text = make_cloze(sent.text, term)
            if text:
                answer = text.split("{{c1::", 1)[1].split("}}", 1)[0]
                return Card(CardType.CLOZE, front=text, back=answer, topic=sent.topic,
                            source_sentence=sent.text, key_term=term, tags=list(tags))
        return None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "general"


def generate_deck(notes: dict[str, str] | str, **kwargs) -> list[Card]:
    return OfflineGenerator(**kwargs).generate(notes)
