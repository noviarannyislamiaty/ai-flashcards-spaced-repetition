"""Key-term extraction with TF-IDF over sentences (each sentence = one document)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import STOPWORDS

# Common verbs/adverbs that make poor cloze answers (rule-based, no POS tagger needed).
VERBISH = frozenset(
    """add adds absorb absorbs called combine combines depend depends divide divides drive drives fall falls
    fix fixes flow flows form forms happen happens hold holds keep keeps let lets made name names produce
    produces provide provides reflect reflects release releases released share shares simplify soak soaks store
    stores take takes tell tells turn turns cool cools use uses using almost every whole mainly place""".split()
)


class KeyTermModel:
    """Fits TF-IDF (unigrams + bigrams) over a sentence corpus and scores terms per sentence."""

    def __init__(self, ngram_range=(1, 2), min_term_len: int = 3):
        self.min_term_len = min_term_len
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            stop_words=sorted(STOPWORDS),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b",
            lowercase=True,
            sublinear_tf=True,
        )
        self._matrix = None
        self._vocab: np.ndarray | None = None
        self._idf: dict[str, float] = {}

    def fit(self, sentences: list[str]) -> "KeyTermModel":
        if not sentences:
            raise ValueError("cannot fit key-term model on an empty corpus")
        self._matrix = self.vectorizer.fit_transform(sentences)
        self._vocab = self.vectorizer.get_feature_names_out()
        self._idf = dict(zip(self._vocab, self.vectorizer.idf_))
        self._df = dict(zip(self._vocab, np.asarray((self._matrix > 0).sum(axis=0)).ravel().tolist()))
        self._sentences = list(sentences)
        return self

    @property
    def idf_range(self) -> tuple[float, float]:
        vals = list(self._idf.values())
        return (min(vals), max(vals))

    def rarity(self, term: str) -> float:
        """IDF of a term normalised to [0, 1] (1 = rarest in corpus). Unknown terms -> 1."""
        term = term.lower()
        lo, hi = self.idf_range
        if term in self._idf:
            idf = self._idf[term]
        else:
            parts = [self._idf.get(w) for w in term.split() if w in self._idf]
            if not parts:
                return 1.0
            idf = float(np.mean(parts))
        return 0.0 if hi == lo else float((idf - lo) / (hi - lo))

    @staticmethod
    def is_good_term(term: str) -> bool:
        words = term.lower().split()
        return not any(w in VERBISH or w in STOPWORDS or w.endswith("ly") for w in words)

    def doc_freq(self, term: str) -> int:
        return int(self._df.get(term.lower(), 0))

    def terms_for(self, index: int, top_k: int = 5) -> list[tuple[str, float]]:
        """Top-k (term, score) for the sentence at `index`; bigrams get a small bonus."""
        row = self._matrix[index]
        pairs = []
        for col, val in zip(row.indices, row.data):
            term = self._vocab[col]
            if len(term) < self.min_term_len or not self.is_good_term(term):
                continue
            bonus = 1.15 if " " in term else 1.0
            pairs.append((term, float(val) * bonus))
        pairs.sort(key=lambda p: (-p[1], p[0]))
        return pairs[:top_k]

    def global_top_terms(self, k: int = 15) -> list[tuple[str, float]]:
        scores = np.asarray(self._matrix.sum(axis=0)).ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [(str(self._vocab[i]), float(scores[i])) for i in order]
