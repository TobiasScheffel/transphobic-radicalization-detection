"""Keyword (lexicon) scoring.

A lexicon model scores a text by counting whole-word matches of lexicon terms in
its normalized form. It needs no training, so it is a transparent reference
point: anything a learned model adds on top is what the lexicon cannot capture
(context, counter-speech, quoting, coded language).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from hate_detection.dedup import normalize_text


def load_terms(path: str | Path) -> list[str]:
    """Read one term per line; blank lines and ``#`` comments are ignored."""
    terms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            terms.append(line)
    return terms


def load_hurtlex(path: str | Path, levels: Iterable[str] = ("conservative",)) -> list[str]:
    """Lemmas from a HurtLex TSV file, filtered by level (``conservative`` / ``inclusive``)."""
    levels = set(levels)
    with Path(path).open(encoding="utf-8") as fh:
        rows = csv.DictReader(fh, delimiter="\t")
        return sorted({row["lemma"] for row in rows if row["level"] in levels})


class LexiconScorer:
    """Count whole-word matches of normalized lexicon terms."""

    def __init__(self, terms: Iterable[str]) -> None:
        normalized = {normalize_text(t) for t in terms}
        self.terms = sorted((t for t in normalized if t), key=len, reverse=True)
        if not self.terms:
            raise ValueError("Lexicon is empty after normalization.")
        alternation = "|".join(re.escape(t) for t in self.terms)
        self._pattern = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)")

    def count(self, text: str) -> int:
        return len(self._pattern.findall(normalize_text(text)))

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self.count(t) for t in texts], dtype=float)
