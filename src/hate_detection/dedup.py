"""Exact and near-duplicate detection.

Two texts are *exact duplicates* when their normalized forms are identical, and
*near-duplicates* when the cosine similarity of their character n-gram TF-IDF
vectors is at least a threshold. Duplicate pairs are merged into clusters with
union-find, so that A~B and B~C put A, B and C into one cluster. Splits later
treat each cluster as one group, which keeps copies of the same text from
appearing on both sides of a split.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_NON_WORD = re.compile(r"[^\w]+")


def normalize_text(text: str) -> str:
    """Lowercase, drop URLs and @mentions, and collapse punctuation and whitespace."""
    text = _URL.sub(" ", text.lower())
    text = _MENTION.sub(" ", text)
    return " ".join(_NON_WORD.sub(" ", text).split())


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def exact_duplicate_pairs(normalized: Sequence[str]) -> list[tuple[int, int]]:
    """Pairs (first occurrence, later occurrence) of identical normalized texts."""
    first_seen: dict[str, int] = {}
    pairs = []
    for i, text in enumerate(normalized):
        if text in first_seen:
            pairs.append((first_seen[text], i))
        else:
            first_seen[text] = i
    return pairs


def near_duplicate_pairs(
    normalized: Sequence[str],
    threshold: float,
    ngram_range: tuple[int, int] = (3, 5),
    chunk_size: int = 500,
) -> list[tuple[int, int, float]]:
    """Pairs (i, j, similarity) with i < j and cosine similarity >= ``threshold``."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1].")
    if len(normalized) < 2:
        return []
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(ngram_range))
    try:
        matrix = vectorizer.fit_transform(normalized)
    except ValueError:  # every text is empty
        return []

    pairs: list[tuple[int, int, float]] = []
    n = matrix.shape[0]
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        sims = (matrix[start:stop] @ matrix.T).toarray()
        rows, cols = np.nonzero(sims >= threshold)
        for r, c in zip(rows, cols, strict=True):
            i = start + int(r)
            if int(c) > i:
                pairs.append((i, int(c), float(sims[r, c])))
    return pairs


def cluster_ids(n: int, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    """Connected components of the duplicate graph, numbered 0..k-1 in order of first item."""
    uf = _UnionFind(n)
    for i, j in pairs:
        uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    mapping: dict[int, int] = {}
    return np.array([mapping.setdefault(r, len(mapping)) for r in roots], dtype=int)


def duplicate_clusters(
    texts: Sequence[str],
    threshold: float,
    ngram_range: tuple[int, int] = (3, 5),
) -> tuple[np.ndarray, dict[str, int]]:
    """Cluster ids that merge exact and near-duplicates, plus summary counts."""
    normalized = [normalize_text(t) for t in texts]
    exact = exact_duplicate_pairs(normalized)
    near = near_duplicate_pairs(normalized, threshold, ngram_range)
    ids = cluster_ids(len(texts), exact + [(i, j) for i, j, _ in near])
    sizes = np.bincount(ids)
    summary = {
        "n_items": len(texts),
        "n_empty_after_normalization": sum(1 for t in normalized if not t),
        "exact_duplicate_pairs": len(exact),
        "near_duplicate_pairs": len(near),
        "n_clusters": int(len(sizes)),
        "n_multi_item_clusters": int((sizes > 1).sum()),
        "n_items_in_multi_item_clusters": int(sizes[sizes > 1].sum()),
        "largest_cluster_size": int(sizes.max()) if len(sizes) else 0,
    }
    return ids, summary
