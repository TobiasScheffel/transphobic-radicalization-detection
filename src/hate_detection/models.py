"""Baseline models with a shared interface: ``fit(df, y, sample_weight=None)`` and ``score(df)``.

``df`` is a DataFrame in the common schema (see :mod:`hate_detection.data`). Text
models read only the ``text`` column; the metadata model exists purely as a
reference for how much the label can be guessed without reading the text.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from hate_detection.dedup import normalize_text
from hate_detection.lexicon import LexiconScorer


def platform_balanced_weights(platform: Sequence, label: Sequence) -> np.ndarray:
    """Sample weights that give every (platform, label) cell the same total weight.

    Under these weights each platform has a 50% positive rate and all platforms
    weigh the same, so "which platform is this?" no longer helps predict the label
    in the training objective. Weights average to 1.
    """
    cells = pd.Series(list(zip(platform, label, strict=True)))
    counts = cells.map(cells.value_counts())
    n_cells = cells.nunique()
    return (len(cells) / (n_cells * counts)).to_numpy(dtype=float)


class TrivialModel:
    """Scores every item with the training positive rate (no ranking at all)."""

    def fit(self, df: pd.DataFrame, y: np.ndarray, sample_weight=None) -> TrivialModel:
        self.rate_ = float(np.average(y, weights=sample_weight))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.rate_)


class MetadataModel:
    """Logistic regression on one-hot platform and post type. Reference only, never deployed."""

    def __init__(self, columns: Sequence[str] = ("platform", "post_type")) -> None:
        self.columns = list(columns)

    def fit(self, df: pd.DataFrame, y: np.ndarray, sample_weight=None) -> MetadataModel:
        self.model_ = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000)
        )
        self.model_.fit(
            df[self.columns].astype(str), y, logisticregression__sample_weight=sample_weight
        )
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(df[self.columns].astype(str))[:, 1]


class LexiconModel:
    """Number of lexicon matches. Ignores the training data."""

    def __init__(self, terms: Sequence[str]) -> None:
        self.scorer = LexiconScorer(terms)

    def fit(self, df: pd.DataFrame, y: np.ndarray, sample_weight=None) -> LexiconModel:
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.scorer.score(df["text"].tolist())


class TfidfLogReg:
    """Word 1–2-gram + character 3–5-gram TF-IDF with logistic regression."""

    def __init__(
        self,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        word_max_features: int = 50_000,
        char_max_features: int = 100_000,
        min_df: int = 2,
        seed: int = 42,
    ) -> None:
        self.C = C
        self.class_weight = class_weight
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.min_df = min_df
        self.seed = seed

    def _pipeline(self) -> Pipeline:
        features = ColumnTransformer(
            [
                (
                    "word",
                    TfidfVectorizer(
                        preprocessor=normalize_text,
                        ngram_range=(1, 2),
                        min_df=self.min_df,
                        max_features=self.word_max_features,
                        sublinear_tf=True,
                    ),
                    "text",
                ),
                (
                    "char",
                    TfidfVectorizer(
                        preprocessor=normalize_text,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=self.min_df,
                        max_features=self.char_max_features,
                        sublinear_tf=True,
                    ),
                    "text",
                ),
            ]
        )
        clf = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=2000, random_state=self.seed
        )
        return Pipeline([("features", features), ("clf", clf)])

    def fit(self, df: pd.DataFrame, y: np.ndarray, sample_weight=None) -> TfidfLogReg:
        self.pipeline_ = self._pipeline()
        self.pipeline_.fit(df[["text"]], y, clf__sample_weight=sample_weight)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.decision_function(df[["text"]])

    def top_features(self, n: int = 20) -> dict[str, list[tuple[str, float]]]:
        """Largest positive and negative coefficients with their feature names."""
        names = self.pipeline_.named_steps["features"].get_feature_names_out()
        coef = self.pipeline_.named_steps["clf"].coef_.ravel()
        order = np.argsort(coef)
        return {
            "positive": [(names[i], float(coef[i])) for i in order[::-1][:n]],
            "negative": [(names[i], float(coef[i])) for i in order[:n]],
        }
