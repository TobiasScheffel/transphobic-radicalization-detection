"""Leakage audit helpers.

The question each function answers: *could a model predict the label without
reading the text?* If metadata alone predicts the label well, a text model may
learn the metadata's footprint (e.g. a platform's writing style) instead of the
concept we care about.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def cramers_v(x: Sequence, y: Sequence) -> float:
    """Cramér's V between two categorical variables (0 = independent, 1 = fully determined).

    Computed as sqrt(chi² / (n * (min(rows, cols) - 1))) on the contingency table,
    without Yates' continuity correction.
    """
    table = pd.crosstab(pd.Series(np.asarray(x)), pd.Series(np.asarray(y)))
    k = min(table.shape)
    if k < 2:
        return 0.0
    chi2 = chi2_contingency(table.to_numpy(), correction=False)[0]
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (k - 1))))


def label_rate_by(df: pd.DataFrame, column: str, label: str = "label") -> pd.DataFrame:
    """Count, positives and positive rate of ``label`` for each value of ``column``."""
    out = df.groupby(column)[label].agg(n="size", positives="sum")
    out["positive_rate"] = out["positives"] / out["n"]
    return out.sort_values("n", ascending=False)


def _cv_scores(
    model, features: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int
) -> dict[str, float]:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba = cross_val_predict(model, features, y, groups=groups, cv=cv, method="predict_proba")[
        :, 1
    ]
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "positive_rate": float(np.mean(y)),
    }


def metadata_only_scores(
    df: pd.DataFrame,
    columns: Sequence[str],
    groups: Sequence,
    label: str = "label",
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, float]:
    """Cross-validated ROC-AUC and PR-AUC of a logistic regression on one-hot metadata only."""
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000))
    return _cv_scores(
        model,
        df[list(columns)].astype(str),
        df[label].to_numpy(),
        np.asarray(groups),
        seed,
        n_splits,
    )


def numeric_only_scores(
    df: pd.DataFrame,
    columns: Sequence[str],
    groups: Sequence,
    label: str = "label",
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, float]:
    """Cross-validated ROC-AUC and PR-AUC of a logistic regression on numeric columns only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return _cv_scores(
        model, df[list(columns)], df[label].to_numpy(), np.asarray(groups), seed, n_splits
    )
