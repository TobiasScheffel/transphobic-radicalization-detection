"""Calibration and label-shift (prior shift) adjustment.

Label shift means the share of positives changes between training and deployment
while what each class looks like stays the same, i.e. p(y) changes but p(x | y)
does not. Platforms in TIDEs have transphobic shares from 6% to 86%, so a model
calibrated on one mix is miscalibrated on another.

The EM procedure of Saerens et al. (2002) estimates the new prior from
*unlabeled* data and re-weights the posteriors accordingly:

    p_new(1|x) ∝ (π_new / π_old) · p_old(1|x)
    p_new(0|x) ∝ ((1 − π_new) / (1 − π_old)) · p_old(0|x)
    π_new ← mean_x p_new(1|x)   (repeat until π_new converges)

It requires calibrated posteriors under the old prior, so scores are first Platt-scaled
on validation data.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


class PlattCalibrator:
    """Logistic regression on a single score: p = sigmoid(a · s + b)."""

    def fit(self, s: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self._model = LogisticRegression(C=1e6, max_iter=1000)
        self._model.fit(np.asarray(s, dtype=float).reshape(-1, 1), np.asarray(y))
        return self

    def predict(self, s: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(np.asarray(s, dtype=float).reshape(-1, 1))[:, 1]


def adjust_to_prior(p: np.ndarray, old_prior: float, new_prior: float) -> np.ndarray:
    """Re-weight calibrated posteriors from ``old_prior`` to ``new_prior`` (Bayes' rule)."""
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    w1 = new_prior / old_prior
    w0 = (1 - new_prior) / (1 - old_prior)
    return w1 * p / (w1 * p + w0 * (1 - p))


def em_prior_estimate(
    p: np.ndarray, old_prior: float, max_iter: int = 1000, tol: float = 1e-8
) -> tuple[float, np.ndarray, int]:
    """Saerens et al. (2002) EM: estimate the positive rate of unlabeled data.

    Returns the estimated prior, the adjusted posteriors and the number of iterations.
    """
    if not 0 < old_prior < 1:
        raise ValueError("old_prior must be in (0, 1).")
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    prior = old_prior
    for iteration in range(1, max_iter + 1):
        adjusted = adjust_to_prior(p, old_prior, prior)
        new_prior = float(np.clip(adjusted.mean(), _EPS, 1 - _EPS))
        if abs(new_prior - prior) < tol:
            return new_prior, adjusted, iteration
        prior = new_prior
    return prior, adjust_to_prior(p, old_prior, prior), max_iter
