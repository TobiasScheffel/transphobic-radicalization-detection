"""Evaluation metrics, thresholds and bootstrap confidence intervals.

Conventions: ``y`` is a 0/1 array (1 = transphobic), ``s`` a score where higher
means more likely positive, ``p`` a calibrated probability. A prediction is
positive when ``s > threshold``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve)."""
    return float(average_precision_score(y, s))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    """Highest recall reachable with a false-positive rate of at most ``max_fpr``.

    Threshold-free: it reads the best operating point off this sample's ROC curve,
    so it compares models fairly but cannot be achieved in deployment without
    knowing the labels. See :func:`threshold_at_fpr` for the deployable version.
    """
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= max_fpr].max())


def threshold_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    """Smallest threshold whose false-positive rate on (y, s) is at most ``max_fpr``.

    Intended for validation data; the threshold is then applied unchanged to test data.
    """
    negatives = np.sort(np.asarray(s, dtype=float)[np.asarray(y) == 0])
    if len(negatives) == 0:
        raise ValueError("Need at least one negative to set a threshold.")
    allowed = int(np.floor(max_fpr * len(negatives)))  # negatives allowed above the threshold
    if allowed >= len(negatives):
        return float("-inf")
    threshold = negatives[len(negatives) - allowed - 1]
    # Ties: everything equal to the threshold is predicted negative, so FPR <= max_fpr holds.
    return float(threshold)


def confusion_at(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    """Confusion matrix and derived rates at ``s > threshold``."""
    y = np.asarray(y)
    pred = np.asarray(s) > threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "flag_rate": float(pred.mean()),
    }


def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    """Expected share of positives among the ``k`` highest-scored items.

    Tie-aware: if the k-th place falls inside a block of equal scores, the block
    contributes its average positive rate for the remaining places. This avoids
    results that depend on the input order (e.g. for constant or count scores).
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    if not 1 <= k <= len(s):
        raise ValueError("k must be between 1 and the number of items.")
    kth = np.sort(s)[::-1][k - 1]
    above, tied = s > kth, s == kth
    remaining = k - int(above.sum())
    return float((y[above].sum() + remaining * y[tied].mean()) / k)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y)) ** 2))


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Per equal-width probability bin: count, mean predicted probability, observed rate."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            bins.append(
                {
                    "bin_low": float(edges[b]),
                    "bin_high": float(edges[b + 1]),
                    "n": int(mask.sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                }
            )
    return bins


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted mean |observed rate - mean predicted probability| over bins."""
    bins = reliability_bins(y, p, n_bins)
    n = sum(b["n"] for b in bins)
    return float(sum(b["n"] * abs(b["observed_rate"] - b["mean_predicted"]) for b in bins) / n)


Metric = Callable[..., float]


def _resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(
    metric: Metric,
    y: np.ndarray,
    *arrays: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Point estimate and percentile bootstrap CI of ``metric(y, *arrays)``.

    Resamples that contain only one class are skipped, because ranking metrics are
    undefined on them; the number of usable resamples is reported.
    """
    y = np.asarray(y)
    arrays = tuple(np.asarray(a) for a in arrays)
    values = []
    for idx in _resample_indices(len(y), n_boot, seed):
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        values.append(metric(yb, *(a[idx] for a in arrays)))
    low, high = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "value": float(metric(y, *arrays)),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_boot": len(values),
    }


def paired_bootstrap(
    metric: Metric,
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap the difference ``metric(y, s_a) - metric(y, s_b)`` on shared resamples.

    Using the same resampled items for both models removes the sampling noise they
    share, so the interval is much tighter than comparing two separate CIs.
    ``share_not_better`` is the fraction of resamples where model A is not better.
    """
    y, s_a, s_b = np.asarray(y), np.asarray(s_a), np.asarray(s_b)
    diffs = []
    for idx in _resample_indices(len(y), n_boot, seed):
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(metric(yb, s_a[idx]) - metric(yb, s_b[idx]))
    diffs = np.asarray(diffs)
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "difference": float(metric(y, s_a) - metric(y, s_b)),
        "ci_low": float(low),
        "ci_high": float(high),
        "share_not_better": float(np.mean(diffs <= 0)),
        "n_boot": int(len(diffs)),
    }


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (better than the normal one for small n)."""
    if n == 0:
        return float("nan"), float("nan")
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def graded_level_table(
    levels: np.ndarray,
    labels: np.ndarray,
    n_levels: int,
    alpha: float = 0.05,
    positive_levels: list[int] | None = None,
) -> dict:
    """How a graded classifier's levels line up with binary labels.

    For each level: item count, share of items labelled positive (with Wilson CI). Also
    the classifier's own binary decision (no threshold tuning): recall and false-positive
    rate of flagging the ``positive_levels`` (default: every level >= 1). Levels must be
    integers in 0..n_levels-1.
    """
    levels = np.asarray(levels, dtype=int)
    labels = np.asarray(labels, dtype=int)
    if levels.shape != labels.shape:
        raise ValueError("levels and labels must have the same shape")
    if levels.min() < 0 or levels.max() >= n_levels:
        raise ValueError(f"levels must lie in 0..{n_levels - 1}")
    per_level = {}
    for k in range(n_levels):
        mask = levels == k
        n, pos = int(mask.sum()), int(labels[mask].sum())
        low, high = wilson_interval(pos, n, alpha)
        per_level[str(k)] = {
            "n": n,
            "positives": pos,
            "share_positive": pos / n if n else float("nan"),
            "ci_low": low,
            "ci_high": high,
        }
    flagged = levels >= 1 if positive_levels is None else np.isin(levels, positive_levels)
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    return {
        "per_level": per_level,
        "flag_level_ge_1": {
            "recall": float(flagged[labels == 1].mean()) if n_pos else float("nan"),
            "fpr": float(flagged[labels == 0].mean()) if n_neg else float("nan"),
            "flagged_share": float(flagged.mean()),
        },
    }


def balanced_accuracy(y: np.ndarray, flag: np.ndarray) -> float:
    """Mean of recall and specificity for a binary decision."""
    y, flag = np.asarray(y, dtype=bool), np.asarray(flag, dtype=bool)
    return float((flag[y].mean() + (~flag[~y]).mean()) / 2)


def paired_decision_comparison(
    y: np.ndarray,
    flag_a: np.ndarray,
    flag_b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Compare two binary decision rules on the same items (A minus B).

    Paired bootstrap CIs for the differences in recall, false-positive rate and
    balanced accuracy, and an exact McNemar test on the items where exactly one
    rule is correct.
    """
    from scipy.stats import binomtest

    y = np.asarray(y, dtype=bool)
    a, b = np.asarray(flag_a, dtype=bool), np.asarray(flag_b, dtype=bool)
    if not (y.shape == a.shape == b.shape):
        raise ValueError("y, flag_a and flag_b must have the same shape")

    def stats(idx: np.ndarray) -> np.ndarray:
        yy, aa, bb = y[idx], a[idx], b[idx]
        rec = aa[yy].mean() - bb[yy].mean()
        fpr = aa[~yy].mean() - bb[~yy].mean()
        bal = balanced_accuracy(yy, aa) - balanced_accuracy(yy, bb)
        return np.array([rec, fpr, bal])

    point = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].any() and (~y[idx]).any():  # both classes needed for recall and FPR
            boots.append(stats(idx))
    boots = np.array(boots)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2], axis=0)
    a_correct, b_correct = a == y, b == y
    only_a, only_b = int((a_correct & ~b_correct).sum()), int((~a_correct & b_correct).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    out = {
        name: {"diff": float(point[i]), "ci_low": float(lo[i]), "ci_high": float(hi[i])}
        for i, name in enumerate(["recall", "fpr", "balanced_accuracy"])
    }
    out["mcnemar"] = {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p)}
    out["decision_agreement"] = float((a == b).mean())
    out["n"] = int(len(y))
    return out


def ordinal_agreement(levels_a: np.ndarray, levels_b: np.ndarray) -> dict:
    """Agreement between two graded ratings of the same items."""
    from sklearn.metrics import cohen_kappa_score

    a, b = np.asarray(levels_a, dtype=int), np.asarray(levels_b, dtype=int)
    if a.shape != b.shape:
        raise ValueError("levels_a and levels_b must have the same shape")
    return {
        "exact_agreement": float((a == b).mean()),
        "within_one_level": float((np.abs(a - b) <= 1).mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(a, b, weights="quadratic")),
        "mean_level_a": float(a.mean()),
        "mean_level_b": float(b.mean()),
    }
