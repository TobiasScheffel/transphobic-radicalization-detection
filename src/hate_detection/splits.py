"""Grouped, stratified splits.

Every row has a *group* (its duplicate cluster). All rows of a group always land
in the same split, so a model never sees a copy of a test text during training.

- :func:`grouped_stratified_split` builds the in-distribution train / val / test split.
- :func:`leave_one_platform_out` holds out one platform as the test set and splits the
  remaining platforms into train / val. Groups that also occur on the held-out platform
  are excluded from training ("purged"), so cross-platform copies cannot leak.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

TRAIN, VAL, TEST, EXCLUDED = "train", "val", "test", "excluded"


def _fold_assignment(strata: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign each row to one of ``n_folds`` folds, keeping groups together and strata balanced."""
    folds = np.full(len(strata), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(strata)), strata, groups)):
        folds[test_idx] = fold
    return folds


def grouped_stratified_split(
    strata: Sequence,
    groups: Sequence,
    val_size: float,
    test_size: float,
    n_folds: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Return an array of ``"train"`` / ``"val"`` / ``"test"`` labels.

    Rows are first assigned to ``n_folds`` stratified, grouped folds. Then
    ``round(test_size * n_folds)`` folds become test and ``round(val_size * n_folds)``
    folds become validation; the rest is training data.
    """
    strata = np.asarray(strata).astype(str)
    groups = np.asarray(groups)
    if len(strata) != len(groups):
        raise ValueError("strata and groups must have the same length.")
    n_test, n_val = round(test_size * n_folds), round(val_size * n_folds)
    if (test_size > 0 and n_test == 0) or (val_size > 0 and n_val == 0):
        raise ValueError("n_folds is too small for the requested split sizes.")
    if n_test + n_val >= n_folds:
        raise ValueError("val_size + test_size must leave folds for training.")

    folds = _fold_assignment(strata, groups, n_folds, seed)
    order = np.random.default_rng(seed).permutation(n_folds)
    split = np.full(len(strata), TRAIN, dtype=object)
    split[np.isin(folds, order[:n_test])] = TEST
    split[np.isin(folds, order[n_test : n_test + n_val])] = VAL
    return split


def leave_one_platform_out(
    platforms: Sequence,
    strata: Sequence,
    groups: Sequence,
    holdout: str,
    val_size: float,
    seed: int = 42,
) -> np.ndarray:
    """Split labels (train / val / test / excluded) with one platform held out as test."""
    platforms = np.asarray(platforms).astype(str)
    strata = np.asarray(strata).astype(str)
    groups = np.asarray(groups)
    if holdout not in set(platforms):
        raise ValueError(f"Unknown platform: {holdout}")

    split = np.full(len(platforms), EXCLUDED, dtype=object)
    is_test = platforms == holdout
    split[is_test] = TEST
    leaked = np.isin(groups, groups[is_test]) & ~is_test

    rest = ~is_test & ~leaked
    n_folds = max(2, round(1 / val_size))
    folds = _fold_assignment(strata[rest], groups[rest], n_folds, seed)
    val_fold = np.random.default_rng(seed).integers(n_folds)
    split[np.flatnonzero(rest)] = np.where(folds == val_fold, VAL, TRAIN)
    return split


def groups_crossing_splits(
    groups: Sequence, split: Sequence, ignore: Sequence = (EXCLUDED,)
) -> int:
    """Number of groups whose rows fall into more than one split (should be 0)."""
    groups = np.asarray(groups)
    split = np.asarray(split)
    keep = ~np.isin(split, list(ignore))
    seen: dict[object, set] = {}
    for g, s in zip(groups[keep], split[keep], strict=True):
        seen.setdefault(g, set()).add(s)
    return sum(1 for s in seen.values() if len(s) > 1)
