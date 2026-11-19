import numpy as np
import pytest

from hate_detection.splits import (
    EXCLUDED,
    TEST,
    TRAIN,
    VAL,
    grouped_stratified_split,
    groups_crossing_splits,
    leave_one_platform_out,
)


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n = 2000
    platforms = rng.choice(["A", "B", "C"], size=n)
    labels = rng.integers(0, 2, size=n)
    groups = np.arange(n)
    groups[:300] = np.repeat(np.arange(100), 3)  # some multi-item groups
    strata = np.char.add(np.char.add(platforms, "|"), labels.astype(str))
    return platforms, labels, groups, strata


def test_grouped_split_sizes_and_no_group_leakage(synthetic):
    _, labels, groups, strata = synthetic
    split = grouped_stratified_split(strata, groups, val_size=0.15, test_size=0.15, n_folds=20)
    shares = {s: np.mean(split == s) for s in (TRAIN, VAL, TEST)}
    assert shares[TEST] == pytest.approx(0.15, abs=0.02)
    assert shares[VAL] == pytest.approx(0.15, abs=0.02)
    assert groups_crossing_splits(groups, split) == 0
    for s in (TRAIN, VAL, TEST):
        assert labels[split == s].mean() == pytest.approx(labels.mean(), abs=0.04)


def test_grouped_split_is_deterministic(synthetic):
    _, _, groups, strata = synthetic
    a = grouped_stratified_split(strata, groups, 0.15, 0.15, seed=7)
    b = grouped_stratified_split(strata, groups, 0.15, 0.15, seed=7)
    assert (a == b).all()


def test_grouped_split_rejects_impossible_sizes(synthetic):
    _, _, groups, strata = synthetic
    with pytest.raises(ValueError):
        grouped_stratified_split(strata, groups, 0.5, 0.5, n_folds=10)
    with pytest.raises(ValueError):
        grouped_stratified_split(strata, groups, 0.01, 0.15, n_folds=10)


def test_lopo_holds_out_platform_and_purges_shared_groups(synthetic):
    platforms, _, groups, strata = synthetic
    groups = groups.copy()
    first_a = np.flatnonzero(platforms == "A")[0]
    first_c = np.flatnonzero(platforms == "C")[0]
    groups[first_c] = groups[first_a]  # one group shared by A and C
    split = leave_one_platform_out(platforms, strata, groups, holdout="A", val_size=0.15)
    assert (split[platforms == "A"] == TEST).all()
    assert TEST not in set(split[platforms != "A"])
    assert split[first_c] == EXCLUDED
    assert groups_crossing_splits(groups, split) == 0
    rest = (platforms != "A") & (split != EXCLUDED)
    assert np.mean(split[rest] == VAL) == pytest.approx(0.15, abs=0.03)


def test_lopo_rejects_unknown_platform(synthetic):
    platforms, _, groups, strata = synthetic
    with pytest.raises(ValueError):
        leave_one_platform_out(platforms, strata, groups, holdout="Z", val_size=0.15)


def test_groups_crossing_splits_counts_violations():
    assert groups_crossing_splits([1, 1, 2, 2], [TRAIN, TEST, VAL, VAL]) == 1
    assert groups_crossing_splits([1, 1], [TRAIN, EXCLUDED]) == 0
