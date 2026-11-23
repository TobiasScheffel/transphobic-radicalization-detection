import pandas as pd
import pytest

from hate_detection.golden import allocate, stratified_sample


def test_allocate_even_split_and_redistribution():
    assert allocate({"a": 100, "b": 100, "c": 100}, 9) == {"a": 3, "b": 3, "c": 3}
    # a small cell gives its unused share to the others
    assert allocate({"a": 1, "b": 100, "c": 100}, 9) == {"a": 1, "b": 4, "c": 4}
    # the target is capped by what exists
    assert allocate({"a": 2, "b": 3}, 10) == {"a": 2, "b": 3}


def test_stratified_sample_targets_and_weights():
    df = pd.DataFrame(
        {
            "id": [str(i) for i in range(40)],
            "cat": [0] * 30 + [1] * 10,
            "platform": (["x", "y"] * 15) + (["x"] * 9 + ["y"]),
        }
    )
    s = stratified_sample(df, "cat", "platform", {0: 6, 1: 4}, seed=1)
    assert (s["cat"] == 0).sum() == 6 and (s["cat"] == 1).sum() == 4
    assert s["id"].is_unique
    # weights sum to the population size of each sampled category
    assert s.loc[s["cat"] == 0, "weight"].sum() == pytest.approx(30)
    assert s.loc[s["cat"] == 1, "weight"].sum() == pytest.approx(10)
    # deterministic for a fixed seed
    assert (
        s["id"].tolist()
        == stratified_sample(df, "cat", "platform", {0: 6, 1: 4}, seed=1)["id"].tolist()
    )
