import numpy as np
import pandas as pd
import pytest

from hate_detection.leakage import cramers_v, label_rate_by, metadata_only_scores


def test_cramers_v_extremes():
    x = ["a", "a", "b", "b"] * 25
    assert cramers_v(x, [1, 1, 0, 0] * 25) == pytest.approx(1.0)
    assert cramers_v(x, [1, 0, 1, 0] * 25) == pytest.approx(0.0, abs=1e-9)
    assert cramers_v(["a"] * 10, [0, 1] * 5) == 0.0


def test_label_rate_by():
    df = pd.DataFrame({"platform": ["A", "A", "A", "B"], "label": [1, 1, 0, 0]})
    rates = label_rate_by(df, "platform")
    assert rates.loc["A", "n"] == 3
    assert rates.loc["A", "positive_rate"] == pytest.approx(2 / 3)
    assert rates.loc["B", "positives"] == 0


def test_metadata_only_scores_detect_a_leaking_column():
    rng = np.random.default_rng(0)
    n = 400
    platform = rng.choice(["A", "B"], size=n)
    df = pd.DataFrame(
        {
            "platform": platform,
            "noise": rng.choice(["x", "y"], size=n),
            "label": (platform == "A").astype(int),
        }
    )
    groups = np.arange(n)
    assert metadata_only_scores(df, ["platform"], groups)["roc_auc"] > 0.99
    assert metadata_only_scores(df, ["noise"], groups)["roc_auc"] == pytest.approx(0.5, abs=0.1)
