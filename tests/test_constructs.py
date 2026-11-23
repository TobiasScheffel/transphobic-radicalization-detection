import numpy as np
import pytest

from hate_detection.constructs import association, crosstab, decision_agreement
from hate_detection.metrics import graded_level_table


def test_crosstab_keeps_empty_levels():
    t = crosstab([0, 1, 1], [0, 0, 4], a_levels=4, b_levels=5)
    assert t.shape == (4, 5)
    assert t.loc[1, 0] == 1 and t.loc[1, 4] == 1 and t.loc[3].sum() == 0


def test_association_perfect_and_ordinal_subset():
    a = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    out = association(a, a)
    assert out["cramers_v"] == pytest.approx(1.0)
    assert out["kendall_tau_b"] == pytest.approx(1.0)
    # category 4 is left out of the ordinal measures
    b = np.array([0, 1, 2, 3, 4, 4, 2, 3])
    out = association(a, b, ordinal_b=[0, 1, 2, 3])
    assert out["n_ordinal"] == 6 and out["kendall_tau_b"] == pytest.approx(1.0)


def test_decision_agreement_counts_and_kappa():
    a = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    b = np.array([1, 0, 0, 0, 1, 1], dtype=bool)
    out = decision_agreement(a, b)
    assert (out["both_flag"], out["only_a_flags"], out["only_b_flags"], out["neither"]) == (
        2,
        1,
        1,
        2,
    )
    assert out["agreement"] == pytest.approx(4 / 6)
    assert decision_agreement(a, a)["cohen_kappa"] == pytest.approx(1.0)


def test_graded_level_table_with_custom_positive_levels():
    levels = np.array([0, 4, 4, 1, 3])
    labels = np.array([0, 0, 1, 1, 1])
    t = graded_level_table(levels, labels, n_levels=5, positive_levels=[1, 2, 3])
    # 4 = interventions is not flagged: recall 2/3, FPR 0/2
    assert t["flag_level_ge_1"]["recall"] == pytest.approx(2 / 3)
    assert t["flag_level_ge_1"]["fpr"] == pytest.approx(0.0)
