import numpy as np
import pytest

from hate_detection.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    brier,
    confusion_at,
    expected_calibration_error,
    graded_level_table,
    ordinal_agreement,
    paired_bootstrap,
    paired_decision_comparison,
    pr_auc,
    precision_at_k,
    recall_at_fpr,
    reliability_bins,
    roc_auc,
    threshold_at_fpr,
    wilson_interval,
)

Y = np.array([0, 0, 0, 0, 1, 0, 1, 1, 0, 1])
S = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def test_ranking_metrics_on_perfect_and_constant_scores():
    perfect = Y.astype(float)
    assert pr_auc(Y, perfect) == pytest.approx(1.0)
    assert roc_auc(Y, perfect) == pytest.approx(1.0)
    assert roc_auc(Y, np.zeros(len(Y))) == pytest.approx(0.5)
    assert recall_at_fpr(Y, np.zeros(len(Y)), 0.05) == 0.0


def test_recall_at_fpr_reads_roc_curve():
    # 6 negatives: FPR 0 allows only the top positive (0.9) -> recall 1/4.
    assert recall_at_fpr(Y, S, 0.0) == pytest.approx(0.25)
    # One negative (0.8) allowed: positives 0.9, 0.7, 0.6 above 0.5 -> recall 3/4.
    assert recall_at_fpr(Y, S, 1 / 6) == pytest.approx(0.75)


def test_threshold_at_fpr_respects_target_on_fitting_data():
    for target in (0.0, 0.1, 0.2, 0.5):
        t = threshold_at_fpr(Y, S, target)
        assert confusion_at(Y, S, t)["fpr"] <= target + 1e-12
    assert threshold_at_fpr(Y, S, 1.0) == float("-inf")


def test_threshold_at_fpr_with_ties_stays_conservative():
    y = np.array([0, 0, 0, 0, 1])
    s = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    t = threshold_at_fpr(y, s, 0.3)
    assert confusion_at(y, s, t)["fpr"] == 0.0


def test_confusion_at_counts():
    c = confusion_at(Y, S, 0.55)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (3, 1, 1, 5)
    assert c["recall"] == pytest.approx(0.75)
    assert c["precision"] == pytest.approx(0.75)


def test_precision_at_k_is_tie_aware():
    assert precision_at_k(Y, S, 2) == pytest.approx(0.5)
    constant = np.ones(len(Y))
    assert precision_at_k(Y, constant, 3) == pytest.approx(Y.mean())
    with pytest.raises(ValueError):
        precision_at_k(Y, S, 0)


def test_calibration_metrics():
    p = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0, 1, 0, 1])
    assert brier(y, p) == 0.0
    assert expected_calibration_error(y, p) == 0.0
    bins = reliability_bins(np.array([0, 1, 1, 1]), np.full(4, 0.5), n_bins=10)
    assert len(bins) == 1 and bins[0]["observed_rate"] == 0.75
    assert expected_calibration_error(np.array([0, 1, 1, 1]), np.full(4, 0.5)) == pytest.approx(
        0.25
    )


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 1, 300)
    ci = bootstrap_ci(roc_auc, y, s, n_boot=200, seed=1)
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert ci["n_boot"] == 200


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.5, 400)
    bad = y + rng.normal(0, 3, 400)
    res = paired_bootstrap(roc_auc, y, good, bad, n_boot=200)
    assert res["difference"] > 0 and res["ci_low"] > 0
    assert res["share_not_better"] == 0.0


def test_wilson_interval():
    low, high = wilson_interval(0, 50)
    assert low == pytest.approx(0.0, abs=1e-12) and 0 < high < 0.1
    low, high = wilson_interval(25, 50)
    assert low < 0.5 < high
    assert np.isnan(wilson_interval(0, 0)[0])


def test_graded_level_table():
    levels = np.array([0, 0, 0, 1, 1, 3, 3, 3])
    labels = np.array([0, 0, 1, 0, 1, 1, 1, 0])
    t = graded_level_table(levels, labels, n_levels=4)
    assert t["per_level"]["0"]["n"] == 3 and t["per_level"]["0"]["positives"] == 1
    assert t["per_level"]["2"]["n"] == 0 and np.isnan(t["per_level"]["2"]["share_positive"])
    assert t["per_level"]["3"]["share_positive"] == pytest.approx(2 / 3)
    # level >= 1 flags 3 of 4 positives and 2 of 4 negatives
    assert t["flag_level_ge_1"]["recall"] == pytest.approx(0.75)
    assert t["flag_level_ge_1"]["fpr"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        graded_level_table(np.array([4]), np.array([1]), n_levels=4)


def test_balanced_accuracy():
    y = np.array([1, 1, 0, 0])
    assert balanced_accuracy(y, np.array([1, 0, 0, 0])) == pytest.approx(0.75)


def test_paired_decision_comparison_identical_rules_have_no_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    flag = rng.integers(0, 2, 200)
    out = paired_decision_comparison(y, flag, flag, n_boot=200)
    assert out["balanced_accuracy"]["diff"] == 0
    assert out["mcnemar"]["p_value"] == 1.0 and out["decision_agreement"] == 1.0


def test_paired_decision_comparison_detects_better_rule():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400).astype(bool)
    good = y.copy()
    good[:20] = ~good[:20]  # 5% errors
    bad = y.copy()
    bad[:120] = ~bad[:120]  # 30% errors, superset of good's errors
    out = paired_decision_comparison(y, good, bad, n_boot=500)
    assert out["balanced_accuracy"]["ci_low"] > 0
    assert out["mcnemar"]["only_b_correct"] == 0 and out["mcnemar"]["p_value"] < 1e-6


def test_ordinal_agreement():
    a = np.array([0, 1, 2, 3, 0])
    out = ordinal_agreement(a, a)
    assert out["exact_agreement"] == 1.0 and out["quadratic_weighted_kappa"] == pytest.approx(1.0)
    out = ordinal_agreement(a, np.array([0, 2, 2, 3, 1]))
    assert out["exact_agreement"] == pytest.approx(0.6) and out["within_one_level"] == 1.0
