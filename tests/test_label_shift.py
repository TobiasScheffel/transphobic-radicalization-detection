import numpy as np
import pytest

from hate_detection.label_shift import PlattCalibrator, adjust_to_prior, em_prior_estimate


def test_adjust_to_prior_identity_and_direction():
    p = np.array([0.2, 0.5, 0.8])
    assert adjust_to_prior(p, 0.5, 0.5) == pytest.approx(p)
    higher = adjust_to_prior(p, 0.3, 0.6)
    assert (higher > p).all()
    # p = 0.5 at prior 0.5 maps to the new prior itself
    assert adjust_to_prior(np.array([0.5]), 0.5, 0.2)[0] == pytest.approx(0.2)


def test_em_recovers_shifted_prior_with_calibrated_posteriors():
    rng = np.random.default_rng(0)

    def posteriors(prior, n):
        # Two Gaussian classes with known densities -> exact posteriors under training prior 0.5.
        y = rng.random(n) < prior
        x = np.where(y, rng.normal(1.5, 1, n), rng.normal(-1.5, 1, n))
        like1, like0 = np.exp(-((x - 1.5) ** 2) / 2), np.exp(-((x + 1.5) ** 2) / 2)
        return like1 / (like1 + like0), y

    p_target, y_target = posteriors(prior=0.15, n=20000)
    estimate, adjusted, iterations = em_prior_estimate(p_target, old_prior=0.5)
    assert estimate == pytest.approx(y_target.mean(), abs=0.02)
    assert adjusted.mean() == pytest.approx(estimate, abs=1e-6)
    assert iterations > 1


def test_em_rejects_invalid_prior():
    with pytest.raises(ValueError):
        em_prior_estimate(np.array([0.5]), old_prior=1.0)


def test_platt_calibrator_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = 2 * y + rng.normal(0, 1, 500)
    cal = PlattCalibrator().fit(s, y)
    p = cal.predict(np.array([-3.0, 0.0, 3.0, 6.0]))
    assert (np.diff(p) > 0).all()
    assert ((p > 0) & (p < 1)).all()
