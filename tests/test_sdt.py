import numpy as np
import pytest
from scipy.stats import norm

from slipsim.sdt import SDT, bootstrap_ci, from_responses


def test_counts_from_responses():
    m = from_responses([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0])
    assert (m.hits, m.misses, m.false_alarms, m.correct_rejections) == (2, 1, 1, 2)


def test_dprime_matches_textbook_with_loglinear_rates():
    m = SDT(hits=40, misses=10, false_alarms=10, correct_rejections=40)
    h, f = 40.5 / 51, 10.5 / 51
    assert m.d_prime == pytest.approx(norm.ppf(h) - norm.ppf(f))
    assert m.c == pytest.approx(-0.5 * (norm.ppf(h) + norm.ppf(f)))
    assert np.log(m.beta) == pytest.approx(m.d_prime * m.c)


def test_unbiased_observer_has_beta_one():
    m = SDT(30, 20, 20, 30)
    assert m.c == pytest.approx(0.0, abs=1e-12)
    assert m.beta == pytest.approx(1.0)


def test_conservative_observer_has_beta_above_one():
    # misses many slips, rarely false-alarms -> "passes bad grasps"
    m = SDT(hits=15, misses=35, false_alarms=2, correct_rejections=48)
    assert m.c > 0 and m.beta > 1


def test_perfect_performance_is_finite():
    m = SDT(50, 0, 0, 50)
    assert np.isfinite(m.d_prime) and m.d_prime > 3


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    label = np.r_[np.ones(50), np.zeros(50)].astype(int)
    resp = np.where(label == 1, rng.random(100) < 0.8, rng.random(100) < 0.2).astype(int)
    m = from_responses(label, resp)
    ci = bootstrap_ci(label, resp, n_boot=500)
    assert ci["d_prime_lo"] <= m.d_prime <= ci["d_prime_hi"]
