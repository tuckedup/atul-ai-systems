import pytest
from swarmlab.stats import bootstrap, kaplan_meier, kappa, mean, n_eff, phi, wilson


def test_phi_and_kappa_known_values():
    assert phi([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1)
    assert phi([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0)
    assert phi([0, 0], [0, 1]) is None
    assert kappa(list("aabb"), list("aabb")) == 1 and kappa(list("abab"), list("aabb")) == pytest.approx(0)
    assert kappa(["a"], ["a"]) is None


def test_n_eff():
    assert n_eff(9, 0) == 9 and n_eff(9, 1) == 1 and n_eff(2, None) is None


def test_wilson_and_undefined():
    lo, hi = wilson(0, 10)
    assert lo == 0 and 0.25 < hi < 0.31
    assert wilson(0, 0) is None and mean([]) is None


def test_bootstrap_covers_mean():
    lo, hi = bootstrap([0, 1] * 50, mean, b=2000)
    assert 0.38 < lo < 0.5 < hi < 0.62


def test_km_censoring():
    assert kaplan_meier([(1, True), (2, False), (3, True)]) == [(0.0, 1.0), (1, pytest.approx(2 / 3)), (3, pytest.approx(0))]
