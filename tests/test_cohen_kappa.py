import pytest

from pyirr import N2_cohen_kappa, N_cohen_kappa


def test_n_cohen_kappa():
    n = N_cohen_kappa(0.5, 0.5, 0.7, 0.85)
    assert n == 96

    n = N2_cohen_kappa([0.2, 0.25, 0.55], k1=0.6, k0=0.4)
    assert n == 101

    n = N2_cohen_kappa([0.2, 0.25, 0.55], k1=0.6, k0=0.4, power=0.9)
    assert n == 136

    n = N2_cohen_kappa([0.2, 0.05, 0.2, 0.05, 0.2, 0.3], k1=0.5, k0=0.1)
    assert n == 18


def test_n2_cohen_kappa_infeasible_kappa_raises():
    # With marginals (0.9, 0.1) the diagonal holds at least 0.8, but kappa -0.9 needs a diagonal of 0.658.
    with pytest.raises(ValueError, match="No agreement table"):
        N2_cohen_kappa([0.9, 0.1], k1=0.5, k0=-0.9)


def test_n2_cohen_kappa_allows_ten_categories():
    # irr 0.85 gives 47 for these inputs and accepts up to 10 categories.
    assert N2_cohen_kappa([0.1] * 10, k1=0.6, k0=0.4) == 47


def test_n2_cohen_kappa_rejects_eleven_categories():
    with pytest.raises(Exception, match="Valid only up to 10 categories"):
        N2_cohen_kappa([1 / 11] * 11, k1=0.6, k0=0.4)


def test_n2_cohen_kappa_warns_when_power_is_below_alpha():
    # irr 0.85 warns and returns 4 for these inputs.
    with pytest.warns(UserWarning, match="Power is less than Alpha"):
        n = N2_cohen_kappa([0.2, 0.25, 0.55], k1=0.6, k0=0.4, alpha=0.5, power=0.3)
    assert n == 4
