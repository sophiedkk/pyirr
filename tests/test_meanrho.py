import pytest

from pyirr import meanrho


def test_meanrho(anxiety):
    rho = meanrho(anxiety)

    assert rho.subjects == 20
    assert rho.raters == 3
    assert round(rho.value, 3) == 0.314
    assert round(rho.statistic, 2) == 1.29
    assert round(rho.pvalue, 3) == 0.196
    assert rho.error is not None


# Expected values from irr 0.85 meanrho() on the same invented ratings.
NO_TIES = [[1, 2, 1], [2, 1, 3], [3, 4, 2], [4, 3, 5], [5, 6, 4], [6, 5, 6]]
TIES = [[1, 2, 1], [1, 1, 3], [2, 4, 2], [3, 3, 5], [4, 6, 4], [5, 5, 6]]
PERFECT = [[1, 1, 2], [2, 2, 1], [3, 3, 4], [4, 4, 3], [5, 5, 6], [6, 6, 5]]
PERFECT_AND_TIES = [[1, 1, 1], [2, 2, 1], [3, 3, 4], [4, 4, 3], [5, 5, 6], [6, 6, 5]]


def test_no_ties_gives_no_warning():
    rho = meanrho(NO_TIES)

    assert rho.method == "Mean of bivariate rank correlations Rho"
    assert rho.value == pytest.approx(0.7773185207)
    assert rho.statistic == pytest.approx(1.346355172)
    assert rho.pvalue == pytest.approx(0.1781880008)
    assert rho.error is None


def test_ties_within_a_rater_warn():
    rho = meanrho(TIES)

    assert rho.value == pytest.approx(0.773312936)
    assert rho.error == "Coefficient may be incorrect due to ties"


def test_perfect_correlation_is_counted_and_dropped():
    rho = meanrho(PERFECT)

    assert rho.value == pytest.approx(0.8285714286)
    assert rho.error == "1 perfect correlation was dropped before averaging"


def test_perfect_correlation_and_ties():
    rho = meanrho(PERFECT_AND_TIES)

    assert rho.value == pytest.approx(0.8696565535)
    assert rho.statistic == pytest.approx(1.506289336)
    assert rho.pvalue == pytest.approx(0.1319929145)
    assert rho.error == "1 perfect correlation was dropped before averaging \n Coefficient may be incorrect due to ties"


def test_ties_warn_without_fisher():
    rho = meanrho(PERFECT_AND_TIES, fisher=False)

    assert rho.value == pytest.approx(0.913104369)
    assert rho.error == "Coefficient may be incorrect due to ties"
