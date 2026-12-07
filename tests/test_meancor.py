import pytest

from pyirr import meancor


def test_meancor(anxiety):
    cor = meancor(anxiety)

    assert cor.subjects == 20
    assert cor.raters == 3
    assert round(cor.value, 3) == 0.224
    assert round(cor.statistic, 3) == 0.922
    assert round(cor.pvalue, 3) == 0.357


def test_perfect_correlations_are_counted_in_the_error():
    # Expected values from irr 0.85 meancor() on the same invented ratings.
    ratings = [[1, 1, 1, 2], [2, 2, 2, 1], [3, 3, 3, 4], [4, 4, 4, 3], [5, 5, 5, 6], [6, 6, 6, 5]]
    cor = meancor(ratings)

    assert cor.value == pytest.approx(0.8285714286)
    assert cor.error == "3 perfect correlations were dropped before averaging"
