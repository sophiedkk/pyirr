import numpy as np
import pytest

from pyirr import kendall


def test_kendall(anxiety):
    kendall_result = kendall(anxiety, True)

    assert kendall_result.subjects == 20
    assert kendall_result.raters == 3
    assert round(kendall_result.value, 2) == 0.54
    assert round(kendall_result.statistic, 1) == 30.8
    assert round(kendall_result.pvalue, 4) == 0.0429


@pytest.mark.parametrize(
    ("ratings", "value", "statistic", "pvalue", "error"),
    [
        ([[1, 2, 3], [2, 1, 1], [3, 3, 2]], 0.444444444444444, 2.66666666666667, 0.263597138115727, None),
        (
            [[1, 1, 3], [2, 1, 1], [3, 3, 2]],
            0.361111111111111,
            2.16666666666667,
            0.338465425106742,
            "Coefficient may be incorrect due to ties",
        ),
    ],
    ids=["no ties", "tie within a rater"],
)
def test_kendall_uncorrected_matches_irr(ratings, value, statistic, pvalue, error):
    # Values from irr 0.85: kendall(ratings).
    result = kendall(ratings)
    assert result.irr_name == "W"
    assert result.value == pytest.approx(value)
    assert result.statistic == pytest.approx(statistic)
    assert result.pvalue == pytest.approx(pvalue)
    assert result.error == error


def test_kendall_counts_only_complete_units(anxiety):
    # Values from irr 0.85 with one rating set to NA.
    anxiety = anxiety.astype(float)
    anxiety.iloc[3, 1] = np.nan
    result = kendall(anxiety)
    assert result.subjects == 19
    assert result.statistic == pytest.approx(25.2315789473684)
    assert result.pvalue == pytest.approx(0.118669095967675)
    corrected = kendall(anxiety, True)
    assert corrected.value == pytest.approx(0.508269720101781)
    assert corrected.statistic == pytest.approx(27.4465648854962)
    assert corrected.pvalue == pytest.approx(0.0709921421652484)
