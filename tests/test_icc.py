import json
from pathlib import Path

import numpy as np
import pytest

from pyirr import intraclass_correlation

DATA = Path(__file__).parent / "data"


def test_intraclass_correlation(anxiety):
    # Test values from irr 0.85, which takes the degrees of freedom from r0.
    icc = intraclass_correlation(anxiety, model="twoway", mtype="agreement")

    assert icc.model == "twoway"
    assert icc.mtype == "agreement"
    assert icc.subjects == 20
    assert icc.raters == 3
    assert round(icc.value, 3) == 0.198
    assert round(icc.Fvalue, 2) == 1.83
    assert round(icc.pvalue, 4) == 0.0562
    assert icc.df1 == 19
    assert icc.df2 == pytest.approx(38)
    assert round(icc.lower_bound, 3) == -0.039
    assert round(icc.upper_bound, 3) == 0.494


def test_intraclass_correlation_mtype():
    row_1 = [5, 12, 11, 10, 9, 7, 5, 12, 12, 7, 12, 17, 15, 13, 6, 13, 20, 14, 13, 11]
    row_2 = [14, 22, 21, 19, 22, 16, 13, 24, 20, 19, 26, 22, 26, 18, 10, 26, 30, 22, 23, 23]
    row_3 = [27, 31, 29, 29, 32, 23, 29, 28, 30, 28, 31, 35, 34, 32, 30, 29, 39, 37, 33, 29]
    data = np.array([row_1, row_2, row_3]).T

    consistency = intraclass_correlation(data, "twoway")  # High consistency
    assert round(consistency.value, 3) == 0.695

    agreement = intraclass_correlation(data, "twoway", "agreement")  # Low agreement
    assert round(agreement.value, 3) == 0.108


@pytest.mark.parametrize(
    ("r0", "Fvalue", "df2", "pvalue"),
    [(0, 1.82677165354331, 38, 0.0562012735474976), (0.3, 1.23563151117874, 39.9972903255617, 0.279130823820235)],
)
def test_agreement_average_matches_irr(anxiety, r0, Fvalue, df2, pvalue):
    # Values from irr 0.85: icc(anxiety, "twoway", "agreement", "average", r0 = r0). The interval does not depend on r0.
    icc = intraclass_correlation(anxiety, "twoway", "agreement", "average", r0=r0)
    assert icc.value == pytest.approx(0.425498753117207)
    assert icc.Fvalue == pytest.approx(Fvalue)
    assert icc.df2 == pytest.approx(df2)
    assert icc.pvalue == pytest.approx(pvalue)
    assert icc.lower_bound == pytest.approx(-0.137308090502411)
    assert icc.upper_bound == pytest.approx(0.746325723570516)


def test_agreement_single_r0_matches_irr(anxiety):
    # Values from irr 0.85: icc(anxiety, "twoway", "agreement", r0 = 0.3).
    icc = intraclass_correlation(anxiety, "twoway", "agreement", r0=0.3)
    assert icc.Fvalue == pytest.approx(0.750142126208073)
    assert icc.df2 == pytest.approx(38.8321023201654)
    assert icc.pvalue == pytest.approx(0.745820884360429)
    assert icc.lower_bound == pytest.approx(-0.0389106260931603)
    assert icc.upper_bound == pytest.approx(0.493573945972123)


def test_agreement_average_warns_on_inverted_interval():
    # Dataset 9 of the irr comparison corpus; irr 0.85 returns the same inverted interval.
    ratings = json.loads((DATA / "irr_comparison_corpus.json").read_text())["icc"][8]
    with pytest.warns(RuntimeWarning, match=r"interval of ICC\(A,2\) is inverted"):
        icc = intraclass_correlation(ratings, "twoway", "agreement", "average")
    assert icc.lower_bound > icc.upper_bound


def test_agreement_average_does_not_warn_on_valid_interval(anxiety):
    # pytest turns warnings into errors, so any warning fails this test.
    icc = intraclass_correlation(anxiety, "twoway", "agreement", "average")
    assert icc.lower_bound < icc.upper_bound
