import numpy as np
import pytest

from pyirr import kappam_light


def test_kappam_light(diagnoses):
    kappam = kappam_light(diagnoses)

    assert kappam.subjects == 30
    assert kappam.raters == 6
    assert round(kappam.value, 3) == 0.459
    assert round(kappam.statistic, 2) == 2.31
    assert round(kappam.pvalue, 4) == 0.0211


def test_kappam_light_counts_only_complete_units(diagnoses):
    # Values from irr 0.85 with one rating set to NA.
    diagnoses = diagnoses.copy()
    diagnoses.iloc[2, 0] = np.nan
    result = kappam_light(diagnoses)
    assert result.subjects == 29
    assert result.value == pytest.approx(0.464404021782081)
    assert result.statistic == pytest.approx(2.14315121537529)
    assert result.pvalue == pytest.approx(0.0321009581086256)
