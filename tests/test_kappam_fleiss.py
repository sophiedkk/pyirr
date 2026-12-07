import numpy as np
import pytest

from pyirr import kappam_fleiss


def test_kappam_fleiss(diagnoses):
    kappam = kappam_fleiss(diagnoses)

    assert kappam.subjects == 30
    assert kappam.raters == 6
    assert round(kappam.value, 3) == 0.430
    assert round(kappam.statistic, 1) == 17.7
    assert round(kappam.pvalue, 3) == 0.000


def test_kappam_fleiss_exact(diagnoses):
    kappam = kappam_fleiss(diagnoses, exact=True)
    assert round(kappam.value, 3) == 0.442


def test_kappam_fleiss_detail(diagnoses):
    kappam = kappam_fleiss(diagnoses, detail=True)
    expected = [0.245, 0.245, 0.520, 0.471, 0.566]

    assert list(kappam.detail.Kappa) == expected


def test_kappam_fleiss_drops_units_with_missing_ratings(anxiety, diagnoses):
    # Values from irr 0.85 with one rating set to NA.
    anxiety = anxiety.astype(float)
    anxiety.iloc[3, 1] = np.nan
    result = kappam_fleiss(anxiety)
    assert result.subjects == 19
    assert result.value == pytest.approx(-0.0681818181818182)
    assert result.statistic == pytest.approx(-0.997292252418865)
    assert result.pvalue == pytest.approx(0.31862267325321)

    diagnoses = diagnoses.copy()
    diagnoses.iloc[2, 0] = np.nan
    assert kappam_fleiss(diagnoses).value == pytest.approx(0.434555508294343)
    assert kappam_fleiss(diagnoses, exact=True).value == pytest.approx(0.445989197839568)
