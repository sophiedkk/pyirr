from pyirr import iota


def test_iota(diagnoses):
    iota_result = iota([diagnoses], "nominal")

    assert iota_result.subjects == 30
    assert iota_result.raters == 6
    assert round(iota_result.value, 3) == 0.442


def test_iota_standardized(photo):
    # Values from irr 0.85's iota help page example, which this data reproduces.
    iota_result = iota(photo, "quantitative")
    assert round(iota_result.value, 3) == 0.755

    iota_standardized = iota(photo, "quantitative", standardize=True)
    assert round(iota_standardized.value, 3) == 0.745
