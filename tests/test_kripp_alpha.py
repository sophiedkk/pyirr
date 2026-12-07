import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pyirr import kripp_alpha, read_data

METHODS = ["nominal", "ordinal", "interval", "ratio"]
AUDIT_FILE = Path(__file__).parent / "data" / "krippendorff_alpha_audit.json.gz"
AUDIT_CASES = json.loads(gzip.decompress(AUDIT_FILE.read_bytes()))


def as_array(units):
    return np.array([[np.nan if v is None else v for v in unit] for unit in units], dtype=float)


def test_kripp_alpha():
    # fmt: off
    nmm = np.array([1, 1, np.nan, 1, 2, 2, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 2, 3, 4, 4, 4, 4, 4,
                    1, 1, 2, 1, 2, 2, 2, 2, np.nan, 5, 5, 5, np.nan, np.nan, 1, 1, np.nan, np.nan, 3, np.nan])
    # fmt: on
    nmm = nmm.reshape((-1, 4))

    kripp_nominal = kripp_alpha(nmm, method="nominal")
    assert kripp_nominal.subjects == 12
    assert kripp_nominal.raters == 4
    assert round(kripp_nominal.value, 3) == 0.743

    kripp_ordinal = kripp_alpha(nmm, method="ordinal")
    assert round(kripp_ordinal.value, 3) == 0.815

    kripp_interval = kripp_alpha(nmm, method="interval")
    assert round(kripp_interval.value, 3) == 0.849

    kripp_ratio = kripp_alpha(nmm, method="ratio")
    assert round(kripp_ratio.value, 3) == 0.797


def test_complete_data_three_raters():
    # Worked by hand from Krippendorff (2011). Each pair in a unit of 3 counts 1/2. Units (1,1,2) and (1,2,2) give
    # o_11 = o_22 = 1 and o_12 = 2; units (1,1,1) and (2,2,2) add 3 to o_11 and o_22. So n_1 = n_2 = 6, n = 12.
    ratings = [[1, 1, 2], [1, 2, 2], [1, 1, 1], [2, 2, 2]]
    assert kripp_alpha(ratings, "nominal").value == pytest.approx(1 - 11 * 2 / 36)


@pytest.mark.parametrize("n_categories", [2, 3, 6, 7, 8])
def test_category_counts_match_two_rater_formula(n_categories):
    # With two raters and complete data, sum_{c<k} o_ck is the number of units where the raters disagree.
    rng = np.random.default_rng(n_categories)
    ratings = rng.integers(1, n_categories + 1, size=(40, 2)).astype(float)
    ratings[:20, 1] = ratings[:20, 0]
    n_c = np.unique(ratings, return_counts=True)[1]
    n = n_c.sum()
    disagreements = np.sum(ratings[:, 0] != ratings[:, 1])
    expected = (n**2 - np.sum(n_c**2)) / 2
    assert kripp_alpha(ratings, "nominal").value == pytest.approx(1 - (n - 1) * disagreements / expected)


def test_pair_order_with_five_categories():
    # o_24 = 2 and o_34 = 1, so pairing these cells with each other's squared difference changes interval alpha.
    ratings = [[2, 4], [2, 4], [3, 4], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
    n_c = dict(zip(*np.unique(ratings, return_counts=True), strict=True))
    n = sum(n_c.values())
    expected = sum(n_c[c] * n_c[k] * (c - k) ** 2 for c in range(1, 6) for k in range(c + 1, 6))
    observed = 2 * (2 - 4) ** 2 + 1 * (3 - 4) ** 2
    assert kripp_alpha(ratings, "interval").value == pytest.approx(1 - (n - 1) * observed / expected)


def test_single_category_is_undefined():
    assert math.isnan(kripp_alpha([[1, 1], [1, 1], [1, np.nan]]).value)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="method must be one of"):
        kripp_alpha([[1, 2], [2, 2]], method="cardinal")


@pytest.mark.parametrize("case", AUDIT_CASES, ids=lambda case: str(case["id"]))
def test_audit_corpus(case):
    ratings = as_array(case["units"])
    for method in METHODS:
        reference = case["alpha"][method]
        value = kripp_alpha(ratings, method).value
        if reference is None:
            assert math.isnan(value), method
        else:
            assert value == pytest.approx(reference, rel=1e-9, abs=1e-12), method


# Exact alpha for irr's example datasets, from Tajima's replication package (outputs/posthoc.json, "real").
IRR_DATASETS = [
    ("diagnoses", "nominal", 0.43340982828202895),
    ("anxiety", "ordinal", 0.22838694529232215),
    ("anxiety", "interval", 0.1700986078886311),
    ("video", "interval", 0.10887690044139284),
    ("video", "ordinal", 0.1194629355687048),
]


@pytest.mark.parametrize(("name", "method", "exact"), IRR_DATASETS)
def test_irr_example_datasets(name, method, exact):
    ratings = read_data(name)
    if name == "diagnoses":  # labels such as "4. Neurosis"; Tajima used the category numbers
        ratings = ratings.apply(lambda column: column.str.split(".").str[0].astype(int))
    assert kripp_alpha(ratings, method).value == pytest.approx(exact, rel=1e-9, abs=1e-12)
