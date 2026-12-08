"""Check pyirr against the exact reference values and metamorphic relations of Tajima's audit.

Data: Hiroyuki Tajima, replication package of "Same Ratings, Different Reliability",
<https://doi.org/10.5281/zenodo.24909449>, CC BY 4.0. See tests/data/README.md.
"""

import gzip
import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyirr import intraclass_correlation, kappa2, kappam_fleiss, kripp_alpha

DATA = Path(__file__).parent / "data"
KAPPA_ICC = json.loads(gzip.decompress((DATA / "tajima_audit_kappa_icc.json.gz").read_bytes()))
ALPHA = json.loads(gzip.decompress((DATA / "krippendorff_alpha_audit.json.gz").read_bytes()))

# NOTE: Tajima's study counts a value as matching the exact reference when it is within 1e-9 (SAP v1,
# "match <= 1e-9"); the same bound applies to the metamorphic relations.
TOLERANCE = 1e-9
# NOTE: Study 3 of the audit counts a confidence bound as matching within 1e-6 (SAP v3, "Classification"),
# because its reference computes F quantiles numerically.
CI_TOLERANCE = 1e-6
ICC_CI = [case for case in KAPPA_ICC if "reference_ci" in case]

KAPPA2_WEIGHTS = {"None": "unweighted", "linear": "equal", "quadratic": "squared"}
ICC_FORMS = {
    "ICC1": ("oneway", "consistency", "single"),
    "ICC2": ("twoway", "agreement", "single"),
    "ICC3": ("twoway", "consistency", "single"),
    "ICC1k": ("oneway", "consistency", "average"),
    "ICC2k": ("twoway", "agreement", "average"),
    "ICC3k": ("twoway", "consistency", "average"),
}
ALPHA_METHODS = ("nominal", "ordinal", "interval", "ratio")
Units = list[list[Any]]


def coefficients(family: str, units: Units) -> dict[str, float]:
    """Every coefficient Tajima's study computes for a dataset, keyed as in the reference file."""
    # NOTE: undefined values (0/0) give NaN, as in irr; R stays silent where NumPy warns, so only that warning is
    # ignored. Deprecations and every other warning still fail the test.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _coefficients(family, units)


def _coefficients(family: str, units: Units) -> dict[str, float]:
    if family == "cohen":
        ratings = np.array(units, dtype=object)
        return {key: kappa2(ratings, weight).value for key, weight in KAPPA2_WEIGHTS.items()}
    if family == "fleiss":
        return {"fleiss": kappam_fleiss(np.array(units, dtype=object)).value}
    if family == "icc":
        ratings = np.array(units, dtype=float)
        return {key: intraclass_correlation(ratings, *form).value for key, form in ICC_FORMS.items()}
    ratings = np.array([[np.nan if v is None else v for v in unit] for unit in units], dtype=float)
    return {method: kripp_alpha(ratings, method).value for method in ALPHA_METHODS}


def same(a: float, b: float | None) -> bool:
    if b is None or math.isnan(b):
        return math.isnan(a)
    return abs(a - b) <= TOLERANCE


def variants(family: str, units: Units) -> dict[str, tuple[Units, tuple[str, ...] | None]]:
    """Tajima's metamorphic variants (scripts/run_python.py) and the coefficients each must leave unchanged.

    None means every coefficient of the family.
    """
    out: dict[str, tuple[Units, tuple[str, ...] | None]] = {
        "MR1 rater order": ([list(reversed(unit)) for unit in units], None),
        "MR2 unit order": (list(reversed(units)), None),
    }
    labels = sorted({v for unit in units for v in unit if v is not None}, key=str)
    if family in ("cohen", "fleiss", "alpha") and len(labels) > 1 and all(isinstance(v, int) for v in labels):
        mapping = {c: 100 + 7 * i for i, c in enumerate(reversed(labels))}  # reverses the order: nominal only
        renamed = [[None if v is None else mapping[v] for v in unit] for unit in units]
        out["MR3 renaming"] = (renamed, ("None", "fleiss", "nominal"))
    if family == "alpha":
        out["MR4 empty unit"] = ([*units, [None] * len(units[0])], None)
        out["MR5a affine"] = ([[None if v is None else 2 * v + 3 for v in unit] for unit in units], ("interval",))
        out["MR5r rescale"] = ([[None if v is None else 2 * v for v in unit] for unit in units], ("ratio",))
    if family == "icc":
        out["MR5 affine"] = ([[2 * v + 3 for v in unit] for unit in units], None)
    return out


def check_relations(family: str, units: Units, compute: Callable[[str, Units], dict[str, float]]) -> list[str]:
    base = compute(family, units)
    failures = []
    for name, (changed, keys) in variants(family, units).items():
        result = compute(family, changed)
        for key in keys or base:
            if key in base and not same(result[key], base[key]):
                failures.append(f"{name} {key}: {base[key]} became {result[key]}")
    return failures


@pytest.mark.parametrize("case", KAPPA_ICC, ids=lambda case: f"{case['family']}-{case['id']}")
def test_reference_value(case):
    values = coefficients(case["family"], case["units"])
    assert values.keys() == case["reference"].keys()
    mismatches = {key: (values[key], ref) for key, ref in case["reference"].items() if not same(values[key], ref)}
    assert not mismatches, mismatches


@pytest.mark.parametrize("case", ICC_CI, ids=lambda case: f"icc-ci-{case['id']}")
def test_reference_confidence_interval(case):
    ratings = np.array(case["units"], dtype=float)
    mismatches = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # inverted intervals warn; the bounds are still compared
        for key, (lower, upper) in case["reference_ci"].items():
            icc = intraclass_correlation(ratings, *ICC_FORMS[key])
            if abs(icc.lower_bound - lower) > CI_TOLERANCE or abs(icc.upper_bound - upper) > CI_TOLERANCE:
                mismatches[key] = ((icc.lower_bound, icc.upper_bound), (lower, upper))
    assert not mismatches, mismatches


@pytest.mark.parametrize("case", KAPPA_ICC, ids=lambda case: f"{case['family']}-{case['id']}")
def test_metamorphic_relations(case):
    assert not check_relations(case["family"], case["units"], coefficients)


@pytest.mark.parametrize("case", ALPHA, ids=lambda case: f"alpha-{case['id']}")
def test_alpha_metamorphic_relations(case):
    assert not check_relations("alpha", case["units"], coefficients)


def test_relations_detect_a_change():
    def counts_units(family: str, units: Units) -> dict[str, float]:
        return {"nominal": float(len(units))}  # appending an empty unit changes this

    assert check_relations("alpha", [[1, 2], [2, 2]], counts_units) == ["MR4 empty unit nominal: 2.0 became 3.0"]
