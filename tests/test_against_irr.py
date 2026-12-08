"""Compare pyirr with the results of R's irr package saved in tests/data/irr_reference.json.

scripts/compare_with_irr/update_reference.fish recomputes the reference file. Each case id here names the
irr call with the same id in scripts/compare_with_irr/run_irr.R.
"""

import ast
import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pyirr as p

DATA = Path(__file__).parent / "data"
REFERENCE = json.loads((DATA / "irr_reference.json").read_text())
CORPUS = json.loads((DATA / "irr_comparison_corpus.json").read_text())

# Cases where pyirr deliberately gives a different result from irr, with the reason.
KNOWN_DIFFERENCES = {
    f"kripp.alpha anxiety {level}": (
        "irr weights each pair of ratings 1 instead of 1/(m - 1) for complete data with three or more raters; "
        "pyirr follows Krippendorff (2011). See the README."
    )
    for level in ("nominal", "ordinal", "interval", "ratio")
}
# Fields pyirr deliberately computes differently from irr, by case-name fragment, with the reason. The other fields of
# these cases are still compared.
KNOWN_FIELD_DIFFERENCES = {
    "twoway agreement average": (
        {"lbound", "ubound"},
        "irr computes the degrees of freedom of the interval with Table 7 of McGraw and Wong (1996); pyirr uses "
        "the c and d of their correction (Psychological Methods 1(4), 390). test_icc.py and test_tajima_audit.py "
        "check the interval.",
    )
}

anxiety, diagnoses, video, vision, nmm, gonio = (
    p.read_data(name) for name in ("anxiety", "diagnoses", "video", "vision", "nmm", "gonio")
)
photo = p.read_data("photo")
median_split = (anxiety >= anxiety.median()).astype(int)
rho_ties = [[1, 2, 1], [1, 1, 3], [2, 4, 2], [3, 3, 5], [4, 6, 4], [5, 5, 6]]
rho_perfect_ties = [[1, 1, 1], [2, 2, 1], [3, 3, 4], [4, 4, 3], [5, 5, 6], [6, 6, 5]]
cor_perfect = [[1, 1, 1, 2], [2, 2, 2, 1], [3, 3, 3, 4], [4, 4, 4, 3], [5, 5, 5, 6], [6, 6, 6, 5]]
ICC_SETTINGS = [
    ("oneway", "consistency", "single"),
    ("oneway", "consistency", "average"),
    ("twoway", "consistency", "single"),
    ("twoway", "consistency", "average"),
    ("twoway", "agreement", "single"),
    ("twoway", "agreement", "average"),
]

CASES: dict[str, Callable[[], Any]] = {
    "agree video": lambda: p.agree(video),
    "agree video tol1": lambda: p.agree(video, tolerance=1),
    "agree diagnoses": lambda: p.agree(diagnoses, numeric=False),
    "agree perfect disagreement": lambda: p.agree([["a", "b"], ["b", "a"], ["a", "c"]], numeric=False),
    "bhapkar vision": lambda: p.bhapkar(vision),
    "finn video oneway": lambda: p.finn(video, 6, model="oneway"),
    "finn video twoway": lambda: p.finn(video, 6, model="twoway"),
    "iota anxiety": lambda: p.iota([anxiety]),
    "iota diagnoses": lambda: p.iota([diagnoses], "nominal"),
    "iota photo": lambda: p.iota(photo),
    "iota photo standardized": lambda: p.iota(photo, standardize=True),
    "kappa2 anxiety squared": lambda: p.kappa2(anxiety.iloc[:, :2], "squared"),
    "kappa2 anxiety equal": lambda: p.kappa2(anxiety.iloc[:, :2], "equal"),
    "kappa2 anxiety unweighted": lambda: p.kappa2(anxiety.iloc[:, :2], "unweighted"),
    "kappa2 diagnoses 2:3": lambda: p.kappa2(diagnoses.iloc[:, 1:3], "unweighted"),
    "kappa2 diagnoses 5:6": lambda: p.kappa2(diagnoses.iloc[:, 4:6], "unweighted"),
    "kappa2 vision": lambda: p.kappa2(vision, "unweighted"),
    "kappam.fleiss diagnoses": lambda: p.kappam_fleiss(diagnoses),
    "kappam.fleiss diagnoses exact": lambda: p.kappam_fleiss(diagnoses, exact=True),
    "kappam.fleiss diagnoses detail": lambda: p.kappam_fleiss(diagnoses, detail=True),
    "kappam.fleiss anxiety detail": lambda: p.kappam_fleiss(anxiety, detail=True),
    "kappam.light diagnoses": lambda: p.kappam_light(diagnoses),
    "kappam.light anxiety": lambda: p.kappam_light(anxiety),
    "kendall anxiety": lambda: p.kendall(anxiety),
    "kendall anxiety correct": lambda: p.kendall(anxiety, True),
    "kendall video correct": lambda: p.kendall(video, True),
    "maxwell median split": lambda: p.maxwell(median_split.iloc[:, :2]),
    "meancor anxiety": lambda: p.meancor(anxiety),
    "meancor video nofisher": lambda: p.meancor(video, fisher=False),
    "meancor perfect": lambda: p.meancor(cor_perfect),
    "meanrho anxiety": lambda: p.meanrho(anxiety),
    "meanrho video nofisher": lambda: p.meanrho(video, fisher=False),
    "meanrho ties": lambda: p.meanrho(rho_ties),
    "meanrho perfect and ties": lambda: p.meanrho(rho_perfect_ties),
    "N.cohen.kappa": lambda: p.N_cohen_kappa(0.5, 0.5, 0.7, 0.85),
    "N2.cohen.kappa 3": lambda: p.N2_cohen_kappa([0.2, 0.25, 0.55], k1=0.6, k0=0.4),
    "N2.cohen.kappa 6": lambda: p.N2_cohen_kappa([0.2, 0.05, 0.2, 0.05, 0.2, 0.3], k1=0.5, k0=0.1),
    "N2.cohen.kappa 10": lambda: p.N2_cohen_kappa([0.1] * 10, k1=0.6, k0=0.4),
    "N2.cohen.kappa power below alpha": lambda: p.N2_cohen_kappa(
        [0.2, 0.25, 0.55], k1=0.6, k0=0.4, alpha=0.5, power=0.3
    ),
    "rater.bias vision": lambda: p.rater_bias(vision),
    "relInterIntra gonio": lambda: p.rel_inter_intra(gonio, nraters=2),
    "robinson anxiety": lambda: p.robinson(anxiety),
    "robinson video": lambda: p.robinson(video),
    "stuart.maxwell.mh vision": lambda: p.stuart_maxwell_mh(vision),
}
for _name, _data in (("anxiety", anxiety), ("video", video)):
    for _m, _t, _u in ICC_SETTINGS:
        CASES[f"icc {_name} {_m} {_t} {_u}"] = lambda d=_data, m=_m, t=_t, u=_u: p.intraclass_correlation(d, m, t, u)
        if _t == "agreement":
            CASES[f"icc {_name} {_m} {_t} {_u} r0=0.3"] = lambda d=_data, m=_m, t=_t, u=_u: p.intraclass_correlation(
                d, m, t, u, r0=0.3
            )
for _level in ("nominal", "ordinal", "interval", "ratio"):
    CASES[f"kripp.alpha nmm {_level}"] = lambda m=_level: p.kripp_alpha(nmm, m)
    CASES[f"kripp.alpha anxiety {_level}"] = lambda m=_level: p.kripp_alpha(anxiety, m)
for _i, _units in enumerate(CORPUS["icc"], 1):
    for _m, _t, _u in ICC_SETTINGS:
        CASES[f"corpus icc {_i} {_m} {_t} {_u}"] = lambda x=_units, m=_m, t=_t, u=_u: p.intraclass_correlation(
            pd.DataFrame(x, dtype=float), m, t, u
        )
for _i, _units in enumerate(CORPUS["fleiss"], 1):
    CASES[f"corpus fleiss {_i}"] = lambda x=_units: p.kappam_fleiss(pd.DataFrame(x))
for _i, _units in enumerate(CORPUS["cohen"], 1):
    for _w in ("unweighted", "equal", "squared"):
        CASES[f"corpus kappa2 {_i} {_w}"] = lambda x=_units, w=_w: p.kappa2(pd.DataFrame(x), w)

DEPRECATIONS = (DeprecationWarning, PendingDeprecationWarning, FutureWarning)
ATTRIBUTES = {
    "value": "value",
    "statistic": "statistic",
    "p.value": "pvalue",
    "subjects": "subjects",
    "raters": "raters",
    "Fvalue": "Fvalue",
    "df1": "df1",
    "df2": "df2",
    "lbound": "lower_bound",
    "ubound": "upper_bound",
}
# rel_inter_intra's detail names, in irr's order where pyirr returns a pair (parts a and b).
REL_INTER_INTRA = {
    "rhohat_inter_random": ["rhohat.inter.random"],
    "rhohat_intra_random": ["rhohat.intra.random"],
    "rhohat_inter_fixed": ["rhohat.inter.fixed"],
    "rhohat_intra_fixed": ["rhohat.intra.fixed"],
    "rhohat_intra_random_part": ["rhohat.intra.random.part.a", "rhohat.intra.random.part.b"],
    "rhohat_intra_fixed_part": ["rhohat.intra.fixed.part.a", "rhohat.intra.fixed.part.b"],
    "F_inter": ["Finter"],
    "F_intra": ["Fintra"],
    "F_intra_part": ["Fintra.a", "Fintra.b"],
    "F_inter_p": ["pvalue.Finter"],
    "F_intra_p": ["pvalue.Fintra"],
    "F_intra_part_p": ["pvalue.Fintra.a", "pvalue.Fintra.b"],
    "lowinter_random": ["lowinter.random"],
    "lowinter_fixed": ["lowinter.fixed"],
    "low_intra": ["lowintra"],
    "low_intra_part": ["lowintra.a", "lowintra.b"],
    "SEMintra": ["SEMintra"],
    "SEMintra_part": ["SEMintra.part.a", "SEMintra.part.b"],
    "SEMinter_random": ["SEMinter.random"],
    "SEMinter_fixed": ["SEMinter.fixed"],
}


def as_number(value: Any) -> float:
    """irr's NA and NaN are both 'no value'; pyirr returns NaN for both."""
    return math.nan if value in (None, "NA", "NaN") else float(value)


def assert_close(name: str, got: Any, expected: Any, rel: float = 1e-6) -> None:
    got, expected = as_number(got), as_number(expected)
    if math.isnan(expected):
        assert math.isnan(got), f"{name}: pyirr {got}, irr NA"
    else:
        assert got == pytest.approx(expected, rel=rel, abs=1e-12), f"{name}: pyirr {got}, irr {expected}"


def check_rel_inter_intra(result: Any, expected: dict[str, dict[str, float]]) -> None:
    irr_values = {name: value for group in expected.values() for name, value in group.items()}
    detail = ast.literal_eval(result.detail.replace("array(", "("))
    for group in detail.values():
        for name, value in group.items():
            for irr_name, got in zip(REL_INTER_INTRA[name], np.atleast_1d(value), strict=True):
                # NOTE: pyirr rounds this detail to 4 decimals, so compare at that precision.
                assert abs(got - irr_values[irr_name]) <= 0.5e-4, f"{irr_name}: pyirr {got}, irr {irr_values[irr_name]}"


def params() -> list[Any]:
    out = []
    for case_id in CASES:
        marks = []
        if case_id in KNOWN_DIFFERENCES:
            marks.append(pytest.mark.xfail(reason=KNOWN_DIFFERENCES[case_id], strict=True))
        out.append(pytest.param(case_id, id=case_id, marks=marks))
    return out


def test_every_irr_case_is_compared():
    assert set(CASES) == set(REFERENCE["results"])


@pytest.mark.parametrize("case_id", params())
def test_matches_irr(case_id: str) -> None:
    expected = REFERENCE["results"][case_id]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = CASES[case_id]()

    # Warnings are recorded because irr's NA cases warn too, but a deprecation must still fail the suite.
    deprecations = [str(w.message) for w in caught if issubclass(w.category, DEPRECATIONS)]
    assert not deprecations, deprecations
    if "r_warning" in expected and "Power is less than Alpha" in expected["r_warning"]:
        assert any("Power is less than Alpha" in str(w.message) for w in caught)

    if case_id.startswith("relInterIntra"):
        check_rel_inter_intra(result, expected["value"])
        return
    if isinstance(result, int | float):
        assert_close("value", result, expected["value"])
        return

    skipped = {
        name for fragment, (names, _) in KNOWN_FIELD_DIFFERENCES.items() if fragment in case_id for name in names
    }
    for irr_name, attribute in ATTRIBUTES.items():
        if irr_name in expected and irr_name not in skipped:
            assert_close(attribute, getattr(result, attribute), expected[irr_name])
    if "error" in expected:
        assert result.error == expected["error"]
    if "detail" in expected:
        assert list(map(str, result.detail.index)) == expected["detail"]["rows"]
        np.testing.assert_allclose(
            result.detail.to_numpy(dtype=float), np.array(expected["detail"]["values"], dtype=float), rtol=1e-6
        )
