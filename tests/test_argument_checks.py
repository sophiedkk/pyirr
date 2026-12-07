import pandas as pd
import pytest

from pyirr import bhapkar, intraclass_correlation, iota, kappa2, kappam_fleiss, kappam_light, kripp_alpha

MIXED = pd.DataFrame({"r1": ["1", "10", "1", "10"], "r2": [1, 10, 10, 1]})


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [({"model": "two-way"}, "model"), ({"mtype": "absolute"}, "mtype"), ({"unit": "mean"}, "unit")],
)
def test_icc_rejects_unknown_option(anxiety, kwargs, name):
    with pytest.raises(ValueError, match=f"{name} must be one of"):
        intraclass_correlation(anxiety, **kwargs)


def test_kappa2_rejects_unknown_weight(anxiety):
    with pytest.raises(ValueError, match="weight must be one of 'unweighted', 'equal', 'squared', got 'quadratic'"):
        kappa2(anxiety.iloc[:, :2], "quadratic")


def test_iota_rejects_unknown_scale(anxiety):
    with pytest.raises(ValueError, match="scale_data must be one of"):
        iota([anxiety], "interval")


def test_kripp_alpha_rejects_non_string_method(anxiety):
    with pytest.raises(ValueError, match="method must be one of"):
        kripp_alpha(anxiety, method=None)


@pytest.mark.parametrize(
    "call",
    [
        lambda: kappa2(MIXED, "unweighted"),
        lambda: kappam_fleiss(MIXED),
        lambda: kappam_light(MIXED),
        lambda: bhapkar(MIXED),
        lambda: iota([MIXED], "nominal"),
    ],
    ids=["kappa2", "kappam_fleiss", "kappam_light", "bhapkar", "iota"],
)
def test_mixed_text_and_number_labels_raise(call):
    with pytest.raises(ValueError, match="ratings mix text and numbers"):
        call()
