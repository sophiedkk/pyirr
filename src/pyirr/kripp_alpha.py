from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._checks import check_choice
from ._types import Ratings
from .IRR_result import IRR_result

METHODS = ("nominal", "ordinal", "interval", "ratio")


def coincidence_matrix(array: ArrayLike) -> tuple[np.ndarray, float, np.ndarray]:
    """Coincidence matrix of a rater x unit array, with NaN for a missing rating.

    Returns the matrix, the number of pairable values and the sorted values (levels).
    """
    array = np.asarray(array, dtype=float)
    levx = np.unique(array[~np.isnan(array)])
    cm = np.zeros((len(levx), len(levx)))

    for unit in array.T:
        values = unit[~np.isnan(unit)]
        m_u = len(values)
        if m_u < 2:
            continue
        counts = np.bincount(np.searchsorted(levx, values), minlength=len(levx))
        # NOTE: Krippendorff (2011), "Computing Krippendorff's alpha-reliability": each ordered pair of
        # values in a unit counts 1 / (m_u - 1). R's irr weights pairs 1 when no value is missing, which is
        # wrong for three or more raters, so pyirr deviates from irr here.
        cm += (np.outer(counts, counts) - np.diag(counts)) / (m_u - 1)

    return cm, cm.sum(), levx


def _squared_difference(method: str, c: int, k: int, nc: np.ndarray, levx: np.ndarray) -> float:
    if method == "nominal":
        return 1.0
    if method == "ordinal":
        return (nc[c : k + 1].sum() - (nc[c] + nc[k]) / 2) ** 2
    if method == "interval":
        return (levx[c] - levx[k]) ** 2
    return ((levx[c] - levx[k]) / (levx[c] + levx[k])) ** 2  # ratio


def kripp_alpha(ratings: Ratings, method: Literal["nominal", "ordinal", "interval", "ratio"] = "nominal") -> IRR_result:
    """Calculates the alpha coefficient of reliability proposed by Krippendorff

    Parameters
    ----------
    ratings: array_like
        observation x rater array or dataframe, with NaN for a missing rating
    method: {"nominal", "ordinal", "interval", "ratio"}
        data level of x

    Returns
    -------
    IRR_result
        Returns Krippendorff's coefficient as an IRR_result dataclass. The value is NaN when alpha is undefined,
        which happens when the pairable values show no variation.

    """
    check_choice("method", method, METHODS)

    ratings = np.asarray(ratings, dtype=float).T
    cm, nmv, levx = coincidence_matrix(ratings)
    nc = cm.sum(axis=1)

    observed = 0.0
    expected = 0.0
    for k in range(1, len(levx)):
        for c in range(k):
            diff2 = _squared_difference(method, c, k, nc, levx)
            observed += cm[c, k] * diff2
            expected += nc[c] * nc[k] * diff2

    # NOTE: alpha = 1 - Do/De (Krippendorff 2011) has no value when De is 0. No spec says what to return; our own
    # design is NaN, so the result cannot be mistaken for perfect agreement. R's irr returns 1 for one category.
    value = np.nan if expected == 0 else 1 - (nmv - 1) * observed / expected

    return IRR_result(f"Krippendorff's alpha ({method})", ratings.shape[1], ratings.shape[0], "alpha", value)
