from typing import Any

import numpy as np
from scipy.stats import norm

from ._correlation import r_cor
from ._types import Ratings
from .IRR_result import IRR_result


def meanrho(ratings: Ratings, fisher: bool = True) -> IRR_result:
    """Computes the mean of bivariate Spearman's rho rank correlations between raters as an index of the interrater
    reliability of ordinal data.

    Parameters
    ----------
    ratings: array_like
        subjects * raters array or dataframe
    fisher: bool
        a boolean indicating whether the correlation coefficients should be Fisher z-standardized before averaging.

    Returns
    -------
    IRR_result
        Returns correlation as an IRR_result dataclass.
    """
    ratings = np.array(ratings)  # make sure ratings is not a list or DataFrame

    ratings = ratings[~np.isnan(ratings).any(axis=1)]  # drop nans

    ns = ratings.shape[0]
    nr = ratings.shape[1]

    # irr warns when any rater gives the same value to two subjects.
    ties = any(len(np.unique(column)) < ns for column in ratings.T)

    r = []
    for i in range(nr - 1):
        for j in range(i + 1, nr):
            r.append(r_cor(ratings[:, i], ratings[:, j], "spearman"))

    r = np.array(r)
    delr = 0

    if fisher:
        delr = len(r) - len(r[(r < 1) & (r > -1)])
        # Eliminate perfect correlations (r=1, r=-1)
        r = r[(r < 1) & (r > -1)]

        rz = 0.5 * np.log((1 + r) / (1 - r))
        mrz = np.mean(rz)

        coeff = (np.exp(2 * mrz) - 1) / (np.exp(2 * mrz) + 1)
        SE = np.sqrt(1 / (ns - 3))

        u = float(coeff / SE)
        pvalue = float(2 * (1 - norm.cdf(np.abs(u))))
        fisher_test: dict[str, Any] = {"statistic": u, "stat_name": "z", "pvalue": pvalue}

    else:
        coeff = np.mean(r)
        fisher_test = {}

    result: dict[str, Any] = {
        "method": "Mean of bivariate rank correlations Rho",
        "subjects": ns,
        "raters": nr,
        "irr_name": "Rho",
        "value": float(coeff),
        **fisher_test,
    }
    if delr > 0:
        error = "perfect correlation was" if delr == 1 else "perfect correlations were"
        result["error"] = f"{delr} {error} dropped before averaging"
        if ties:
            result["error"] += " \n Coefficient may be incorrect due to ties"
    elif ties:
        result["error"] = "Coefficient may be incorrect due to ties"

    return IRR_result(**result)
