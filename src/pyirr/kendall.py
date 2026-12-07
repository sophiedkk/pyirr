import numpy as np
import pandas as pd
from scipy.stats import chi2

from ._types import Ratings
from .IRR_result import IRR_result


def kendall(ratings: Ratings, correct: bool = False) -> IRR_result:
    """Computes Kendall's coefficient of concordance as an index of interrater reliability of ordinal data. The
    coefficient could be corrected for ties within raters.

    Parameters
    ----------
    ratings: array_like
        subjects * raters array or dataframe
    correct: bool
        a logical indicating whether the coefficient should be corrected for ties within raters.

    Returns
    -------
    IRR_result
        Returns Kendall's coefficient of concordance as an IRR_result dataclass.

    """
    ratings = pd.DataFrame(ratings).dropna()  # irr omits units with a missing rating
    ns = ratings.shape[0]
    nr = ratings.shape[1]

    error = None
    if correct:
        ratings_rank = ratings.rank()

        Tj = 0
        for col in ratings_rank:
            rater = ratings_rank[col].value_counts()
            ties = rater[rater > 1]
            Tj += np.sum(ties**3 - ties)

        coeff = (12 * np.cov(np.sum(ratings_rank, axis=1)) * (ns - 1)) / (nr**2 * (ns**3 - ns) - nr * Tj)
    else:
        # irr warns when any rater gives the same value to two subjects.
        if (ratings.nunique() < ns).any():
            error = "Coefficient may be incorrect due to ties"

        ratings_rank = ratings.rank()

        coeff = 12 * np.cov(np.sum(ratings_rank, axis=1)) * (ns - 1) / (nr**2 * (ns**3 - ns))

    coeff = float(coeff)
    Xvalue = nr * (ns - 1) * coeff
    df1 = ns - 1
    pvalue = float(1 - chi2.cdf(Xvalue, df1))

    method = "Kendall's coefficient of concordance"
    name = "Wt" if correct else "W"
    return IRR_result(method, ns, nr, name, coeff, Xvalue, f"Chisq ({df1})", pvalue, error=error)
