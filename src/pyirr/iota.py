from typing import Literal

import numpy as np
import pandas as pd

from ._checks import categories, check_choice
from ._types import Ratings
from .IRR_result import IRR_result


def iota(
    ratings: list[Ratings], scale_data: Literal["quantitative", "nominal"] = "quantitative", standardize: bool = False
) -> IRR_result:
    """Computes iota as an index of interrater agreement of quantitative or nominal multivariate observations.

    Parameters
    ----------
    ratings: list
        list with subjects * raters array or dataframe
    scale_data: {"quantitative", "nominal"}
        a character string specifying if the data is '"quantitative"' (default) or '"nominal"'.
    standardize: bool
       a logical indicating whether quantitative data should be z-standardized within each variable before the
       computation of iota.

    Returns
    -------
    IRR_result
        Returns iota as an IRR_result dataclass.
    """
    check_choice("scale_data", scale_data, ("quantitative", "nominal"))

    detail = None
    frames = [pd.DataFrame(rating).dropna() for rating in ratings]

    ns = frames[0].shape[0]
    nr = frames[0].shape[1]

    nvar = len(frames)  # number of variables

    if scale_data == "quantitative":
        if standardize:
            for i, rating in enumerate(frames):
                x = np.ravel(rating)
                frames[i] = (rating - x.mean()) / x.std()
            detail = "Variables have been z-standardized before the computation"
        ratinglist = [np.array(rating) for rating in frames]  # Take original as new rating-structure
    else:  # nominal
        ratinglist = []
        dummyn = 0
        for rating in frames:
            # How many levels were used?
            levels = categories(rating)

            for level in levels:
                # Build new rating-structure
                ratinglist.append(np.zeros((ns, nr)))
                ratinglist[dummyn][(rating == level).to_numpy()] = 1 / np.sqrt(2)
                dummyn += 1

    # Compute coefficient
    doSS, deSS = 0, 0

    for rating in ratinglist:
        SSt = np.cov(rating.ravel()) * (ns * nr - 1)
        SSw = np.sum(np.apply_along_axis(np.cov, 1, rating) / ns) * ns * (nr - 1)
        SSc = np.cov(np.mean(rating, 0)) * ns * (nr - 1)

        doSS = doSS + SSw
        deSS = deSS + ((nr - 1) * SSt + SSc)

    coeff = 1 - (nr * doSS) / deSS

    return IRR_result(f"iota for {scale_data} ({nvar} variable(s))", ns, nr, "iota", float(coeff), detail=detail)
