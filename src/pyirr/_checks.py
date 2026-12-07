from collections.abc import Collection

import numpy as np
from numpy.typing import ArrayLike


def check_choice(name: str, value: object, allowed: Collection[str]) -> None:
    """Raise ValueError when a string option is not one of the allowed values."""
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}, got {value!r}")


def categories(ratings: ArrayLike) -> np.ndarray:
    """The sorted distinct ratings, with a clear error when text and numbers are mixed."""
    try:
        return np.unique(ratings)
    except TypeError as err:
        raise ValueError(
            "ratings mix text and numbers, which cannot be sorted into one set of categories. "
            "Convert them to one type first, for example with ratings.astype(str)."
        ) from err
