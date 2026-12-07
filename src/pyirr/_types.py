from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

Ratings: TypeAlias = pd.DataFrame | np.ndarray | Sequence[Sequence[Any]]
"""A subjects * raters table: a DataFrame, a 2-D NumPy array, or a list of rows."""
