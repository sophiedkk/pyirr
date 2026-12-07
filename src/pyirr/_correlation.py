import numpy as np
from scipy.stats import rankdata


def _mean(values: np.ndarray) -> float:
    mean = values.sum() / len(values)
    return float(mean + (values - mean).sum() / len(values))


def r_cor(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """Correlation computed in the order R's cor() uses, so that a perfect correlation comes out as exactly 1."""
    # NOTE: follows R's src/library/stats/src/cov.c (two-pass mean, cov / (sd * sd), clamped to [-1, 1]).
    # scipy.stats.pearsonr returns 0.9999999999999998 for identical columns, which irr would drop as perfect.
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    n1 = len(x) - 1
    dx = x - _mean(x)
    dy = y - _mean(y)
    r = (dx @ dy / n1) / (np.sqrt(dx @ dx / n1) * np.sqrt(dy @ dy / n1))
    return float(np.clip(r, -1, 1))
