import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linprog
from scipy.stats import norm


def max_tau(Marg: np.ndarray, Kp: float) -> float:
    Kappa = Kp
    Mrg = Marg
    Dim = len(Mrg)
    PIe = np.sum(Mrg * Mrg)
    PI0 = Kappa + PIe * (1 - Kappa)

    if PI0 <= 0:
        raise Exception("Invalid set of inputs")

    Part1 = PI0 * (1 - PIe) ** 2
    Part3 = (PI0 * PIe - 2 * PIe + PI0) ** 2
    m = np.zeros((Dim, Dim))

    for ii in range(Dim):
        for jj in range(Dim):
            if ii == jj:
                m[ii, jj] = -1 * (1 - PI0) * 2 * Mrg[ii] * (2 * (1 - PIe) - (1 - PI0) * 2 * Mrg[ii])
            else:
                m[ii, jj] = (1 - PI0) ** 2 * (Mrg[ii] + Mrg[jj]) ** 2

    # Maximise sum(m * p) over joint distributions p with marginals Mrg and diagonal sum PI0, as irr does with
    # lpSolve::lp. The equality rows are: row sums, column sums, total and diagonal; p >= 0 is the bound.
    row_sums = np.kron(np.eye(Dim), np.ones(Dim))
    col_sums = np.tile(np.eye(Dim), Dim)
    A_eq = np.vstack([row_sums, col_sums, np.ones(Dim**2), np.eye(Dim).ravel()])
    b_eq = np.hstack([Mrg, Mrg, 1.0, PI0])

    solution = linprog(-m.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not solution.success:
        raise ValueError(f"No agreement table has these marginals and kappa {Kp}: {solution.message}")
    Part2 = -solution.fun

    TauSq = Part1 + Part2 - Part3
    if TauSq <= 0:
        raise Exception("Invalid set of inputs")
    Tau = np.sqrt(TauSq) / (1 - PIe) ** 2
    return Tau


def N2_cohen_kappa(
    mrg: ArrayLike, k1: float, k0: float, alpha: float = 0.05, power: float = 0.8, twosided: bool = False
) -> int:
    """Sample Size Calculation for Cohen's Kappa Statistic with more than one category

    Parameters
    ----------
    mrg: array-like
        a vector of marginal probabilities given by raters
    k1: float
        the true Cohen's Kappa statistic
    k0: float
        the value of Kappa under the null hypothesis
    alpha: float
        type I error of data
    power: float
        the desired power to detect the difference between true Kappa and hypothetical Kappa
    twosided: bool
        True if test is two-sided

    Returns
    -------
    int
        Sample size
    """

    mrg = np.array(mrg)

    if np.any(mrg < 0):
        raise Exception("At least one marginal probability is negative")
    if np.abs(k0) > 1:
        raise Exception("Invalid Value for Kappa under H0")
    if np.abs(k1) > 1:
        raise Exception("Invalid Value for Kappa under H1")
    if not np.abs(k1 - k0) > 0:
        raise Exception("Kappa under H0 must be different from H1")
    sides = 2 if twosided else 1
    if len(mrg) > 10:
        raise Exception("Valid only up to 10 categories")
    if len(mrg) <= 1:
        raise Exception("Valid only for greater than equal to 2 categories")
    if not np.sum(mrg) == 1:
        raise Exception("Sum of marginal probabilities is not 1")
    if alpha <= 0 or alpha >= 1:
        raise Exception("Alpha must be between 0 and 1")
    if power <= 0 or power >= 1:
        raise Exception("Power must be between 0 and 1")
    if not power - alpha > 0:
        warnings.warn("Power is less than Alpha", stacklevel=2)

    tau_null = max_tau(mrg, k0)
    tau_alt = max_tau(mrg, k1)
    z_alpha = norm.ppf(1 - alpha / sides)
    z_beta = norm.ppf(power)
    raw_n = (((z_alpha * tau_null) + (z_beta * tau_alt)) / (k0 - k1)) ** 2
    n = np.ceil(raw_n)

    return int(n)
