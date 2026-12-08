# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.85.3] - 2026-12-08

### Fixed

- `intraclass_correlation` with `model="twoway"`, `mtype="agreement"` and `unit="average"` computes the confidence
  interval with the degrees of freedom from the authors' correction to McGraw and Wong (1996),
  <https://doi.org/10.1037/1082-989X.1.4.390>. irr 0.85 uses Table 7 as printed in the article, so the interval can
  differ from irr's. It matches the exact references of Hiroyuki Tajima's audit on all 1,081 ICC datasets. The value
  and the F test are unchanged.

## [0.85.2] - 2026-12-07

### Added

- `intraclass_correlation` with `model="twoway"`, `mtype="agreement"` and `unit="average"` warns with a
  `RuntimeWarning` when the lower bound of the confidence interval exceeds the upper bound. The returned values are
  unchanged and still match irr 0.85. Thanks to Hiroyuki Tajima for the suggestion.

## [0.85.1] - 2026-12-07

### Added

- Type hints for all public functions and `IRR_result`, and a `py.typed` marker so type checkers and editors use
  them.
- A test that compares pyirr with saved results of R's irr 0.85 on 468 cases, and a script to recompute those
  results with another irr release. Four `kripp_alpha` cases differ on purpose and are marked as such.
- Tests against every dataset of Hiroyuki Tajima's audit that pyirr covers: the exact reference values for
  `kappa2`, `kappam_fleiss`, `intraclass_correlation` and `kripp_alpha` (7,577 datasets), the audit's metamorphic
  checks (rater order, unit order, renamed categories, an empty unit, rescaled ratings) for all four, and exact
  alpha for irr's example datasets.

### Fixed

- `kripp_alpha` weights each pair of ratings in a unit 1/(m - 1), as Krippendorff (2011) defines it. With complete
  data and three or more raters it used weight 1, inherited from R's irr, and returned wrong values. Results for
  such data now differ from irr.
- `kripp_alpha` gave wrong values with two or three categories and raised `IndexError` with six or more.
- `kripp_alpha` could pair cells with the wrong squared differences for ordinal, interval and ratio data, depending
  on the NumPy version and CPU.
- `import pyirr` failed with setuptools 81 and later, which no longer ship `pkg_resources`.
- `N2_cohen_kappa` failed with PuLP 4. It now uses SciPy's linear programming solver and no longer needs PuLP.
- `N2_cohen_kappa` rejected 10 categories. It now accepts up to 10, as irr does.
- `N2_cohen_kappa` raised an error when `power` was not above `alpha`. It now warns and returns the sample size,
  as irr does.
- `kappam_fleiss` failed on ratings with a missing value. It now leaves out units with a missing rating, as irr does.
- `kendall` with the default `correct=False` raised `UnboundLocalError` unless two subjects had identical
  ratings. It now warns about ties when a rater gives the same value twice, as irr does, and labels the
  uncorrected coefficient `W` instead of `Wt`.
- `kendall` and `kappam_light` counted units with a missing rating as subjects, which gave wrong test statistics
  and p-values for data with missing values.
- `meanrho` warned about ties for every input. It now warns only when a rater gives the same value to two subjects,
  as irr does, and its method name reads "Mean of bivariate rank correlations Rho", as in irr.
- `meancor` and `meanrho` did not drop a correlation between two identical columns, because SciPy returned
  0.9999999999999998 instead of 1. They now compute correlations in the same order as R, so these pairs are
  dropped as in irr. The error message gives the number of dropped correlations, as irr's does.
- `rel_inter_intra` failed with pandas 3.
- `rel_inter_intra` reported wrong lower confidence bounds for intrarater reliability: `low_intra` used
  1 minus the F quantile, and `low_intra_part` was raised to at least 1 instead of capped at 1. Both now match irr.
- `intraclass_correlation` computed the confidence interval of ICC(A,k) with the degrees of freedom of the
  significance test, so the interval changed with `r0`. It now matches irr.

### Changed

- `kripp_alpha` returns NaN when alpha has no value (no variation in the pairable ratings), where it returned 1
  for a single category. An unknown `method` raises `ValueError`.
- The significance test of ICC(A,1) in `intraclass_correlation` takes its degrees of freedom from `r0`, as irr 0.85
  does, where it used the estimated ICC as irr 0.84.1 did. p-values change; the ICC and its interval do not.
- `N2_cohen_kappa` raises `ValueError` when no agreement table matches the marginals and kappa.
- An unknown option in `intraclass_correlation` (`model`, `mtype`, `unit`), `kappa2` (`weight`), `iota`
  (`scale_data`) or `kripp_alpha` (`method`) raises `ValueError` naming the allowed values. Before, most of
  these raised `UnboundLocalError`.
- Ratings that mix text and numbers raise `ValueError` with a hint in `kappa2`, `kappam_fleiss`, `kappam_light`,
  `bhapkar` and nominal `iota`, where they raised an unclear `TypeError`. This differs from irr 0.85, which
  returns a value for such data.
- Coefficients, test statistics and p-values are Python `float` values, where some functions returned NumPy
  scalars or 0-d arrays. The numbers are unchanged.
- The `photo` sample data ships as two CSV files instead of a pickle, so loading it no longer unpickles a file.
- `read_data("photo")` returns the raw weight and height ratings from irr's `iota` example (Janson and Olsson,
  2001), where it returned z-standardized values. `iota` on this data now gives irr's example results.
- pyirr requires Python 3.11 or later.
- The package metadata declares the license as GPL-3.0-or-later. The license text is unchanged.

Thanks to Hiroyuki Tajima for reporting the `kripp_alpha` errors and publishing the test data
(<https://doi.org/10.5281/zenodo.24909449>).

[unreleased]: https://github.com/sophiedkk/pyirr/compare/v0.85.3...HEAD
[0.85.3]: https://github.com/sophiedkk/pyirr/compare/v0.85.2...v0.85.3
[0.85.2]: https://github.com/sophiedkk/pyirr/compare/v0.85.1...v0.85.2
[0.85.1]: https://github.com/sophiedkk/pyirr/compare/v0.84.1.2...v0.85.1
