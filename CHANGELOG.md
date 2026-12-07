# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- `kripp_alpha` weights each pair of ratings in a unit 1/(m - 1), as Krippendorff (2011) defines it. With complete
  data and three or more raters it used weight 1, inherited from R's irr, and returned wrong values. Results for
  such data now differ from irr.
- `kripp_alpha` gave wrong values with two or three categories and raised `IndexError` with six or more.
- `kripp_alpha` could pair cells with the wrong squared differences for ordinal, interval and ratio data, depending
  on the NumPy version and CPU.
- `import pyirr` failed with setuptools 81 and later, which no longer ship `pkg_resources`.
- `N2_cohen_kappa` failed with PuLP 4. It now uses SciPy's linear programming solver and no longer needs PuLP.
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
- pyirr requires Python 3.11 or later.
- The package metadata declares the license as GPL-3.0-or-later. The license text is unchanged.

Thanks to Hiroyuki Tajima for reporting the `kripp_alpha` errors and publishing the test data
(<https://doi.org/10.5281/zenodo.24909450>).
