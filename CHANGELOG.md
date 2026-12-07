# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- `import pyirr` failed with setuptools 81 and later, which no longer ship `pkg_resources`.
- `N2_cohen_kappa` failed with PuLP 4. It now uses SciPy's linear programming solver and no longer needs PuLP.
- `rel_inter_intra` failed with pandas 3.

### Changed

- `N2_cohen_kappa` raises `ValueError` when no agreement table matches the marginals and kappa.
- pyirr requires Python 3.11 or later.
