# Coefficients of Interrater Reliability and Agreement

[![Tests](https://github.com/sophiedkk/pyirr/actions/workflows/python-app.yml/badge.svg)](https://github.com/sophiedkk/pyirr/actions)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6499273.svg)](https://doi.org/10.5281/zenodo.6499273)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/sophiedkk/pyirr/blob/main/LICENSE)

Python implementation of the R package [irr](https://CRAN.R-project.org/package=irr), all credit goes to the original
authors [1]. The package contains functions to calculate coefficients of Interrater Reliability and Agreement for
interval, ordinal and nominal data: intraclass-correlations, Finn-Coefficient, Robinson's A, Kendall's W, Cohen's Kappa,
and others. This is a straight line-for-line port from the R-package, so it is not particularly Pythonic and mainly made
as an exercise to learn more about R. For documentation I highly recommend you head over to the R package page, they put
in a lot of effort for the documentation!

pyirr follows irr 0.85. On the 468 cases in `tests/test_against_irr.py` it gives the same results as irr, except
for `kripp_alpha` and the confidence interval of ICC(A,k) (see below). `scripts/compare_with_irr` recomputes the saved irr results.

## Differences from irr

`kripp_alpha` differs from irr in two places:

- With complete data and three or more raters, irr weights each pair of ratings in a unit 1 instead of 1/(m - 1),
  where m is the number of ratings in the unit. pyirr uses 1/(m - 1), as Krippendorff (2011) [2] does, so its values
  differ from irr for that kind of data.
- When the pairable ratings show no variation, the expected disagreement is 0 and alpha = 1 - Do/De has no value.
  irr returns 1 for a single category; pyirr returns NaN.

`intraclass_correlation` with `model="twoway"`, `mtype="agreement"` and `unit="average"` can give a different
confidence interval from irr 0.85. irr uses Table 7 of McGraw and Wong (1996) [3] as printed in the article. pyirr also
applies the authors' correction [4], published later that year, which changes the degrees of freedom for ICC(A,k). The
corrected interval is the Spearman-Brown transform of the ICC(A,1) interval, as in psych and DescTools. When the
ICC(A,1) lower bound is below -1/(k - 1), the transformed interval is inverted; pyirr returns it and raises a
`RuntimeWarning`.

These differences were reported by Hiroyuki Tajima, who also published the test data in `tests/data`.

One smaller difference applies to several functions: ratings that mix text and numbers raise `ValueError` in
`kappa2`, `kappam_fleiss`, `kappam_light`, `bhapkar` and nominal `iota`. irr returns a value for such data. Convert
the ratings to one type first, for example with `ratings.astype(str)`.

irr has no `photo` dataset. `read_data("photo")` returns the example from irr's `iota` help page: the weight and
height ratings of Janson and Olsson (2001), Table 1.

## How to install

The package is available on the Python Package Index (PyPI). To install it you can run:

```sh
pip install pyirr
```

## How to use

A simple example:

```python
from pyirr import read_data, intraclass_correlation

data = read_data("anxiety")  # loads example data
intraclass_correlation(data, "twoway", "agreement")
```

Returns:

```text
==================================================
          Intraclass Correlation Results
==================================================
Model: twoway
Type: agreement

Subjects = 20
Raters = 3
ICC(A,1) = 0.20

F-Test, H0: r0 = 0 ; H1 : r0 > 0
F(19.00,38.00) = 1.83, p = 0.0562

95%-Confidence Interval for ICC Population Values:
-0.039 < ICC < 0.494
==================================================
```

Another simple example:

```python
from pyirr import read_data, kappam_fleiss

data = read_data("diagnoses")  # loads example data
kappam_fleiss(data, detail=True)
```

Returns:

```text
==================================================
            Fleiss` Kappa for m Raters
==================================================
Subjects = 30
  Raters = 6
   Kappa = 0.430

       z = 17.652
 p-value = 0.000

                         Kappa       z  p.value
1. Depression            0.245   5.192      0.0
2. Personality Disorder  0.245   5.192      0.0
3. Schizophrenia         0.520  11.031      0.0
4. Neurosis              0.471   9.994      0.0
5. Other                 0.566  12.009      0.0
==================================================
```

# AI Statement
Since version 0.85.1, pyirr is developed with help from Claude, an AI assistant made by Anthropic. The maintainer 
reviews every change, and the tests check the results against R's irr and against exact reference values.

## References

1. Gamer, M., Lemon, J., Fellows, I. and Singh, P. irr: Various Coefficients of Interrater Reliability and Agreement.
   R package. <https://CRAN.R-project.org/package=irr>
2. Krippendorff, K., 2011. Computing Krippendorff's alpha-reliability. <https://repository.upenn.edu/asc_papers/43>
3. McGraw, K. O. and Wong, S. P., 1996. Forming inferences about some intraclass correlation coefficients.
   Psychological Methods, 1(1), 30-46. <https://doi.org/10.1037/1082-989X.1.1.30>
4. McGraw, K. O. and Wong, S. P., 1996. "Forming inferences about some intraclass correlations coefficients":
   Correction. Psychological Methods, 1(4), 390. <https://doi.org/10.1037/1082-989X.1.4.390>
