# Test data

`krippendorff_alpha_audit.json.gz` holds the 4,865 Krippendorff's alpha datasets from the replication package of
Hiroyuki Tajima, "Same Ratings, Different Reliability: An Exact-Arithmetic Differential and Metamorphic Audit of
Sixteen Inter-Rater Agreement Implementations in R and Python", <https://doi.org/10.5281/zenodo.24909449>,
licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>).

The file is a JSON list. Each entry has the dataset `id` from `outputs/corpus.json`, the `units` (one list of ratings
per unit, `null` for a missing rating) and the exact `alpha` value per data level from `outputs/reference.json`
(`null` where alpha is undefined). Only the selection and the file format were changed.

`irr_comparison_corpus.json` holds 40 datasets each of the `icc`, `fleiss` and `cohen` families from corpus C2 of
`outputs/corpus.json` in the same replication package (CC BY 4.0), drawn with Python's `random.Random(20261207)`.
Only the selection and the file format were changed.

`irr_reference.json` holds the results of R's irr package on those datasets and on irr's own example data. It is
computed by `scripts/compare_with_irr/update_reference.fish`; its header names the irr and R versions used.

`tajima_audit_kappa_icc.json.gz` holds the 2,712 Cohen's kappa, Fleiss' kappa and ICC datasets of the same
replication package (all corpora), with the exact reference values from `outputs/reference.json` (`null` where the
coefficient is undefined). Each entry has the dataset `id`, `family`, `corpus`, `units` and `reference`. The 1,081 ICC
datasets of corpora C1 and C2 also have `reference_ci`: the exact 95% confidence interval of each ICC from
`outputs/reference_se.json` (Study 3 of version 2). Only the selection and the file format were changed. `test_kripp_alpha.py` also uses the exact alpha values for irr's example
datasets from `outputs/posthoc.json`.
