# Test data

`krippendorff_alpha_audit.json.gz` holds the 4,865 Krippendorff's alpha datasets from the replication package of
Hiroyuki Tajima, "Same Ratings, Different Reliability: An Exact-Arithmetic Differential and Metamorphic Audit of
Sixteen Inter-Rater Agreement Implementations in R and Python", <https://doi.org/10.5281/zenodo.24909450>,
licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>).

The file is a JSON list. Each entry has the dataset `id` from `outputs/corpus.json`, the `units` (one list of ratings
per unit, `null` for a missing rating) and the exact `alpha` value per data level from `outputs/reference.json`
(`null` where alpha is undefined). Only the selection and the file format were changed.
