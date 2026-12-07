# Compare with irr

`tests/test_against_irr.py` checks pyirr against results of R's irr package that are saved in
`tests/data/irr_reference.json`, so the test suite does not need R.

To recompute the reference file, run this from the repository root. It needs Podman and fish:

```fish
scripts/compare_with_irr/update_reference.fish        # irr 0.85
scripts/compare_with_irr/update_reference.fish 0.86   # another irr release
```

The script installs the requested irr release from CRAN in a `rocker/r-ver` container and runs `run_irr.R`.
A new case needs an entry in both `run_irr.R` and `CASES` in `tests/test_against_irr.py`, with the same id.
Cases where pyirr deliberately differs from irr are listed in `KNOWN_DIFFERENCES` in the test, with the reason.
