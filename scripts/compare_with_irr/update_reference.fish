#!/usr/bin/env fish
# Recompute tests/data/irr_reference.json with irr in a Podman container.
# Usage: scripts/compare_with_irr/update_reference.fish [irr version]

set irr_version 0.85
if set -q argv[1]
    set irr_version $argv[1]
end

set root (path resolve (status dirname)/../..)
set install "
install.packages(c('lpSolve', 'jsonlite'), quiet = TRUE)
url <- 'https://cran.r-project.org/src/contrib'
tarball <- 'irr_$irr_version.tar.gz'
ok <- tryCatch({ install.packages(file.path(url, tarball), repos = NULL, quiet = TRUE); TRUE }, warning = function(w) FALSE)
if (!ok) install.packages(file.path(url, 'Archive/irr', tarball), repos = NULL, quiet = TRUE)
stopifnot(packageVersion('irr') == '$irr_version')
"

podman run --rm -v $root:/repo:Z docker.io/rocker/r-ver:latest \
    sh -c "Rscript -e \"$install\" && Rscript /repo/scripts/compare_with_irr/run_irr.R /repo /repo/tests/data/irr_reference.json"
