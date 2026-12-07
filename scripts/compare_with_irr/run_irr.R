# Run irr on the cases in tests/test_against_irr.py and write every numeric result to JSON.
# Usage: Rscript run_irr.R <repository root> <output.json>
suppressMessages({
  library(irr)
  library(jsonlite)
})
args <- commandArgs(TRUE)
root <- args[1]
corpus <- fromJSON(file.path(root, "tests/data/irr_comparison_corpus.json"), simplifyVector = TRUE)
nmm <- as.matrix(read.csv(file.path(root, "src/pyirr/data/nmm.csv"), row.names = 1))
gonio <- read.csv(file.path(root, "src/pyirr/data/gonio.csv"), row.names = 1)
photo <- lapply(1:2, function(i) as.matrix(read.csv(file.path(root, sprintf("src/pyirr/data/photo_%d.csv", i)), row.names = 1)))
data(anxiety, diagnoses, video, vision, package = "irr")

fields <- function(r) {
  if (is.numeric(r) && length(r) == 1) return(list(value = r))
  out <- list()
  for (n in c("value", "statistic", "p.value", "subjects", "raters", "Fvalue", "df1", "df2", "lbound", "ubound")) {
    v <- r[[n]]
    if (is.numeric(v) && length(v) == 1) out[[n]] <- as.vector(v)
  }
  if (!is.null(r$detail) && !is.character(r$detail)) out$detail <- list(rows = rownames(r$detail), values = unclass(r$detail))
  if (is.list(r$value)) out$value <- lapply(r$value, function(x) as.list(x))
  if (!is.null(r$error)) out$error <- r$error
  out
}
res <- list()
run <- function(id, expr) {
  warns <- character()
  out <- tryCatch(
    withCallingHandlers(fields(expr), warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    }),
    error = function(e) list(r_error = conditionMessage(e))
  )
  if (length(warns)) out$r_warning <- paste(unique(warns), collapse = "; ")
  res[[id]] <<- out
}
median_split <- as.data.frame(lapply(anxiety, function(c) as.integer(c >= median(c))))
rho_ties <- cbind(c(1, 1, 2, 3, 4, 5), c(2, 1, 4, 3, 6, 5), c(1, 3, 2, 5, 4, 6))
rho_perfect_ties <- cbind(c(1, 2, 3, 4, 5, 6), c(1, 2, 3, 4, 5, 6), c(1, 1, 4, 3, 6, 5))
cor_perfect <- cbind(c(1, 2, 3, 4, 5, 6), c(1, 2, 3, 4, 5, 6), c(1, 2, 3, 4, 5, 6), c(2, 1, 4, 3, 6, 5))

run("agree video", agree(video))
run("agree video tol1", agree(video, tolerance = 1))
run("agree diagnoses", agree(diagnoses))
run("agree perfect disagreement", agree(data.frame(a = c("a", "b", "a"), b = c("b", "a", "c"))))
run("bhapkar vision", bhapkar(vision))
run("finn video oneway", finn(video, 6, model = "oneway"))
run("finn video twoway", finn(video, 6, model = "twoway"))
for (d in c("anxiety", "video")) for (m in c("oneway", "twoway")) for (t in c("consistency", "agreement"))
  for (u in c("single", "average")) {
    if (m == "oneway" && t == "agreement") next
    run(paste("icc", d, m, t, u), icc(get(d), m, t, u))
    if (t == "agreement") run(paste("icc", d, m, t, u, "r0=0.3"), icc(get(d), m, t, u, r0 = 0.3))
  }
run("iota anxiety", iota(list(anxiety)))
run("iota diagnoses", iota(list(diagnoses), "nominal"))
run("iota photo", iota(photo))
run("iota photo standardized", iota(photo, standardize = TRUE))
run("kappa2 anxiety squared", kappa2(anxiety[, 1:2], "squared"))
run("kappa2 anxiety equal", kappa2(anxiety[, 1:2], "equal"))
run("kappa2 anxiety unweighted", kappa2(anxiety[, 1:2], "unweighted"))
run("kappa2 diagnoses 2:3", kappa2(diagnoses[, 2:3], "unweighted"))
run("kappa2 diagnoses 5:6", kappa2(diagnoses[, 5:6], "unweighted"))
run("kappa2 vision", kappa2(vision, "unweighted"))
run("kappam.fleiss diagnoses", kappam.fleiss(diagnoses))
run("kappam.fleiss diagnoses exact", kappam.fleiss(diagnoses, exact = TRUE))
run("kappam.fleiss diagnoses detail", kappam.fleiss(diagnoses, detail = TRUE))
run("kappam.fleiss anxiety detail", kappam.fleiss(anxiety, detail = TRUE))
run("kappam.light diagnoses", kappam.light(diagnoses))
run("kappam.light anxiety", kappam.light(anxiety))
run("kendall anxiety", kendall(anxiety))
run("kendall anxiety correct", kendall(anxiety, TRUE))
run("kendall video correct", kendall(video, TRUE))
run("maxwell median split", maxwell(median_split[, 1:2]))
run("meancor anxiety", meancor(anxiety))
run("meancor video nofisher", meancor(video, fisher = FALSE))
run("meancor perfect", meancor(cor_perfect))
run("meanrho anxiety", meanrho(anxiety))
run("meanrho video nofisher", meanrho(video, fisher = FALSE))
run("meanrho ties", meanrho(rho_ties))
run("meanrho perfect and ties", meanrho(rho_perfect_ties))
run("N.cohen.kappa", N.cohen.kappa(0.5, 0.5, 0.7, 0.85))
run("N2.cohen.kappa 3", N2.cohen.kappa(c(0.2, 0.25, 0.55), k1 = 0.6, k0 = 0.4))
run("N2.cohen.kappa 6", N2.cohen.kappa(c(0.2, 0.05, 0.2, 0.05, 0.2, 0.3), k1 = 0.5, k0 = 0.1))
run("N2.cohen.kappa 10", N2.cohen.kappa(rep(0.1, 10), k1 = 0.6, k0 = 0.4))
run("N2.cohen.kappa power below alpha", N2.cohen.kappa(c(0.2, 0.25, 0.55), k1 = 0.6, k0 = 0.4, alpha = 0.5, power = 0.3))
run("rater.bias vision", rater.bias(vision))
run("relInterIntra gonio", relInterIntra(gonio, nrater = 2))
run("robinson anxiety", robinson(anxiety))
run("robinson video", robinson(video))
run("stuart.maxwell.mh vision", stuart.maxwell.mh(vision))
for (m in c("nominal", "ordinal", "interval", "ratio")) {
  run(paste("kripp.alpha nmm", m), kripp.alpha(t(nmm), m))
  run(paste("kripp.alpha anxiety", m), kripp.alpha(t(as.matrix(anxiety)), m))
}
icc_settings <- list(
  c("oneway", "consistency", "single"), c("oneway", "consistency", "average"),
  c("twoway", "consistency", "single"), c("twoway", "consistency", "average"),
  c("twoway", "agreement", "single"), c("twoway", "agreement", "average")
)
for (i in seq_along(corpus$icc)) {
  x <- as.data.frame(corpus$icc[[i]])
  for (s in icc_settings) run(paste("corpus icc", i, paste(s, collapse = " ")), icc(x, s[1], s[2], s[3]))
}
for (i in seq_along(corpus$fleiss)) run(paste("corpus fleiss", i), kappam.fleiss(as.data.frame(corpus$fleiss[[i]])))
for (i in seq_along(corpus$cohen)) for (w in c("unweighted", "equal", "squared"))
  run(paste("corpus kappa2", i, w), kappa2(as.data.frame(corpus$cohen[[i]]), w))

out <- list(irr_version = as.character(packageVersion("irr")), r_version = R.version.string, results = res)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, na = "string", pretty = TRUE), args[2])
cat(length(res), "cases written to", args[2], "\n")
