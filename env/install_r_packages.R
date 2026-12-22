# Install the R packages used by the R scripts in pipeline/ (DESeq2, edgeR, limma, sccomp and their dependencies), then compare the
# installed versions with the versions the published results were computed with (r_packages_installed.tsv; session in r_sessionInfo.txt:
# R 4.3.2, Bioconductor 3.18).
#
# Only missing packages are installed: the current CRAN version of each CRAN package and the Bioconductor 3.18 version of each Bioconductor
# package; installed packages are not updated. The script then lists every package whose version differs from the record. To reproduce
# the recorded combination exactly, install those versions individually (for CRAN packages, e.g. remotes::install_version("Matrix", "1.6-5")).
# Results of DESeq2, edgeR, limma and sccomp can depend on the package versions.
#
# Run:  Rscript env/install_r_packages.R                install what is missing (CRAN mirror set below), then compare with the record
#       Rscript env/install_r_packages.R --check-only   compare only, install nothing; exit status 1 if any version differs
args <- commandArgs(trailingOnly = TRUE); check_only <- "--check-only" %in% args
file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else "env"
rec <- read.delim(file.path(here, "r_packages_installed.tsv"), colClasses = "character")

cran <- c("dplyr", "readr", "tidyr", "Matrix", "rstan")            # recorded: dplyr 1.1.4, readr 2.1.5, tidyr 1.3.1, Matrix 1.6-5, rstan 2.32.7
bioc <- c("DESeq2", "edgeR", "limma", "sccomp", "AnnotationDbi", "GO.db", "org.Hs.eg.db",
          "SummarizedExperiment", "BiocParallel", "S4Vectors", "IRanges", "GenomicRanges")
# recorded: DESeq2 1.42.1, edgeR 4.0.16, limma 3.58.1, sccomp 1.6.0, AnnotationDbi 1.62.2, GO.db 3.17.0, org.Hs.eg.db 3.17.0,
#            SummarizedExperiment 1.32.0, BiocParallel 1.36.0, S4Vectors 0.40.2, IRanges 2.36.0, GenomicRanges 1.54.1
# (parallel and tools in the record are base packages: their version is the R version.)

if (getRversion() < "4.3.0" || getRversion() >= "4.4.0")
  warning("R ", getRversion(), " is not R 4.3: Bioconductor 3.18 needs R 4.3, and versions will differ from the record")

if (!check_only) {
  options(repos = c(CRAN = "https://cloud.r-project.org"))
  install.packages(setdiff(cran, rownames(installed.packages())))
  if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
  BiocManager::install(version = "3.18", ask = FALSE, update = FALSE)
  BiocManager::install(setdiff(bioc, rownames(installed.packages())), ask = FALSE, update = FALSE)
}

# compare with the record (no network access)
now <- vapply(rec$package, function(p) {
  v <- suppressWarnings(utils::packageDescription(p, fields = "Version")); if (is.na(v)) NA_character_ else v
}, "")
same <- !is.na(now) & vapply(seq_along(now), function(k) !is.na(now[k]) && package_version(now[k]) == package_version(rec$version[k]), TRUE)
bv <- suppressWarnings(utils::packageDescription("BiocVersion", fields = "Version"))
cat("R ", as.character(getRversion()), " (recorded 4.3.2); Bioconductor ",
    if (is.na(bv)) "not installed" else sub("^(\\d+\\.\\d+).*$", "\\1", bv), " (recorded 3.18)\n", sep = "")
diff <- data.frame(package = rec$package, recorded = rec$version, installed = unname(now))[!same, ]
if (nrow(diff)) {
  cat(nrow(diff), "of", nrow(rec), "packages differ from the record:\n"); print(diff, row.names = FALSE)
} else cat("all", nrow(rec), "recorded packages have the recorded version\n")
if (check_only) quit(status = as.integer(nrow(diff) > 0))
