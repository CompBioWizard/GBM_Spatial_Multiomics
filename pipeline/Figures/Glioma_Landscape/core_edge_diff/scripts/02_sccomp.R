#!/usr/bin/env Rscript
# Core vs Edge compositional model (step 2): sccomp 1.6.0 (sccomp_glm), Edge vs Core in paired patients, fitted per cohort and level.
# Model (same as gbm/pipeline/state_environment/scripts/01b_sccomp.R): formula_composition = ~ region + patient (Core reference);
# formula_variability = ~ region; check_outliers = TRUE; test_composition_above_logit_fold_change = 0.2; mcmc_seed = 42.
# Levels: celltypes (Tumour + non-tumour categories, all labelled cells) and states (four states within malignant cells).
# Categories with zero cells in every sample of a cohort are dropped for that cohort.  Observations flagged as outliers by sccomp are exported,
# so that it can be checked whether a removed observation is a key sample with the opposite direction of change.
# Input: output/counts_v1/counts_{celltypes,states}.tsv (01_counts.py)
# Output: output/sccomp_v1/{effects.csv, outliers.csv, run_log.txt}
suppressPackageStartupMessages({ library(dplyr); library(readr); library(tidyr); library(sccomp) })
base <- file.path(Sys.getenv("GBM_ROOT"), "Figures/Glioma_Landscape/core_edge_diff")
out <- file.path(base, "output/sccomp_v1"); if (dir.exists(out)) stop("output exists: ", out); dir.create(out, recursive = TRUE)
sink(file.path(out, "run_log.txt"), split = TRUE)
NC <- max(1, parallel::detectCores() - 1); set.seed(42)
cat("sccomp", as.character(packageVersion("sccomp")), "| cores", NC, "\n")
res <- list(); outl <- list()
for (lv in c("celltypes", "states")) {
  C <- read_tsv(file.path(base, sprintf("output/counts_v1/counts_%s.tsv", lv)), show_col_types = FALSE)
  for (co in c("Glioblastoma", "Astrocytoma", "Oligodendroglioma")) {
    d <- C |> filter(cohort == co) |> group_by(category) |> filter(sum(count) > 0) |> ungroup() |>
      mutate(count = as.integer(count), region = factor(region, levels = c("Core", "Edge")), patient = factor(patient), sample = factor(sample),
             category = factor(category))
    cat(strrep("=", 60), "\n", lv, "|", co, "| samples", nlevels(d$sample), "| patients", nlevels(d$patient), "| categories", nlevels(d$category), "| cells", sum(d$count), "\n")
    r <- tryCatch(sccomp_glm(d, formula_composition = ~ region + patient, formula_variability = ~ region, .sample = sample, .cell_group = category,
                             .count = count, check_outliers = TRUE, test_composition_above_logit_fold_change = 0.2, cores = NC, mcmc_seed = 42, verbose = FALSE),
                  error = function(e) { cat("FAILED:", conditionMessage(e), "\n"); NULL })
    if (is.null(r)) next
    ce <- r |> as_tibble() |> filter(grepl("regionEdge", parameter)) |> select(category, c_lower, c_effect, c_upper, c_FDR, any_of(c("c_R_k_hat", "c_n_eff")))
    print(as.data.frame(ce |> mutate(across(where(is.numeric), ~ round(.x, 3)))))
    res[[paste(lv, co)]] <- ce |> mutate(level = lv, cohort = co, n_pairs = nlevels(d$patient))
    if ("count_data" %in% names(r)) {
      od <- r |> select(category, count_data) |> distinct(category, .keep_all = TRUE) |> unnest(count_data)
      if ("outlier" %in% names(od)) {
        o2 <- od |> filter(outlier) |> select(category, sample, any_of(c("count")), outlier) |> mutate(level = lv, cohort = co)
        cat("outliers:", nrow(o2), "\n"); if (nrow(o2)) print(as.data.frame(o2)); outl[[paste(lv, co)]] <- o2
      } else cat("no outlier column in count_data\n")
    } else cat("count_data not in result; columns:", paste(names(r), collapse = ", "), "\n")
  }
}
write_csv(bind_rows(res), file.path(out, "effects.csv")); write_csv(bind_rows(outl), file.path(out, "outliers.csv"))
sink()
