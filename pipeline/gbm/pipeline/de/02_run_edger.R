#!/usr/bin/env Rscript
# Step 2 of the Core vs Edge DE: paired pseudo-bulk edgeR on whole-cell counts.
# Model per group: design ~ patient + region (Core reference); filterByExpr(design);
# TMM (normLibSizes); estimateDisp(robust); glmQLFit(robust); glmQLFTest on regionEdge; BH within the group over the tested genes.
# Also reported:
#   per-patient direction: Edge minus Core of cpm(y, log = TRUE, prior.count = 2) (TMM) for every paired patient;
#     n_pairs_same_direction = patients whose sign equals the sign of the model logFC
#   library-size-only sensitivity (no TMM, same filtered genes): logFC_libsize, FDR_libsize (reported, not a filter)
#   genes removed by filterByExpr remain in the output with tested = FALSE
# Only groups with tested == TRUE in pb_overview.tsv (>= 3 pairs) are run.
# Whole-cell counts only.  Refuses to run unless pb/ carries the stamp of the current inputs_manifest.json;
# clears its output folder first and stamps it at the end (checked by 04_intersect.py).
# Run (from this folder): Rscript 02_run_edger.R > edger.log 2>&1
# Outputs: edger/<group>.csv, edger/<group>_per_patient_logFC.csv, edger/summary.tsv
suppressPackageStartupMessages({ library(edgeR); library(readr); library(dplyr) })
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
setwd(here); out <- "edger"
stamp <- unname(tools::md5sum("inputs_manifest.json"))          # input version (written by 01_make_pseudobulk.py)
if (!file.exists("pb/inputs_stamp.txt") || readLines("pb/inputs_stamp.txt") != stamp) stop("pb/ does not match inputs_manifest.json: rerun 01_make_pseudobulk.py")
unlink(out, recursive = TRUE); dir.create(out)                    # no stale results from an earlier run
cat("edgeR", as.character(packageVersion("edgeR")), "\n")
fit_one <- function(y, design) {
  y <- estimateDisp(y, design, robust = TRUE)   # edgeR 4.0 needs dispersions before glmQLFit
  fit <- glmQLFit(y, design, robust = TRUE); tab <- glmQLFTest(fit, coef = "regionEdge")$table   # unsorted, same order as y
  tab$FDR <- p.adjust(tab$PValue, "BH"); tab
}
ov <- read_tsv("pb_overview.tsv", show_col_types = FALSE); summ <- list()
for (i in which(ov$tested)) {
  grp <- ov$group[i]; f <- ov$file[i]
  s <- read_csv(file.path("pb", paste0(f, "_samples.csv")), show_col_types = FALSE)
  M <- as.matrix(read.csv(file.path("pb", paste0(f, "_counts.csv")), row.names = 1, check.names = FALSE))
  stopifnot(identical(colnames(M), s$sample))
  s$patient <- factor(s$patient); s$region <- factor(s$region, levels = c("Core", "Edge"))
  stopifnot(all(table(s$patient, s$region) == 1))   # exactly one Core and one Edge sample per patient
  design <- model.matrix(~ patient + region, data = s)
  y0 <- DGEList(M); keep <- filterByExpr(y0, design = design); y0 <- y0[keep, , keep.lib.sizes = TRUE]
  y <- normLibSizes(y0)                      # TMM (main)
  a <- fit_one(y, design); b <- fit_one(y0, design)   # b: library size only
  lc <- cpm(y, log = TRUE, prior.count = 2)
  pts <- levels(s$patient)
  D <- sapply(pts, function(p) lc[, s$sample[s$patient == p & s$region == "Edge"]] - lc[, s$sample[s$patient == p & s$region == "Core"]])
  D <- matrix(D, nrow = nrow(lc), dimnames = list(rownames(lc), pts))
  same <- rowSums(sign(D) == sign(a$logFC) & sign(a$logFC) != 0)
  res <- tibble(gene = rownames(M)) |>
    left_join(tibble(gene = rownames(a), tested = TRUE, logFC = a$logFC, logCPM = a$logCPM, F = a$F, PValue = a$PValue, FDR = a$FDR,
                     n_pairs = length(pts), n_pairs_same_direction = as.integer(same),
                     logFC_libsize = b$logFC, PValue_libsize = b$PValue, FDR_libsize = b$FDR), by = "gene") |>
    mutate(tested = !is.na(tested))
  write_csv(res, file.path(out, paste0(f, ".csv")))
  write_csv(as_tibble(D, rownames = "gene"), file.path(out, paste0(f, "_per_patient_logFC.csv")))
  sig <- res |> filter(tested, FDR < 0.05)
  summ[[grp]] <- tibble(group = grp, n_pairs = length(pts), n_genes_tested = sum(res$tested), n_FDR05 = nrow(sig),
                        n_FDR05_absLFC05 = sum(abs(sig$logFC) >= 0.5), n_FDR05_all_pairs_agree = sum(sig$n_pairs_same_direction == length(pts)),
                        n_FDR05_libsize = sum(res$tested & res$FDR_libsize < 0.05, na.rm = TRUE))
  cat(grp, "| pairs", length(pts), "| tested", sum(res$tested), "| FDR<0.05", nrow(sig), "\n")
}
S <- bind_rows(summ); write_tsv(S, file.path(out, "summary.tsv")); print(as.data.frame(S))
writeLines(stamp, file.path(out, "inputs_stamp.txt"))
