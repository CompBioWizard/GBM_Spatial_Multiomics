#!/usr/bin/env Rscript
# DESeq2 as the main Core vs Edge DE method (edgeR not used), with DESeq2's own gene filtering.
# Settings were fixed before the run.  Same pseudo-bulk samples as 02b_run_deseq2.R (pb/, groups with tested == TRUE in pb_overview.tsv, >= 3 pairs).
# Differences from 02b_run_deseq2.R: no edgeR at all.  Gene filtering is DESeq2's own:
#   (1) minimal pre-filter of the DESeq2 vignette: keep genes with counts >= 10 in at least smallestGroupSize samples, smallestGroupSize = number of
#       pairs (each region has one sample per patient);
#   (2) independent filtering inside results() (alpha = 0.05), DESeq2 default.
# As in 02b_run_deseq2.R: design ~ patient + region (Core reference); median-of-ratios size factors (stop if they fail); fitType = "parametric" (DESeq2 falls back
# to "local" itself; type reported); Wald test on region_Edge_vs_Core; lfcShrink(type = "normal") as an extra column; whole-cell counts.
# Per-patient direction: log2((Edge + 0.5) / (Core + 0.5)) on DESeq2-normalised counts, per patient (written for the tables, not used by the test).
# Outputs (deseq2_main/): <group>.csv (gene, tested, baseMean, log2FC, lfcSE, stat, pvalue, padj, log2FC_shrunk_normal, pvalue_na, indep_filtered,
#   prefiltered_out), <group>_per_patient_log2FC.csv, summary.tsv, inputs_stamp.txt
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
setwd(here); out <- "deseq2_main"
stamp <- unname(tools::md5sum("inputs_manifest.json"))
if (!file.exists("pb/inputs_stamp.txt") || readLines("pb/inputs_stamp.txt") != stamp) stop("pb/ does not match inputs_manifest.json: rerun 01_make_pseudobulk.py")
unlink(out, recursive = TRUE); dir.create(out)
cat("DESeq2", as.character(packageVersion("DESeq2")), "\n")
ov <- read_tsv("pb_overview.tsv", show_col_types = FALSE); summ <- list()
for (i in which(ov$tested)) {
  grp <- ov$group[i]; f <- ov$file[i]
  s <- as.data.frame(read_csv(file.path("pb", paste0(f, "_samples.csv")), show_col_types = FALSE))
  M <- as.matrix(read.csv(file.path("pb", paste0(f, "_counts.csv")), row.names = 1, check.names = FALSE))
  stopifnot(identical(colnames(M), s$sample)); rownames(s) <- s$sample
  s$patient <- factor(s$patient); s$region <- factor(s$region, levels = c("Core", "Edge")); stopifnot(all(table(s$patient, s$region) == 1))
  n_pairs <- nlevels(s$patient)
  keep <- rowSums(M >= 10) >= n_pairs                                   # DESeq2 vignette minimal pre-filter
  dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + region)
  n_pos <- sum(rowSums(counts(dds) == 0) == 0)
  dds <- tryCatch(estimateSizeFactors(dds, type = "ratio"), error = function(e) stop(grp, ": median-of-ratios size factors failed (", conditionMessage(e), ")"))
  dds <- estimateDispersions(dds, fitType = "parametric")
  fit_type <- attr(dispersionFunction(dds), "fitType"); if (is.null(fit_type)) fit_type <- "unknown"
  dds <- nbinomWaldTest(dds)
  r <- results(dds, name = "region_Edge_vs_Core", independentFiltering = TRUE, alpha = 0.05)
  sh <- lfcShrink(dds, coef = "region_Edge_vs_Core", type = "normal", quiet = TRUE); stopifnot(identical(rownames(r), rownames(sh)))
  res <- tibble(gene = rownames(M), prefiltered_out = !keep) |>
    left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE, stat = r$stat,
                     pvalue = r$pvalue, padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange,
                     pvalue_na = is.na(r$pvalue), indep_filtered = !is.na(r$pvalue) & is.na(r$padj)), by = "gene") |>
    mutate(tested = !is.na(tested))
  write_csv(res, file.path(out, paste0(f, ".csv")))
  nc <- counts(dds, normalized = TRUE); pts <- levels(s$patient)
  pp <- sapply(pts, function(p) log2((nc[, s$sample[s$patient == p & s$region == "Edge"]] + 0.5) / (nc[, s$sample[s$patient == p & s$region == "Core"]] + 0.5)))
  write.csv(data.frame(gene = rownames(nc), pp, check.names = FALSE), file.path(out, paste0(f, "_per_patient_log2FC.csv")), row.names = FALSE)
  sig <- res |> filter(tested, !is.na(padj), padj < 0.05)
  summ[[grp]] <- tibble(group = grp, n_pairs = n_pairs, n_genes_panel = nrow(M), n_genes_after_prefilter = sum(keep), genes_all_nonzero_for_size_factors = n_pos,
                        size_factor_min = min(sizeFactors(dds)), size_factor_max = max(sizeFactors(dds)), dispersion_fit = fit_type,
                        n_pvalue_na = sum(res$pvalue_na, na.rm = TRUE), n_indep_filtered = sum(res$indep_filtered, na.rm = TRUE),
                        n_padj05 = nrow(sig), n_padj05_absLFC05 = sum(abs(sig$log2FC) >= 0.5))
  cat(grp, "| pairs", n_pairs, "| genes after pre-filter", sum(keep), "of", nrow(M), "| indep filtered", sum(res$indep_filtered, na.rm = TRUE),
      "| padj<0.05", nrow(sig), "| and |log2FC|>=0.5", sum(abs(sig$log2FC) >= 0.5), "\n")
}
S <- bind_rows(summ); write_tsv(S, file.path(out, "summary.tsv")); print(as.data.frame(S))
writeLines(stamp, file.path(out, "inputs_stamp.txt"))
