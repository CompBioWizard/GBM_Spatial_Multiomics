#!/usr/bin/env Rscript
# Step 2: DESeq2 Core vs Edge per group, identical to gbm/pipeline/de/05_deseq2_main.R (GBM main DE) except the input folder.
# Usage: Rscript 02_deseq2.R output/<cohort>/<variant>
# Pre-filter (DESeq2 vignette): counts >= 10 in at least n_pairs samples; independent filtering in results() (alpha 0.05);
# design ~ patient + region (Core reference); median-of-ratios size factors; fitType "parametric" (DESeq2 falls back to "local" itself;
# type recorded); Wald test region_Edge_vs_Core; lfcShrink(type = "normal") as an extra column.
# A group whose fit fails is recorded in summary.tsv (error column) and skipped; it is not rerun with other settings.
# Per-patient direction: log2((Edge + 0.5) / (Core + 0.5)) on DESeq2-normalised counts.
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
args <- commandArgs(TRUE); stopifnot(length(args) == 1); setwd(args[1]); out <- "deseq2"
stopifnot(file.exists("inputs_manifest.json")); unlink(out, recursive = TRUE); dir.create(out)
cat("DESeq2", as.character(packageVersion("DESeq2")), "|", args[1], "\n")
ov <- read_tsv("pb_overview.tsv", show_col_types = FALSE); summ <- list()
for (i in which(ov$tested)) {
  grp <- ov$group[i]; f <- ov$file[i]
  s <- as.data.frame(read_csv(file.path("pb", paste0(f, "_samples.csv")), show_col_types = FALSE))
  M <- as.matrix(read.csv(file.path("pb", paste0(f, "_counts.csv")), row.names = 1, check.names = FALSE))
  stopifnot(identical(colnames(M), s$sample)); rownames(s) <- s$sample
  s$patient <- factor(s$patient); s$region <- factor(s$region, levels = c("Core", "Edge")); stopifnot(all(table(s$patient, s$region) == 1))
  n_pairs <- nlevels(s$patient); keep <- rowSums(M >= 10) >= n_pairs
  res_try <- tryCatch({
    dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + region)
    dds <- estimateSizeFactors(dds, type = "ratio")
    dds <- estimateDispersions(dds, fitType = "parametric")
    fit_type <- attr(dispersionFunction(dds), "fitType"); if (is.null(fit_type)) fit_type <- "unknown"
    dds <- nbinomWaldTest(dds)
    r <- results(dds, name = "region_Edge_vs_Core", independentFiltering = TRUE, alpha = 0.05)
    sh <- lfcShrink(dds, coef = "region_Edge_vs_Core", type = "normal", quiet = TRUE); stopifnot(identical(rownames(r), rownames(sh)))
    list(dds = dds, r = r, sh = sh, fit_type = fit_type)
  }, error = function(e) list(error = conditionMessage(e)))
  if (!is.null(res_try$error)) {
    cat(grp, "| FAILED:", res_try$error, "\n")
    summ[[grp]] <- tibble(group = grp, n_pairs = n_pairs, n_genes_after_prefilter = sum(keep), error = res_try$error); next
  }
  dds <- res_try$dds; r <- res_try$r; sh <- res_try$sh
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
  summ[[grp]] <- tibble(group = grp, n_pairs = n_pairs, n_genes_after_prefilter = sum(keep), size_factor_min = min(sizeFactors(dds)),
                        size_factor_max = max(sizeFactors(dds)), dispersion_fit = res_try$fit_type,
                        n_indep_filtered = sum(res$indep_filtered, na.rm = TRUE), n_padj05 = nrow(sig), n_padj05_absLFC05 = sum(abs(sig$log2FC) >= 0.5), error = NA)
  cat(grp, "| pairs", n_pairs, "| genes after pre-filter", sum(keep), "| fit", res_try$fit_type, "| padj<0.05", nrow(sig), "| and |log2FC|>=0.5", sum(abs(sig$log2FC) >= 0.5), "\n")
}
S <- bind_rows(summ); write_tsv(S, file.path(out, "summary.tsv")); print(as.data.frame(S))
