#!/usr/bin/env Rscript
# Step 2b of the Core vs Edge DE: DESeq2 on the same pseudo-bulk samples as 02_run_edger.R, as a concordance check
# (edgeR is the main analysis of steps 02-04; DESeq2 is reported alongside, not used as a filter).
# Per group, same as edgeR: design ~ patient + region (Core reference); genes = the same filterByExpr(design) set as edgeR,
# so both methods test the same genes.  Then DESeq2 defaults:
#   size factors: median-of-ratios (type = "ratio") for every group; if it fails the script stops (no silent switch to
#     poscounts); the number of genes with counts > 0 in all samples (the genes the ratios use) is reported
#   dispersion: fitType = "parametric" (DESeq2 falls back to "local" by itself if the fit fails; the type used is reported)
#   test: Wald on region_Edge_vs_Core; independentFiltering = TRUE; Cook's distance cut-off at the default
#   log2FC shrinkage: lfcShrink(type = "normal") as an extra column (apeglm/ashr are not installed)
# pvalue NA is recorded as pvalue_na, without assuming a cause.  Cook's-distance filtering does not apply in this paired
# design: every patient x region cell of the design has one sample, so DESeq2 computes no maxCooks (checked on simulated
# data with a planted extreme outlier: maxCooks all NA, gene retained); cooks_filter_applicable in summary.tsv records it per
# group.  Genes with pvalue but padj NA were removed by independent filtering (indep_filtered).  Groups: tested == TRUE in pb_overview.tsv (>= 3 pairs).
# Whole-cell counts only.  Refuses to run unless pb/ carries the stamp of the current inputs_manifest.json;
# clears its output folder first and stamps it at the end (checked by 04_intersect.py).
# Run (from this folder): Rscript 02b_run_deseq2.R > deseq2.log 2>&1
# Outputs: deseq2/<group>.csv, deseq2/summary.tsv
suppressPackageStartupMessages({ library(DESeq2); library(edgeR); library(readr); library(dplyr) })
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
setwd(here); out <- "deseq2"
stamp <- unname(tools::md5sum("inputs_manifest.json"))          # input version (written by 01_make_pseudobulk.py)
if (!file.exists("pb/inputs_stamp.txt") || readLines("pb/inputs_stamp.txt") != stamp) stop("pb/ does not match inputs_manifest.json: rerun 01_make_pseudobulk.py")
unlink(out, recursive = TRUE); dir.create(out)                    # no stale results from an earlier run
cat("DESeq2", as.character(packageVersion("DESeq2")), "| edgeR", as.character(packageVersion("edgeR")), "\n")
ov <- read_tsv("pb_overview.tsv", show_col_types = FALSE); summ <- list()
for (i in which(ov$tested)) {
  grp <- ov$group[i]; f <- ov$file[i]
  s <- read_csv(file.path("pb", paste0(f, "_samples.csv")), show_col_types = FALSE)
  M <- as.matrix(read.csv(file.path("pb", paste0(f, "_counts.csv")), row.names = 1, check.names = FALSE))
  stopifnot(identical(colnames(M), s$sample))
  s <- as.data.frame(s); rownames(s) <- s$sample
  s$patient <- factor(s$patient); s$region <- factor(s$region, levels = c("Core", "Edge"))
  stopifnot(all(table(s$patient, s$region) == 1))
  design <- model.matrix(~ patient + region, data = s)
  keep <- filterByExpr(DGEList(M), design = design)            # same genes as 02_run_edger.R
  dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + region)
  n_pos <- sum(rowSums(counts(dds) == 0) == 0)
  dds <- tryCatch(estimateSizeFactors(dds, type = "ratio"),
                  error = function(e) stop(grp, ": median-of-ratios size factors failed (", conditionMessage(e), "); not switching silently"))
  dds <- estimateDispersions(dds, fitType = "parametric")
  fit_type <- attr(dispersionFunction(dds), "fitType"); if (is.null(fit_type)) fit_type <- "unknown"
  dds <- nbinomWaldTest(dds)
  r <- results(dds, name = "region_Edge_vs_Core", independentFiltering = TRUE, alpha = 0.05)
  sh <- lfcShrink(dds, coef = "region_Edge_vs_Core", type = "normal", quiet = TRUE)
  stopifnot(identical(rownames(r), rownames(sh)))
  res <- tibble(gene = rownames(M)) |>
    left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE,
                     stat = r$stat, pvalue = r$pvalue, padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange,
                     pvalue_na = is.na(r$pvalue), indep_filtered = !is.na(r$pvalue) & is.na(r$padj)), by = "gene") |>
    mutate(tested = !is.na(tested))
  write_csv(res, file.path(out, paste0(f, ".csv")))
  sig <- res |> filter(tested, !is.na(padj), padj < 0.05)
  summ[[grp]] <- tibble(group = grp, n_pairs = nlevels(s$patient), n_genes_input = sum(keep), genes_all_nonzero_for_size_factors = n_pos,
                        size_factor_min = min(sizeFactors(dds)), size_factor_max = max(sizeFactors(dds)), dispersion_fit = fit_type,
                        cooks_filter_applicable = any(!is.na(mcols(dds)$maxCooks)), n_pvalue_na = sum(res$pvalue_na, na.rm = TRUE), n_indep_filtered = sum(res$indep_filtered, na.rm = TRUE),
                        n_padj05 = nrow(sig), n_padj05_absLFC05 = sum(abs(sig$log2FC) >= 0.5))
  cat(grp, "| pairs", nlevels(s$patient), "| genes", sum(keep), "| all-nonzero genes for size factors", n_pos, "| padj<0.05", nrow(sig), "\n")
}
S <- bind_rows(summ); write_tsv(S, file.path(out, "summary.tsv")); print(as.data.frame(S))
writeLines(stamp, file.path(out, "inputs_stamp.txt"))
