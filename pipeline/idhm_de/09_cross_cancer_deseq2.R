#!/usr/bin/env Rscript
# Between-cancer DESeq2 (design ~ cancer) per region x group folder (output/cross_cancer/<variant>/<region>_<group>/, or the folder given as argument).
# Pre-filter: counts >= 10 in >= smallest cancer group size; median-of-ratios; fitType parametric (DESeq2 may fall back to local; recorded);
# Wald; results() per contrast with independent filtering (alpha 0.05).  A failing fit is recorded and skipped.
# Outputs: <folder>/deseq2.csv (all pairwise cancer contrasts) and deseq2_summary.tsv (n_de = padj < 0.05 and |log2FC| >= 0.5).
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
args <- commandArgs(TRUE); base <- if (length(args) >= 1) args[1] else "output/cross_cancer"; summ <- list()   # optional folder argument (myeloid_de reuses this script)
for (d in list.dirs(base, recursive = TRUE)) {
  if (!file.exists(file.path(d, "counts.csv"))) next
  s <- as.data.frame(read_csv(file.path(d, "samples.csv"), show_col_types = FALSE)); rownames(s) <- s$sample
  M <- as.matrix(read.csv(file.path(d, "counts.csv"), row.names = 1, check.names = FALSE)); stopifnot(identical(colnames(M), s$sample))
  s$cancer <- factor(s$cancer, levels = intersect(c("GBM", "Oligo", "AA"), unique(s$cancer)))
  keep <- rowSums(M >= 10) >= min(table(s$cancer))
  out <- tryCatch({
    dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], s, ~ cancer); dds <- estimateSizeFactors(dds, type = "ratio")
    dds <- estimateDispersions(dds, fitType = "parametric"); ft <- attr(dispersionFunction(dds), "fitType"); dds <- nbinomWaldTest(dds)
    lv <- levels(s$cancer); res <- list()
    for (i in 1:(length(lv) - 1)) for (j in (i + 1):length(lv)) {
      r <- results(dds, contrast = c("cancer", lv[i], lv[j]), independentFiltering = TRUE, alpha = 0.05)
      res[[paste(lv[i], "vs", lv[j])]] <- tibble(contrast = paste(lv[i], "vs", lv[j]), gene = rownames(r), baseMean = r$baseMean, log2FC = r$log2FoldChange,
                                                 lfcSE = r$lfcSE, pvalue = r$pvalue, padj = r$padj)
    }
    list(res = bind_rows(res), ft = ft)
  }, error = function(e) list(error = conditionMessage(e)))
  tag <- sub(paste0(base, "/"), "", d)
  if (!is.null(out$error)) { cat(tag, "FAILED", out$error, "\n"); summ[[tag]] <- tibble(folder = tag, error = out$error); next }
  write_csv(out$res, file.path(d, "deseq2.csv"))
  sig <- out$res |> filter(!is.na(padj), padj < 0.05, abs(log2FC) >= 0.5)
  summ[[tag]] <- tibble(folder = tag, n_samples = ncol(M), cancers = paste(levels(s$cancer), collapse = ","), genes_tested = sum(keep), fit = out$ft,
                        n_de = nrow(sig), error = NA)
  cat(tag, "| samples", ncol(M), "| genes", sum(keep), "| fit", out$ft, "| DE", nrow(sig), "\n")
}
write_tsv(bind_rows(summ), file.path(base, "deseq2_summary.tsv"))
