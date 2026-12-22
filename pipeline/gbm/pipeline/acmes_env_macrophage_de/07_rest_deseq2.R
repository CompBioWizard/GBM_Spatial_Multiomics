#!/usr/bin/env Rscript
# DESeq2 for each output/v1/rest/<contrast>/pb: design ~ patient + env, 'rest' as reference (positive log2FC = higher in the environment group).
# Same settings as 02_deseq2.R.  Output: output/v1/rest/<contrast>/deseq2/.
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); setwd(here)
for (con in c("ACMES_vs_rest", "ACMES_vs_rest_min10", "MES_vs_rest", "AC_vs_rest")) {
  base <- file.path("output/v1/rest", con); out <- file.path(base, "deseq2"); if (dir.exists(out)) stop("refuse to overwrite ", out); dir.create(out)
  s <- as.data.frame(read_csv(file.path(base, "pb/samples.csv"), show_col_types = FALSE)); rownames(s) <- s$sample
  M <- as.matrix(read.csv(file.path(base, "pb/counts.csv"), row.names = 1, check.names = FALSE)); stopifnot(identical(colnames(M), s$sample))
  s$patient <- factor(s$patient); s$env <- factor(s$env, levels = c("rest", "env")); stopifnot(all(table(s$patient, s$env) == 1))
  n <- nlevels(s$patient); keep <- rowSums(M >= 10) >= n
  dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + env)
  dds <- estimateSizeFactors(dds, type = "ratio"); dds <- estimateDispersions(dds, fitType = "parametric"); dds <- nbinomWaldTest(dds)
  r <- results(dds, name = "env_env_vs_rest", independentFiltering = TRUE, alpha = 0.05)
  sh <- lfcShrink(dds, coef = "env_env_vs_rest", type = "normal", quiet = TRUE)
  res <- tibble(gene = rownames(M), prefiltered_out = !keep) |>
    left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE, stat = r$stat, pvalue = r$pvalue,
                     padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange), by = "gene") |> mutate(tested = !is.na(tested) & !is.na(pvalue))
  write_csv(res, file.path(out, "results.csv"))
  nc <- counts(dds, normalized = TRUE)
  pp <- sapply(levels(s$patient), function(p) log2((nc[, paste0(p, "__env")] + 0.5) / (nc[, paste0(p, "__rest")] + 0.5)))
  write.csv(data.frame(gene = rownames(nc), pp, check.names = FALSE), file.path(out, "per_patient_log2FC.csv"), row.names = FALSE)
  cat(con, "| patients", n, "| genes after pre-filter", sum(keep), "of", nrow(M), "| with padj", sum(!is.na(res$padj)), "| padj<0.05", sum(res$padj < 0.05, na.rm = TRUE),
      "| and |log2FC|>=0.5", sum(res$padj < 0.05 & abs(res$log2FC) >= 0.5, na.rm = TRUE), "\n")
}
