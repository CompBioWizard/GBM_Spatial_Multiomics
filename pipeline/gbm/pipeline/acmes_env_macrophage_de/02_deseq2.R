#!/usr/bin/env Rscript
# DESeq2 for each contrast in output/v1/<contrast>/pb: design ~ patient + env, OPC/NPC environment as reference (positive log2FC = higher in
# the AC/MES, MES or AC environment).  Same settings as niche_macrophage_de/02_deseq2.R and the main DESeq2 analysis in gbm/pipeline/de:
# pre-filter counts >= 10 in >= n_patients samples, median-of-ratios size factors, parametric dispersion, Wald test, independent filtering
# (alpha 0.05), lfcShrink (normal) as an extra column.  Output: output/v1/<contrast>/deseq2/{results.csv, per_patient_log2FC.csv}.
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); setwd(here)
for (con in c("merged", "merged_min10", "MES", "AC")) {
  out <- file.path("output/v1", con, "deseq2"); if (dir.exists(out)) stop("refuse to overwrite ", out); dir.create(out)
  s <- as.data.frame(read_csv(file.path("output/v1", con, "pb/samples.csv"), show_col_types = FALSE)); rownames(s) <- s$sample
  M <- as.matrix(read.csv(file.path("output/v1", con, "pb/counts.csv"), row.names = 1, check.names = FALSE)); stopifnot(identical(colnames(M), s$sample))
  s$patient <- factor(s$patient); s$env <- factor(s$env, levels = c("OPCNPC", "env")); stopifnot(all(table(s$patient, s$env) == 1))
  n <- nlevels(s$patient); keep <- rowSums(M >= 10) >= n
  dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + env)
  dds <- estimateSizeFactors(dds, type = "ratio"); dds <- estimateDispersions(dds, fitType = "parametric"); dds <- nbinomWaldTest(dds)
  r <- results(dds, name = "env_env_vs_OPCNPC", independentFiltering = TRUE, alpha = 0.05)
  sh <- lfcShrink(dds, coef = "env_env_vs_OPCNPC", type = "normal", quiet = TRUE)
  res <- tibble(gene = rownames(M), prefiltered_out = !keep) |>
    left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE, stat = r$stat, pvalue = r$pvalue,
                     padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange), by = "gene") |> mutate(tested = !is.na(tested) & !is.na(pvalue))
  write_csv(res, file.path(out, "results.csv"))
  nc <- counts(dds, normalized = TRUE); g <- unique(s$group[s$env == "env"])
  pp <- sapply(levels(s$patient), function(p) log2((nc[, paste0(p, "__", g)] + 0.5) / (nc[, paste0(p, "__OPCNPC")] + 0.5)))
  write.csv(data.frame(gene = rownames(nc), pp, check.names = FALSE), file.path(out, "per_patient_log2FC.csv"), row.names = FALSE)
  cat(con, "| patients", n, "| genes after pre-filter", sum(keep), "of", nrow(M), "| padj<0.05", sum(res$padj < 0.05, na.rm = TRUE),
      "| and |log2FC|>=0.5", sum(res$padj < 0.05 & abs(res$log2FC) >= 0.5, na.rm = TRUE), "| size factors", paste(round(sizeFactors(dds), 2), collapse = " "), "\n")
}
