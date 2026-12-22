#!/usr/bin/env Rscript
# DESeq2, macrophages in S4 vs S1 + S2 (same ROI), paired by patient: ~ patient + niche, S1S2 reference (positive log2FC = higher in S4).
# Same settings as the main DESeq2 analysis in gbm/pipeline/de (pre-filter counts >= 10 in >= n_patients samples; median-of-ratios; parametric
# dispersion; Wald; independent filtering alpha 0.05; lfcShrink normal as an extra column).  Output: output/v1/deseq2/
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); setwd(here)
out <- "output/v1/deseq2"; if (dir.exists(out)) stop("refuse to overwrite ", out); dir.create(out)
s <- as.data.frame(read_csv("output/v1/pb/samples.csv", show_col_types = FALSE)); rownames(s) <- s$sample
M <- as.matrix(read.csv("output/v1/pb/counts.csv", row.names = 1, check.names = FALSE)); stopifnot(identical(colnames(M), s$sample))
s$patient <- factor(s$patient); s$niche <- factor(s$niche, levels = c("S1S2", "S4")); stopifnot(all(table(s$patient, s$niche) == 1))
n <- nlevels(s$patient); keep <- rowSums(M >= 10) >= n
dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + niche)
dds <- estimateSizeFactors(dds, type = "ratio"); dds <- estimateDispersions(dds, fitType = "parametric"); dds <- nbinomWaldTest(dds)
r <- results(dds, name = "niche_S4_vs_S1S2", independentFiltering = TRUE, alpha = 0.05)
sh <- lfcShrink(dds, coef = "niche_S4_vs_S1S2", type = "normal", quiet = TRUE)
res <- tibble(gene = rownames(M), prefiltered_out = !keep) |>
  left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE, stat = r$stat, pvalue = r$pvalue,
                   padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange), by = "gene") |> mutate(tested = !is.na(tested) & !is.na(pvalue))
write_csv(res, file.path(out, "S4_vs_S1S2.csv"))
nc <- counts(dds, normalized = TRUE)
pp <- sapply(levels(s$patient), function(p) log2((nc[, paste0(p, "__S4")] + 0.5) / (nc[, paste0(p, "__S1S2")] + 0.5)))
write.csv(data.frame(gene = rownames(nc), pp, check.names = FALSE), file.path(out, "per_patient_log2FC.csv"), row.names = FALSE)
cat("patients", n, "| genes after pre-filter", sum(keep), "of", nrow(M), "| padj<0.05", sum(res$padj < 0.05, na.rm = TRUE),
    "| and |log2FC|>=0.5", sum(res$padj < 0.05 & abs(res$log2FC) >= 0.5, na.rm = TRUE), "| size factors", paste(round(sizeFactors(dds), 2), collapse = " "), "\n")
