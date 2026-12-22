#!/usr/bin/env Rscript
# Fig 6 g.1 in DESeq2, MES-like source cells: design ~ patient + group, low as reference (positive log2FC = higher in MES-like cells next to
# TGFBI-high macrophages).
# Same settings as niche_macrophage_de/02_deseq2.R.  Output: output/v1/deseq2_mes/deseq2/
suppressPackageStartupMessages({ library(DESeq2); library(readr); library(dplyr) })
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); setwd(here)
out <- "output/v1/deseq2_mes/deseq2"; if (dir.exists(out)) stop("refuse to overwrite ", out); dir.create(out)
s <- as.data.frame(read_csv("output/v1/deseq2_mes/pb/samples.csv", show_col_types = FALSE)); rownames(s) <- s$sample
M <- as.matrix(read.csv("output/v1/deseq2_mes/pb/counts.csv", row.names = 1, check.names = FALSE)); stopifnot(identical(colnames(M), s$sample))
s$patient <- factor(s$patient); s$group <- factor(s$group, levels = c("low", "high")); stopifnot(all(table(s$patient, s$group) == 1))
n <- nlevels(s$patient); keep <- rowSums(M >= 10) >= n
dds <- DESeqDataSetFromMatrix(M[keep, , drop = FALSE], colData = s, design = ~ patient + group)
dds <- estimateSizeFactors(dds, type = "ratio"); dds <- estimateDispersions(dds, fitType = "parametric"); dds <- nbinomWaldTest(dds)
r <- results(dds, name = "group_high_vs_low", independentFiltering = TRUE, alpha = 0.05)
sh <- lfcShrink(dds, coef = "group_high_vs_low", type = "normal", quiet = TRUE)
res <- tibble(gene = rownames(M), prefiltered_out = !keep) |>
  left_join(tibble(gene = rownames(r), tested = TRUE, baseMean = r$baseMean, log2FC = r$log2FoldChange, lfcSE = r$lfcSE, stat = r$stat, pvalue = r$pvalue,
                   padj = r$padj, log2FC_shrunk_normal = sh$log2FoldChange), by = "gene") |> mutate(tested = !is.na(tested) & !is.na(pvalue))
write_csv(res, file.path(out, "results.csv"))
nc <- counts(dds, normalized = TRUE)
pp <- sapply(levels(s$patient), function(p) log2((nc[, paste0(p, "__high")] + 0.5) / (nc[, paste0(p, "__low")] + 0.5)))
write.csv(data.frame(gene = rownames(nc), pp, check.names = FALSE), file.path(out, "per_patient_log2FC.csv"), row.names = FALSE)
cat("patients", n, "| genes after pre-filter", sum(keep), "of", nrow(M), "| with padj", sum(!is.na(res$padj)), "| padj<0.05", sum(res$padj < 0.05, na.rm = TRUE),
    "| and |log2FC|>=0.5", sum(res$padj < 0.05 & abs(res$log2FC) >= 0.5, na.rm = TRUE), "| size factors", paste(round(sizeFactors(dds), 2), collapse = " "), "\n")
