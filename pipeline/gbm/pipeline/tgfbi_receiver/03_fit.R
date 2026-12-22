#!/usr/bin/env Rscript
# A main, B same-unit, D nuclear (pseudobulk; TGFBI excluded from tests and library), C limma on per-patient covariate-adjusted betas.
suppressPackageStartupMessages({library(edgeR); library(limma)})
args <- commandArgs(trailingOnly=FALSE); base <- dirname(normalizePath(sub('^--file=', '', args[grepl('^--file=', args)])))
inp <- file.path(base, 'output/v1/prepared'); cm <- file.path(base, 'output/v1/cell_models'); out <- file.path(base, 'output/v1/fits')
stopifnot(file.exists(file.path(inp, 'PREPARED.json')), dir.exists(cm), !dir.exists(out)); dir.create(out)
s <- read.delim(file.path(inp, 'samples.tsv')); M <- as.matrix(read.csv(file.path(inp, 'counts.csv'), row.names=1, check.names=FALSE))
stopifnot(identical(colnames(M), s$sample_id)); M <- M[rownames(M) != 'TGFBI', ]
res <- list(); pat <- list(); keepA <- NULL
limfit <- function(D, Amean) { fit <- lmFit(D, matrix(1, ncol(D), 1)); fit$Amean <- Amean; fit <- eBayes(fit, trend=TRUE)
  topTable(fit, coef=1, number=Inf, sort.by='none') }
for (an in c('A_main', 'B_same_unit', 'D_nuclear')) {
  meta <- s[s$analysis == an, ]; m <- M[, meta$sample_id, drop=FALSE]
  keep <- rowSums(m >= 10) >= ncol(m) / 2; if (an == 'A_main') keepA <- rownames(m)[keep]
  L <- cpm(calcNormFactors(DGEList(m), method='TMM'), log=TRUE, prior.count=2)[keep, , drop=FALSE]
  meta$key <- if (an == 'B_same_unit') paste(meta$roi, meta$unit, sep='|') else meta$roi
  keys <- sort(unique(meta$key))
  R <- sapply(keys, function(k) L[, meta$sample_id[meta$key == k & meta$condition == 'high']] - L[, meta$sample_id[meta$key == k & meta$condition == 'low']])
  R <- matrix(R, nrow=nrow(L), dimnames=list(rownames(L), keys)); kr <- meta$roi[match(keys, meta$key)]
  Rr <- sapply(sort(unique(kr)), function(r) rowMeans(R[, kr == r, drop=FALSE])); Rr <- matrix(Rr, nrow=nrow(L), dimnames=list(rownames(L), sort(unique(kr))))
  rp <- meta$patient[match(colnames(Rr), meta$roi)]; pats <- sort(unique(rp))
  D <- sapply(pats, function(p) rowMeans(Rr[, rp == p, drop=FALSE])); D <- matrix(D, nrow=nrow(L), dimnames=list(rownames(L), pats))
  tt <- limfit(D, rowMeans(L))
  z <- data.frame(analysis=an, gene=rownames(D), logFC=rowMeans(D), P.Value=tt$P.Value, n_patients=ncol(D), n_pos=rowSums(D > 0))
  z$q_family <- p.adjust(z$P.Value, 'BH'); res[[an]] <- z
  for (p in pats) pat[[length(pat) + 1]] <- data.frame(analysis=an, patient=p, gene=rownames(D), effect=D[, p])
}
Bt <- as.matrix(read.delim(file.path(cm, 'C_patient_betas.tsv'), row.names=1, check.names=FALSE)); Am <- read.delim(file.path(cm, 'C_amean.tsv'), row.names=1)
g <- intersect(keepA, rownames(Bt)); D <- Bt[g, , drop=FALSE]; tt <- limfit(D, Am[g, 'Amean'])
z <- data.frame(analysis='C_adjusted', gene=g, logFC=rowMeans(D), P.Value=tt$P.Value, n_patients=ncol(D), n_pos=rowSums(D > 0)); z$q_family <- p.adjust(z$P.Value, 'BH')
res[['C']] <- z; for (p in colnames(D)) pat[[length(pat) + 1]] <- data.frame(analysis='C_adjusted', patient=p, gene=g, effect=D[, p])
A <- do.call(rbind, res); write.table(A, file.path(out, 'gene_results.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(do.call(rbind, pat), file.path(out, 'patient_effects.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
# A must reproduce the old receiver-auxiliary fit
old <- read.delim(file.path(dirname(base), 'tgfbi_sender_de/output/v1/fits/gene_results.tsv')); old <- old[old$variant == 'matched' & old$state == 'macrophage-like', ]
mA <- merge(res[['A_main']], old[, c('gene', 'logFC', 'P.Value')], by='gene', suffixes=c('', '_old'))
stopifnot(nrow(mA) == nrow(res[['A_main']]), max(abs(mA$logFC - mA$logFC_old)) < 1e-8, max(abs(mA$P.Value - mA$P.Value_old)) < 1e-8)
capture.output(sessionInfo(), file=file.path(out, 'sessionInfo.txt')); cat('done; A reproduces old fit for', nrow(mA), 'genes\n')
