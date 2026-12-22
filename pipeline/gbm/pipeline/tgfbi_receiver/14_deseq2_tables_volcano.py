#!/usr/bin/env python3
"""Fig 6 f in DESeq2: DE table (tested & padj < 0.05 & |log2FC| >= 0.5), comparison with limma main analysis A, volcano plot (direction only).
Output: output/v1/deseq2_main/{all_genes.tsv, de_genes.tsv, compare_limma.tsv, COMPARE.txt, volcano.{png,pdf}} (refuses to overwrite)."""
from pathlib import Path
import sys
import numpy as np, pandas as pd, matplotlib
from scipy import stats
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent; OUT = B / "output/v1/deseq2_main"; assert not (OUT / "all_genes.tsv").exists()
sys.path.insert(0, str(B.parent / "acmes_env_macrophage_de")); from volcano_common import draw_updown, repel
R = pd.read_csv(OUT / "deseq2/results.csv"); P = pd.read_csv(OUT / "deseq2/per_patient_log2FC.csv").set_index("gene")
R["n_patients"] = P.shape[1]
R["n_concordant"] = R.gene.map(lambda z: int((np.sign(P.loc[z]) == np.sign(R.set_index("gene").at[z, "log2FC"])).sum()) if z in P.index else np.nan)
R["de_gene"] = R.tested & (R.padj < .05) & (R.log2FC.abs() >= .5)
R.to_csv(OUT / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
D = R[R.de_gene].sort_values("log2FC", ascending=False); D.to_csv(OUT / "de_genes.tsv", sep="\t", index=False, float_format="%.4g")
A = pd.read_csv(B / "output/v1/fits/gene_results.tsv", sep="\t"); A = A[A.analysis == "A_main"].set_index("gene")
A["de_limma"] = (A.q_family < .05) & (A.logFC.abs() >= .5)
J = R.set_index("gene").join(A[["logFC", "q_family", "n_pos", "de_limma"]], how="outer")
J["de_deseq2"] = J.de_gene.fillna(False).astype(bool); J["de_limma"] = J.de_limma.fillna(False).astype(bool)
both = J[J.tested.fillna(False).astype(bool) & J.logFC.notna()]
J.reset_index().to_csv(OUT / "compare_limma.tsv", sep="\t", index=False, float_format="%.4g")
r_p = stats.pearsonr(both.log2FC, both.logFC)[0]; r_s = stats.spearmanr(both.log2FC, both.logFC)[0]
lines = [f"DESeq2: {int(R.tested.sum())} tested, {int(R.padj.notna().sum())} with padj, {len(D)} DE "
         f"({int((D.log2FC > 0).sum())} higher in TGFBI-high, {int((D.log2FC < 0).sum())} higher in TGFBI-low)",
         f"limma A: {len(A)} tested, {int(A.de_limma.sum())} DE",
         f"genes tested by both: {len(both)}; log2FC correlation Pearson {r_p:.3f}, Spearman {r_s:.3f}",
         "limma DE genes in DESeq2:"]
for g in A.index[A.de_limma]:
    q = J.loc[g]; lines.append(f"  {g:8s} limma {q.logFC:+.2f} q {q.q_family:.3g} | DESeq2 {q.log2FC:+.2f} padj {q.padj:.3g} ({q.n_concordant:.0f}/8) "
                               f"{'DE' if q.de_deseq2 else ('not DE' if q.tested else 'not tested')}")
lines.append("DE only in DESeq2: " + ", ".join(f"{g} {J.at[g, 'log2FC']:+.2f} (limma {J.at[g, 'logFC']:+.2f}, q {J.at[g, 'q_family']:.2g})"
                                               if pd.notna(J.at[g, 'logFC']) else f"{g} {J.at[g, 'log2FC']:+.2f} (not in limma)" for g in D.gene if not J.at[g, "de_limma"]))
lines.append("DE only in limma: " + (", ".join(g for g in A.index[A.de_limma] if not J.at[g, "de_deseq2"]) or "none"))
lines.append("All DESeq2 DE genes: " + ", ".join(f"{g} {v:+.2f} ({n:.0f}/8)" for g, v, n in zip(D.gene, D.log2FC, D.n_concordant)))
(OUT / "COMPARE.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
fig, ax = plt.subplots(figsize=(95 / 25.4, 85 / 25.4)); T = R[R.tested]
it, n_na = draw_updown(ax, T, "log2FC", "padj", f"TGFBI-high vs -low macrophages, DESeq2\n8 patients ({n_na_ if (n_na_ := int(T.padj.isna().sum())) else 0} genes without adjusted P not shown)",
                       "log2FC, TGFBI-high vs -low", "higher in TGFBI-high", "higher in TGFBI-low")
ax.legend(fontsize=6, frameon=False, loc="upper left"); fig.tight_layout(); repel(ax, it)
[fig.savefig(OUT / f"volcano.{e}", dpi=300) for e in ("png", "pdf")]
