"""Tables for the DESeq2-main DE (05_deseq2_main.R).  Written before looking at the per-gene results.
DE gene = tested, padj < 0.05 and |log2FC| >= 0.5 (MLE log2FC; the normal-shrunk value is reported alongside).  Annotations copied from
results/all_genes_long.tsv (built by 04_intersect.py on the same pseudo-bulk data): highest_type, fold_highest_vs_group, lineage_marker,
possible_spillover.  Per-patient direction: share of pairs whose per-patient log2FC has the sign of the DESeq2 log2FC.
Comparison with the earlier DESeq2 run that used edgeR::filterByExpr for gene filtering (deseq2/, columns deseq2_* of all_genes_long.tsv): DE calls
per group and per gene, with the reason when a call changed (not tested in one version / padj crossing 0.05 / |log2FC| crossing 0.5).
Outputs (results_deseq2_main/): all_genes.tsv, de_genes.tsv, compare_old_filter.tsv, summary.txt"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; IN = H / "deseq2_main"; OUT = H / "results_deseq2_main"; OUT.mkdir(exist_ok=True)
ov = pd.read_csv(H / "pb_overview.tsv", sep="\t"); ov = ov[ov.tested]
OLD = pd.read_csv(H / "results/all_genes_long.tsv", sep="\t")
ANN = OLD[["gene", "group", "highest_type", "fold_highest_vs_group", "lineage_marker", "possible_spillover", "deseq2_log2FC", "deseq2_padj", "tested"]].rename(columns={"tested": "tested_old"})
rows = []
for g, f in zip(ov.group, ov.file):
    R = pd.read_csv(IN / f"{f}.csv"); R["group"] = g
    PP = pd.read_csv(IN / f"{f}_per_patient_log2FC.csv").set_index("gene")
    R["n_pairs"] = PP.shape[1]
    sd = np.sign(R.log2FC.to_numpy())[:, None]; pp = PP.reindex(R.gene).to_numpy()
    R["n_pairs_same_direction"] = np.where(R.tested, (np.sign(pp) == sd).sum(1), np.nan)
    rows.append(R)
A = pd.concat(rows, ignore_index=True).merge(ANN, on=["gene", "group"], how="left")
A["de_gene"] = A.tested & (A.padj < 0.05) & (A.log2FC.abs() >= 0.5)
A["direction"] = np.where(A.log2FC < 0, "Core-up", "Edge-up")
A["de_old_filter"] = A.tested_old.fillna(False).astype(bool) & (A.deseq2_padj < 0.05) & (A.deseq2_log2FC.abs() >= 0.5)
A.to_csv(OUT / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
cols = ["group", "gene", "direction", "log2FC", "log2FC_shrunk_normal", "padj", "baseMean", "n_pairs_same_direction", "n_pairs", "possible_spillover", "highest_type", "fold_highest_vs_group", "lineage_marker"]
D = A[A.de_gene].sort_values(["group", "direction", "log2FC"]); D[cols].to_csv(OUT / "de_genes.tsv", sep="\t", index=False, float_format="%.4g")
C = A[A.de_gene != A.de_old_filter].copy()
def why(r):
    if not r.tested: return "not tested now (DESeq2 pre-filter removed it)"
    if not r.tested_old: return "not tested before (filterByExpr removed it)"
    if (r.padj < 0.05) != (r.deseq2_padj < 0.05): return f"padj {r.deseq2_padj:.3g} -> {r.padj:.3g}"
    return f"|log2FC| {abs(r.deseq2_log2FC):.2f} -> {abs(r.log2FC):.2f}"
C["reason"] = [why(r) for r in C.itertuples()]
C[["group", "gene", "de_old_filter", "de_gene", "reason", "deseq2_padj", "padj", "deseq2_log2FC", "log2FC"]].to_csv(OUT / "compare_old_filter.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 220); L = []
S = A.groupby("group", sort=False).agg(n_pairs=("n_pairs", "max"), tested=("tested", "sum"), de=("de_gene", "sum"), de_core_up=("de_gene", lambda s: int((s & (A.loc[s.index, "log2FC"] < 0)).sum())),
                                       de_edge_up=("de_gene", lambda s: int((s & (A.loc[s.index, "log2FC"] > 0)).sum())), de_old=("de_old_filter", "sum"),
                                       de_all_pairs_agree=("de_gene", lambda s: int((s & (A.loc[s.index, "n_pairs_same_direction"] == A.loc[s.index, "n_pairs"])).sum())),
                                       de_possible_spillover=("de_gene", lambda s: int((s & A.loc[s.index, "possible_spillover"].fillna(False).astype(bool)).sum())))
L.append("DE genes per group (DESeq2 own filtering) vs the earlier run with edgeR::filterByExpr:\n" + S.to_string())
L.append(f"\nunique DE genes: {D.gene.nunique()} (gene x group {len(D)}); before: {A.loc[A.de_old_filter, 'gene'].nunique()} ({int(A.de_old_filter.sum())})")
L.append("\ncalls that changed:\n" + C[["group", "gene", "de_old_filter", "de_gene", "reason"]].to_string(index=False))
L.append("\nDE genes:\n" + D[["group", "gene", "direction", "log2FC", "padj", "n_pairs_same_direction", "n_pairs", "possible_spillover", "highest_type"]].round(4).to_string(index=False))
txt = "\n".join(L); open(OUT / "summary.txt", "w").write(txt); print(txt)
