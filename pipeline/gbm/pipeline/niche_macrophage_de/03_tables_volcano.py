#!/usr/bin/env python3
"""Tables and volcano plot for S4 vs S1 + S2 macrophages.  DE = tested & padj < 0.05 & |log2FC| >= 0.5; per-patient direction; spill-over flag as
myeloid_de/02_tables.py (GENE_SET_v1.1 lineage marker of a non-myeloid lineage, or highest-expressing GBM class of another lineage >= 5x macrophage).
Output: output/v1/{all_genes.tsv, de_genes.tsv, volcano_draft.png/.pdf}"""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent; ROOT = B.parents[2]; OUT = B / "output/v1"
for f in ["all_genes.tsv", "de_genes.tsv", "volcano_draft.png"]: assert not (OUT / f).exists()
sys.path.insert(0, str(ROOT / "myeloid_de")); from common import lineage
G = json.load(open(ROOT / "State/GENE_SET_v1.1.json"))["identity_admixture_check_not_in_state_signatures"]; LIN = {g: k for k, v in G.items() for g in v}
R = pd.read_csv(OUT / "deseq2/S4_vs_S1S2.csv"); PP = pd.read_csv(OUT / "deseq2/per_patient_log2FC.csv").set_index("gene")
E = pd.read_csv(OUT / "celltype_expression.tsv", sep="\t", index_col=0); types = [t for t in E.columns if t != "Low-RNA (QC)"]
R["n_patients"] = PP.shape[1]
R["n_same_direction"] = [int((np.sign(PP.loc[g]) == np.sign(l)).sum()) if (t and g in PP.index) else np.nan for g, l, t in zip(R.gene, R.log2FC, R.tested)]
R["lineage_marker"] = R.gene.map(LIN); R["lineage_marker_flag"] = R.lineage_marker.notna() & (R.lineage_marker != "myeloid")
Ee = E.loc[R.gene, types]; R["highest_type"] = Ee.idxmax(1).to_numpy(); R["fold_highest_vs_macrophage"] = (Ee.max(1) / (E.loc[R.gene, "macrophage-like"] + 1e-3)).to_numpy()
R["expression_flag"] = (R.highest_type.map(lineage) != "myeloid") & (R.fold_highest_vs_macrophage >= 5); R["possible_spillover"] = R.lineage_marker_flag | R.expression_flag
R["de_gene"] = R.tested & (R.padj < .05) & (R.log2FC.abs() >= .5); R["direction"] = np.where(R.log2FC > 0, "S4-up", "S1S2-up")
R.to_csv(OUT / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
D = R[R.de_gene].sort_values("log2FC", ascending=False)
D[["gene", "direction", "log2FC", "padj", "n_same_direction", "n_patients", "possible_spillover", "highest_type", "fold_highest_vs_macrophage"]].to_csv(OUT / "de_genes.tsv", sep="\t", index=False, float_format="%.4g")
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
T = R[R.tested].copy(); T["nlp"] = -np.log10(T.padj.clip(lower=1e-30).fillna(1))
fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
ns = T[~T.de_gene]; ax.scatter(ns.log2FC, ns.nlp, s=5, color="#c7c7c7", lw=0)
for flag, face in ((False, None), (True, "none")):
    d = T[T.de_gene & (T.possible_spillover == flag)]
    col = np.where(d.log2FC > 0, "#c44e52", "#4c72b0")
    ax.scatter(d.log2FC, d.nlp, s=14, facecolors=col if face is None else "none", edgecolors=col, lw=.7)
for r in T[T.de_gene].itertuples(): ax.text(r.log2FC, r.nlp + .08, r.gene, fontsize=6, ha="center", va="bottom")
ax.axhline(-np.log10(.05), color="black", lw=.5, ls=(0, (2, 2))); [ax.axvline(v, color="0.7", lw=.5, ls=(0, (2, 2))) for v in (-.5, .5)]
ax.set_xlabel("log2FC, macrophages in S4 vs S1 + S2 (same ROI)"); ax.set_ylabel("−log10 adjusted P")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.text(.02, .98, f"{T.shape[0]} genes tested, {len(D)} DE; 4 patients\nfilled: macrophage gene; open: possible spill-over", transform=ax.transAxes, va="top", fontsize=6)
fig.tight_layout(); [fig.savefig(OUT / f"volcano_draft.{e}", dpi=300) for e in ("png", "pdf")]
pd.set_option("display.width", 200)
print(D[["gene", "direction", "log2FC", "padj", "n_same_direction", "possible_spillover", "highest_type"]].round(3).to_string(index=False))
print("DE", len(D), "| S4-up", int((D.log2FC > 0).sum()), "| possible spill-over", int(D.possible_spillover.sum()), "| macrophage genes (not flagged)", int((~D.possible_spillover).sum()))
