#!/usr/bin/env python3
"""Tables and volcano plots for the 'vs rest' contrasts; direction-only colouring, genes without adjusted P are not drawn.
DE gene = tested & padj < 0.05 & |log2FC| >= 0.5.  Region weights: share of Core cells in each group.
Output: output/v1/rest/<contrast>/{all_genes.tsv, de_genes.tsv}, output/v1/rest/{SUMMARY.tsv, volcano_all.{png,pdf}} (refuses to overwrite)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from volcano_common import draw_updown, repel
B = Path(__file__).resolve().parent; OUT = B / "output/v1/rest"; assert not (OUT / "SUMMARY.tsv").exists()
CONS = {"ACMES_vs_rest": "AC/MES", "ACMES_vs_rest_min10": "AC/MES", "MES_vs_rest": "MES", "AC_vs_rest": "AC"}
KEY = ["GPNMB", "TGFBI", "CD163", "TREM2", "APOE", "LYVE1", "ITGB2", "P2RY12", "CX3CR1", "P2RY13", "CCL4"]
summ, res = [], {}
for con, lab in CONS.items():
    d = OUT / con; R = pd.read_csv(d / "deseq2/results.csv"); P = pd.read_csv(d / "deseq2/per_patient_log2FC.csv").set_index("gene")
    R["n_patients"] = P.shape[1]
    R["n_concordant"] = R.gene.map(lambda z: int((np.sign(P.loc[z]) == np.sign(R.set_index("gene").at[z, "log2FC"])).sum()) if z in P.index else np.nan)
    R["de_gene"] = R.tested & (R.padj < .05) & (R.log2FC.abs() >= .5)
    R.to_csv(d / "all_genes.tsv", sep="\t", index=False, float_format="%.4g"); D = R[R.de_gene].sort_values("log2FC", ascending=False)
    D.to_csv(d / "de_genes.tsv", sep="\t", index=False, float_format="%.4g"); res[con] = R
    W = pd.read_csv(d / "cells_per_roi.tsv", sep="\t"); W["core"] = W.roi.str.endswith("_Core")
    core = {g: round(100 * W.loc[W.core, g].sum() / W[g].sum(), 1) for g in ("env", "rest")}
    j = lambda q: ", ".join(f"{z} {v:+.2f} ({n:.0f}/{P.shape[1]})" for z, v, n in zip(q.gene, q.log2FC, q.n_concordant))
    K = R.set_index("gene").reindex(KEY)
    summ.append(dict(contrast=con, patients=";".join(P.columns), tested=int(R.tested.sum()), with_padj=int(R.padj.notna().sum()), de=len(D),
                     up=j(D[D.log2FC > 0]), down=j(D[D.log2FC < 0]), core_share_env=core["env"], core_share_rest=core["rest"],
                     key_genes="; ".join(f"{g} {r.log2FC:+.2f} padj {r.padj:.2g} ({r.n_concordant:.0f}/{P.shape[1]})" for g, r in K.iterrows() if pd.notna(r.log2FC))))
    print(f"\n{con} ({P.shape[1]} patients): tested {int(R.tested.sum())}, DE {len(D)} | Core share env {core['env']}%, rest {core['rest']}%\n"
          f"  up: {j(D[D.log2FC > 0])}\n  down: {j(D[D.log2FC < 0])}\n  key: {summ[-1]['key_genes']}")
pd.DataFrame(summ).to_csv(OUT / "SUMMARY.tsv", sep="\t", index=False)
fig, axs = plt.subplots(1, 4, figsize=(183 / 25.4, 72 / 25.4)); its = []
for i, (ax, (con, lab)) in enumerate(zip(axs, CONS.items())):
    T = res[con][res[con].tested]; n = int(T.n_patients.iloc[0])
    it, n_na = draw_updown(ax, T, "log2FC", "padj", f"{lab} vs rest\n{n} patients{', ≥ 10 per group' if con.endswith('min10') else ''}",
                           f"log2FC, {lab} vs rest", f"higher in {lab}", "higher in rest", ylabel="−log10 adjusted P" if i == 0 else "")
    ax.legend(fontsize=6, frameon=False, loc="upper left"); its.append(it)
fig.tight_layout(); [repel(a, i) for a, i in zip(axs, its)]; [fig.savefig(OUT / f"volcano_all.{e}", dpi=300) for e in ("png", "pdf")]
