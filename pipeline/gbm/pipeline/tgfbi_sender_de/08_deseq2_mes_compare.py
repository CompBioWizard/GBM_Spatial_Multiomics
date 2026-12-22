#!/usr/bin/env python3
"""Fig 6 g.1 in DESeq2: tables, comparison with the limma screen on the 36 pre-specified signalling genes, decision on the three candidates
(VCAM1, POSTN, THBS1: retained if log2FC > 0 and nominal P < 0.05), volcano plot of the 36 genes (nominal P, as in g.1).
Output: output/v1/deseq2_mes/{all_genes.tsv, signalling36.tsv, DECISION.txt, volcano36.{png,pdf}} (refuses to overwrite)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
from scipy import stats
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent; OUT = B / "output/v1/deseq2_mes"; assert not (OUT / "DECISION.txt").exists()
fig_src = (B.parents[2] / "Figures/Figure6_Macrophage/scripts/figure6_v33.py").read_text()
SIG = sorted(eval(fig_src[fig_src.index('SIG = set("') + 6: fig_src.index('".split())') + 10]))   # exactly the figure's list
L0 = pd.read_csv(B / "output/v1/fits/gene_results.tsv", sep="\t"); assert L0[(L0.variant == "matched") & (L0.state == "MES-like") & L0.gene.isin(SIG)].shape[0] == 36
R = pd.read_csv(OUT / "deseq2/results.csv"); P = pd.read_csv(OUT / "deseq2/per_patient_log2FC.csv").set_index("gene")
R["n_patients"] = P.shape[1]
R["n_concordant"] = R.gene.map(lambda z: int((np.sign(P.loc[z]) == np.sign(R.set_index("gene").at[z, "log2FC"])).sum()) if z in P.index else np.nan)
R.to_csv(OUT / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
L = pd.read_csv(B / "output/v1/fits/gene_results.tsv", sep="\t"); L = L[(L.variant == "matched") & (L.state == "MES-like")].set_index("gene")
S36 = R[R.gene.isin(SIG) & R.tested].set_index("gene").join(L[["logFC", "P.Value", "q_family"]], how="outer")
S36 = S36.loc[[g for g in S36.index if g in SIG]]
S36.reset_index().to_csv(OUT / "signalling36.tsv", sep="\t", index=False, float_format="%.4g")
both = R[R.tested].set_index("gene").join(L[["logFC"]], how="inner")
lines = [f"DESeq2 MES-like: {int(R.tested.sum())} tested, padj < 0.05: " + ", ".join(f"{g} {v:+.2f} (padj {q:.3g}, {n:.0f}/6)" for g, v, q, n in
         R[R.padj < .05][["gene", "log2FC", "padj", "n_concordant"]].itertuples(index=False)),
         f"limma MES-like: {len(L)} tested, q_family < 0.05: {int((L.q_family < .05).sum())}",
         f"log2FC correlation over {len(both)} genes tested by both: Pearson {stats.pearsonr(both.log2FC, both.logFC)[0]:.3f}, Spearman {stats.spearmanr(both.log2FC, both.logFC)[0]:.3f}",
         f"36-gene set: DESeq2 tested {int(S36.log2FC.notna().sum())}, limma tested {int(S36.logFC.notna().sum())}",
         "36 genes with nominal P < 0.05, DESeq2: " + ", ".join(f"{g} {r.log2FC:+.2f} P {r.pvalue:.3g} ({r.n_concordant:.0f}/6)" for g, r in S36[S36.pvalue < .05].sort_values("pvalue").iterrows()),
         "36 genes with nominal P < 0.05, limma:  " + ", ".join(f"{g} {r.logFC:+.2f} P {r['P.Value']:.3g}" for g, r in S36[S36["P.Value"] < .05].sort_values("P.Value").iterrows())]
ok = []
for g in ["VCAM1", "POSTN", "THBS1"]:
    r = S36.loc[g]; passed = bool(r.log2FC > 0 and r.pvalue < .05); ok.append(passed)
    lines.append(f"  candidate {g}: DESeq2 {r.log2FC:+.2f} P {r.pvalue:.3g} padj {r.padj:.3g} ({r.n_concordant:.0f}/6) | limma {r.logFC:+.2f} P {r['P.Value']:.3g} -> {'kept' if passed else 'NOT kept'}")
new = [g for g in S36.index[(S36.pvalue < .05)] if g not in ("VCAM1", "POSTN", "THBS1")]
lines.append("New 36-gene hits in DESeq2 (shown, not added as candidates): " + (", ".join(f"{g} {S36.at[g, 'log2FC']:+.2f}" for g in new) or "none"))
lines.append("DECISION: " + ("all three candidates kept -> g.1 can switch to the DESeq2 volcano" if all(ok) else "not all candidates kept -> keep the limma g.1, DESeq2 to Extended Data"))
(OUT / "DECISION.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5})
fig, axs = plt.subplots(1, 2, figsize=(120 / 25.4, 55 / 25.4))
for ax, (xcol, pcol, ttl) in zip(axs, (("logFC", "P.Value", "limma (current g.1)"), ("log2FC", "pvalue", "DESeq2"))):
    d = S36.dropna(subset=[xcol, pcol]); nl = -np.log10(d[pcol]); hit = (d[pcol] < .05)
    ax.scatter(d[xcol][~hit], nl[~hit], s=6, color="#c7c7c7", edgecolor="#8c8c8c", lw=.25); ax.scatter(d[xcol][hit], nl[hit], s=10, color="#7b3fa0", lw=0)
    for g in d.index[hit]: ax.text(d.at[g, xcol] + .05, nl[g], g, fontsize=6, va="center")
    ax.axhline(-np.log10(.05), color="black", lw=.5, ls=(0, (2, 1.5))); ax.axvline(0, color="0.7", lw=.5)
    ax.set_title(f"{ttl}: {len(d)} of the 36 genes", fontsize=6.5, loc="left"); ax.set_xlabel("MES log2FC, next to TGFBI-high − low macrophages"); ax.set_ylabel("−log10 P (nominal)")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); [fig.savefig(OUT / f"volcano36.{e}", dpi=300) for e in ("png", "pdf")]
