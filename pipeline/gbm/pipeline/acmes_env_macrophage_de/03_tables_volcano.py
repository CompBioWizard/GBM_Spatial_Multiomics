#!/usr/bin/env python3
"""DE tables, direction-aware mixing labels and volcano plots for the four environment contrasts.
DE gene = tested & padj < 0.05 & |log2FC| >= 0.5; n_concordant = patients whose per-patient log2FC has the sign of the pooled log2FC.
Mixing label (distance-based neighbours): up-group = environment group if log2FC > 0, else OPC/NPC; neighbours = non-macrophage, non-QC cells
within 50 um of any up-group macrophage in the contrast's ROIs (each cell once; patient-equal mean of per-patient mean CP10k); macrophage
expression = patient-equal mean CP10k of both groups' macrophages.  mixing_possible = neighbours > macrophages.  A 20 um column is reported
as a sensitivity only.
Output: output/v1/<contrast>/{all_genes.tsv, de_genes.tsv}, output/v1/volcano_all.{png,pdf}, output/v1/SUMMARY.tsv"""
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, matplotlib
from scipy.spatial import cKDTree
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent; PIPE = B.parent; OUT = B / "output/v1"; assert not (OUT / "SUMMARY.tsv").exists()
CONS = ["merged", "merged_min10", "MES", "AC"]; GRP = {"merged": "ACMES", "merged_min10": "ACMES", "MES": "MES", "AC": "AC"}
x = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad"); x = x[x.obs.annotation.astype(str).values != "Low-RNA (QC)"].copy(); genes = list(x.var_names)
o = x.obs[["sample", "patient", "annotation", "x_centroid", "y_centroid"]].copy(); o.columns = ["roi", "patient", "ann", "x", "y"]
for c in ["roi", "patient", "ann"]: o[c] = o[c].astype(str)
C = sp.csr_matrix(x.layers["counts"]).astype(float); N = sp.diags(1e4 / np.maximum(np.asarray(C.sum(1)).ravel(), 1)) @ C
pos = pd.Series(np.arange(x.n_obs), index=x.obs_names.astype(str)); M = pd.read_csv(OUT / "macrophages.tsv.gz", sep="\t", index_col=0)
def pmean(idx):   # patient-equal mean CP10k over cell positions idx
    pats = o.patient.to_numpy()[idx]; return np.mean([np.asarray(N[idx[pats == p]].mean(0)).ravel() for p in np.unique(pats)], axis=0)
def neighbours(mac_ids, rois, r):
    keep = []
    for roi in rois:
        cand = np.flatnonzero((o.roi == roi).to_numpy() & (o.ann != "macrophage-like").to_numpy()); mi = pos.loc[[m for m in mac_ids if M.at[m, "roi"] == roi]].to_numpy()
        hit = cKDTree(o[["x", "y"]].to_numpy()[mi]).query_ball_point(o[["x", "y"]].to_numpy()[cand], r, return_length=True) > 0; keep.append(cand[hit])
    return np.concatenate(keep)
summ, res = [], {}
for con in CONS:
    col = "env_merged" if con.startswith("merged") else f"env_{con}"; g = GRP[con]
    S = pd.read_csv(OUT / con / "pb/samples.csv"); rois = sorted({r for v in S.rois for r in v.split(";")})
    R = pd.read_csv(OUT / con / "deseq2/results.csv"); P = pd.read_csv(OUT / con / "deseq2/per_patient_log2FC.csv").set_index("gene")
    R["n_patients"] = P.shape[1]; R["n_concordant"] = R.gene.map(lambda z: int((np.sign(P.loc[z]) == np.sign(R.set_index("gene").at[z, "log2FC"])).sum()) if z in P.index else np.nan)
    R["de_gene"] = R.tested & (R.padj < .05) & (R.log2FC.abs() >= .5)
    mac = M[M.roi.isin(rois) & M[col].isin([g, "OPCNPC"])]; gi = [genes.index(z) for z in R.gene]
    R["macrophage_cp10k"] = pmean(pos.loc[mac.index].to_numpy())[gi]
    for r_um in (50, 20):
        for side in (g, "OPCNPC"): R[f"nb{r_um}_{side}_cp10k"] = pmean(neighbours(mac.index[mac[col] == side], rois, r_um))[gi]
        R[f"nb{r_um}_up_cp10k"] = np.where(R.log2FC > 0, R[f"nb{r_um}_{g}_cp10k"], R[f"nb{r_um}_OPCNPC_cp10k"])
    R["up_group"] = np.where(R.log2FC > 0, g, "OPCNPC"); R["mixing_possible"] = R.nb50_up_cp10k > R.macrophage_cp10k
    R["mixing_possible_20um"] = R.nb20_up_cp10k > R.macrophage_cp10k
    R.to_csv(OUT / con / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
    D = R[R.de_gene].sort_values("log2FC", ascending=False); D.to_csv(OUT / con / "de_genes.tsv", sep="\t", index=False, float_format="%.4g"); res[con] = R
    j = lambda d: ", ".join(f"{z} {v:+.2f} ({n:.0f}/{len(P.columns)})" for z, v, n in zip(d.gene, d.log2FC, d.n_concordant))
    summ.append(dict(contrast=con, patients=";".join(P.columns), rois=";".join(rois), tested=int(R.tested.sum()), de=len(D),
                     cannot_explain=j(D[~D.mixing_possible]), could_explain=j(D[D.mixing_possible]),
                     label_changes_at_20um=", ".join(D.gene[D.mixing_possible != D.mixing_possible_20um])))
    print(f"\n{con} ({len(P.columns)} patients, {len(rois)} ROIs): tested {int(R.tested.sum())}, DE {len(D)}\n  cannot explain: {j(D[~D.mixing_possible])}\n"
          f"  could explain: {j(D[D.mixing_possible])}\n  label flips at 20 um: {summ[-1]['label_changes_at_20um'] or 'none'}")
    for z in ["TGFBI", "GPNMB", "TREM2", "CD163", "P2RY12"]:
        q = R[R.gene == z].iloc[0]; print(f"   {z}: log2FC {q.log2FC:+.2f} padj {q.padj:.3g} ({q.n_concordant:.0f}/{len(P.columns)}) | macrophage {q.macrophage_cp10k:.0f}, "
                                          f"neighbours {g} {q[f'nb50_{g}_cp10k']:.0f}, OPC/NPC {q.nb50_OPCNPC_cp10k:.0f}")
pd.DataFrame(summ).to_csv(OUT / "SUMMARY.tsv", sep="\t", index=False)

def repel(ax, items, fs=6):
    """Place labels above their points; move a label up/sideways until its box clears points' labels already placed.  Leader line if moved."""
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer(); placed = []; inv = ax.transData.inverted()
    for xv, yv, txt, bold in sorted(items, key=lambda t: -t[1]):
        px, py = ax.transData.transform((xv, yv)); t = ax.text(xv, yv, txt, fontsize=fs, ha="center", va="bottom", fontweight="bold" if bold else "normal", zorder=5)
        for k in range(60):
            dx = ((k % 5) - 2) * 9 * (k // 5 > 0); dy = 4 + 7 * (k // 5)
            t.set_position(inv.transform((px + dx, py + dy))); bb = t.get_window_extent(rend).expanded(1.05, 1.15)
            if not any(bb.overlaps(p) for p in placed): break
        placed.append(bb)
        if k >= 5: ax.annotate("", xy=(xv, yv), xytext=t.get_position(), arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=0, shrinkB=2), zorder=4)
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
TITLE = {"merged": "AC/MES vs OPC/NPC environment", "merged_min10": "AC/MES vs OPC/NPC (≥ 10 macrophages)", "MES": "MES vs OPC/NPC environment",
         "AC": "AC vs OPC/NPC environment (≥ 10 macrophages)"}
def volcano(ax, con):
    R = res[con]; T = R[R.tested].copy(); T["nlp"] = -np.log10(T.padj.clip(lower=1e-30).fillna(1)); n = int(T.n_patients.iloc[0])
    ax.scatter(T[~T.de_gene].log2FC, T[~T.de_gene].nlp, s=4, color="#d9d9d9", lw=0)
    for flag, cl, lab in ((True, "#8da0cb", "neighbour RNA could explain"), (False, "#d95f02", "neighbour RNA cannot explain")):
        d = T[T.de_gene & (T.mixing_possible == flag)]; ax.scatter(d.log2FC, d.nlp, s=14, color=cl, lw=0, label=lab, zorder=3)
    ax.axhline(-np.log10(.05), color="black", lw=.5, ls=(0, (2, 2))); [ax.axvline(v, color="0.7", lw=.5, ls=(0, (2, 2))) for v in (-.5, .5)]
    ax.set_title(f"{TITLE[con]} ({n} patients)", fontsize=7, loc="left"); ax.set_xlabel("log2FC, environment vs OPC/NPC"); ax.set_ylabel("−log10 adjusted P")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.set_ylim(0, max(2, T.nlp.max() * 1.25)); return [(r.log2FC, r.nlp, r.gene, not r.mixing_possible) for r in T[T.de_gene].itertuples()]
fig, axs = plt.subplots(1, 4, figsize=(183 / 25.4, 62 / 25.4))
items = [volcano(ax, con) for ax, con in zip(axs, CONS)]
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1)); [repel(ax, it) for ax, it in zip(axs, items)]; [fig.savefig(OUT / f"volcano_all.{e}", dpi=300) for e in ("png", "pdf")]
