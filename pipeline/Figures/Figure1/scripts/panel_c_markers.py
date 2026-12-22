#!/usr/bin/env python3
"""Figure 1 marker heatmap: marker expression of every final GBM label, transposed (labels as rows, genes as columns).

Method = Figures/GBM_Marker_Heatmaps/scripts/make_marker_heatmaps.py, extended from 6 to all 13 labels: raw counts of all cells of a label
  pooled; CP10k over all 361 panel genes; log1p; each gene z-scored across the 13 labels (ddof = 1); display clipped to +-2.
Cells: gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad, Low-RNA (QC) excluded; label = annotation (tumour cells carry their state).
Genes (fixed before drawing, no selection by expression):
  tumour states    the formal GBM four_state panel, State/GENE_SET_v1.1.json (all 29 genes)
  vascular         the 8 vascular identity genes of the original heatmap
  myeloid / T      the 13 immune genes of the original panel d minus CD14 (shared myeloid genes AIF1, FCER1G, CD68); the macrophage display
                   genes are LYVE1 (perivascular / border macrophages) and MARCO (scavenger-receptor TAMs) instead of TGFBI and GPNMB, because
                   across all 13 labels TGFBI peaked in fibroblasts and GPNMB in normal OPC; LYVE1 and MARCO are subset markers with low
                   detection (14%, 6%)
  other lineages   the review key genes of gbm/pipeline/config.json (review.parent_review.key_genes) that are canonical for the lineage:
                   oligodendrocyte MOBP ERMN UGT8 CLDN11; neuron SLC17A7 CAMK2A GAD1 GAD2; fibroblast COL1A1 COL3A1 DCN;
                   normal astrocyte WIF1 GJA1; normal OPC CSPG4 SOX10 (the config's normal_OPC reference genes; PDGFRA is already in OPC-like)
Output: drafts/panel_c_markers_archive.{png,pdf} (183 x 64 mm), data/panel_c_markers_z.tsv (unclipped z, log1p CP10k, n cells)"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure1"
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
FS = json.loads((ROOT / "State/GENE_SET_v1.1.json").read_text())["four_state"]
KEYG = set(json.loads((ROOT / "gbm/pipeline/config.json").read_text())["review"]["parent_review"]["key_genes"])
# rows: (annotation value, display name, colour, gene block)
ROWS = [("AC-like", "AC-like", PAL["AC-like"], FS["AC"]), ("OPC-like", "OPC-like", PAL["OPC-like"], FS["OPC"]),
        ("NPC-like", "NPC-like", PAL["NPC-like"], FS["NPC"]), ("MES-like", "MES-like", PAL["MES-like"], FS["MES"]),
        ("normal astrocyte", "Astrocyte", PAL["Astrocyte-lineage"], ["WIF1", "GJA1"]), ("normal OPC", "OPC (normal)", PAL["OPC (non-malignant)"], ["CSPG4", "SOX10"]),
        ("oligodendrocyte", "Oligodendrocyte", PAL["Oligodendrocyte"], ["MOBP", "ERMN", "UGT8", "CLDN11"]),
        ("neuron", "Neuron", PAL["Neuron"], ["SLC17A7", "CAMK2A", "GAD1", "GAD2"]),
        ("vascular", "Vascular", PAL["Vascular"], ["PECAM1", "FLT1", "KDR", "ESAM", "RGS5", "PDGFRB", "ACTA2", "TAGLN"]),
        ("fibroblast-like", "Fibroblast", PAL["Fibroblast/stromal"], ["COL1A1", "COL3A1", "DCN"]),
        ("microglia-like", "Microglia", PAL["Microglia-like"], ["P2RY12", "CX3CR1", "GPR34"]),
        ("macrophage-like", "Macrophage", PAL["Macrophage-like"], ["CD163", "LYVE1", "MARCO"]),   # not TGFBI / GPNMB, which peak in fibroblast / normal OPC
        (None, None, "#ab8c6b", ["AIF1", "FCER1G", "CD68"]),                       # shared myeloid block (no own row)
        ("T-like", "T cell", PAL["T-like"], ["TRAC", "CD3G", "CD2"])]
for a, _, _, g in ROWS[4:]:
    if a not in (None, "vascular", "microglia-like", "macrophage-like", "T-like"): assert set(g) <= KEYG, (a, set(g) - KEYG)
GENES = [g for r in ROWS for g in r[3]]; assert len(GENES) == len(set(GENES)), "duplicate gene"
LAB = [r for r in ROWS if r[0] is not None]
x = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad"); o = x.obs.annotation.astype(str).values
assert set(GENES) <= set(x.var_names) and x.n_vars == 361
C = sp.csr_matrix(x.layers["counts"]).astype(np.float64); gi = x.var_names.get_indexer(GENES)
rows = []
for a, name, _, _ in LAB:
    m = o == a; s = np.asarray(C[m].sum(0)).ravel(); cp = np.log1p(s[gi] / s.sum() * 1e4)
    rows.append(pd.Series(cp, index=GENES, name=name)); print(f"{name:16s} {m.sum():7d} cells")
assert sum((o == a).sum() for a, *_ in LAB) == (o != "Low-RNA (QC)").sum(), "every non-QC cell must be in a row"
E = pd.DataFrame(rows); Z = (E - E.mean()) / E.std(ddof=1)
n = pd.Series({name: int((o == a).sum()) for a, name, *_ in LAB})
pd.concat({"z": Z, "log1p_cp10k": E}, axis=1).assign(n_cells=n).to_csv(FIG / "data/panel_c_markers_z.tsv", sep="\t", float_format="%.4f")
# ---------------- drawing: 183 x 64 mm ----------------
WMM, HMM = 183, 64; fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
fig.text(1.5 / WMM, 62.5 / HMM, "f", fontsize=9, fontweight="bold", va="center"); fig.text(5.5 / WMM, 62.5 / HMM, "Marker genes of every final label (Glioblastoma)", fontsize=7, fontweight="bold", va="center")
X0, Y0, W, H = 24, 15, 146, 41                                                   # heatmap box in mm
ax = fig.add_axes([X0 / WMM, Y0 / HMM, W / WMM, H / HMM])
cmap = LinearSegmentedColormap.from_list("teal_magenta", ["#67b7c0", "#f7f7f7", "#a42a9b"])
im = ax.pcolormesh(np.clip(Z.values, -2, 2)[::-1], cmap=cmap, vmin=-2, vmax=2, edgecolors="none")
ax.set_xlim(0, len(GENES)); ax.set_ylim(0, len(LAB)); ax.set_xticks(np.arange(len(GENES)) + 0.5); ax.set_xticklabels(GENES, rotation=90, fontsize=5.3, fontstyle="italic")
ax.set_yticks(np.arange(len(LAB)) + 0.5); ax.set_yticklabels([r[1] for r in LAB][::-1], fontsize=6.3); ax.tick_params(length=0, pad=1.5)
ax.tick_params(axis="y", pad=8)                                                 # row labels clear of the colour bar on the left
k = 0
for a, name, c, g in ROWS:                                                       # block separators + top colour bar
    if k: ax.axvline(k, color="white", lw=0.8)
    ax.add_patch(Rectangle((k, len(LAB) + 0.25), len(g), 0.55, color=c, clip_on=False, transform=ax.transData)); k += len(g)
for i in range(1, len(LAB)): ax.axhline(i, color="white", lw=0.4)
for i, r in enumerate(LAB[::-1]): ax.add_patch(Rectangle((-0.9, i + 0.08), 0.5, 0.84, color=r[2], clip_on=False))
for sp_ in ax.spines.values(): sp_.set_visible(False)
cax = fig.add_axes([(X0 + W + 3) / WMM, (Y0 + 12) / HMM, 2.2 / WMM, 17 / HMM]); cb = fig.colorbar(im, cax=cax, ticks=[-2, 0, 2])
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.set_label("Gene z-score", fontsize=5.8, labelpad=1.5)
for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/panel_c_markers_archive.{ext}", dpi=600)
