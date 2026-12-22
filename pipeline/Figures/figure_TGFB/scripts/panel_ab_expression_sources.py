"""Panels a and b of the TGF-beta figure (figure_TGFB) and their data tables.
a  TGFB2, TGFB1, TGFBI x 13 cell classes of the final GBM labels (gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad, column `annotation`,
   Low-RNA (QC) excluded): % of cells with >= 1 transcript and mean log1p CP10k (from layers['counts']).  Drawn as two annotated heatmaps
   (mean expression, % cells expressing) of the tumour and immune classes.
b  Source of ligand transcripts: share of all TGFB2 (and TGFB1) transcripts contributed by each class, per patient and pooled (whole-cell
   counts; gbm/pipeline/tgfb/output/v1/A_sources_per_patient.tsv uses the same counts and groups) - recomputed here from the annotated h5ad
   with the 13 classes merged into display groups.  The panel shows the pooled shares; the per-patient shares are in the data table.
Outputs: data/panel_a_dotplot.tsv, data/panel_b_sources.tsv; drafts/panel_{a_expression,b_sources}_{projection,archive}.{png,pdf}."""
import os
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT = os.environ["GBM_ROOT"]; FIG = f"{ROOT}/Figures/figure_TGFB"
H5 = f"{ROOT}/gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad"
GENES = ["TGFB2", "TGFB1", "TGFBI"]
ORDER = ["AC-like", "MES-like", "OPC-like", "NPC-like", "macrophage-like", "microglia-like", "T-like", "vascular", "fibroblast-like",
         "normal astrocyte", "normal OPC", "oligodendrocyte", "neuron"]
x = ad.read_h5ad(H5); x = x[x.obs["annotation"].astype(str) != "Low-RNA (QC)"].copy(); vn = list(x.var_names)
C = sp.csr_matrix(x.layers["counts"]); tot = np.asarray(C.sum(1)).ravel()
ann = x.obs["annotation"].astype(str).values; pat = x.obs["patient"].astype(str).values
assert set(ann) == set(ORDER), set(ann) ^ set(ORDER)
rows = []
for g in GENES:
    v = np.asarray(C[:, vn.index(g)].todense()).ravel(); l = np.log1p(v / tot * 1e4)
    for a in ORDER:
        k = ann == a; rows.append({"gene": g, "class": a, "cells": int(k.sum()), "pct_expressing": 100 * (v[k] >= 1).mean(), "mean_log1p_cp10k": l[k].mean()})
A = pd.DataFrame(rows)
DISP = {"AC-like": "AC-like", "MES-like": "MES-like", "OPC-like": "OPC/NPC-like", "NPC-like": "OPC/NPC-like", "macrophage-like": "macrophage / microglia",
        "microglia-like": "macrophage / microglia", "vascular": "vascular", "normal astrocyte": "other non-malignant", "T-like": "other non-malignant",
        "fibroblast-like": "other non-malignant", "normal OPC": "other non-malignant", "oligodendrocyte": "other non-malignant", "neuron": "other non-malignant"}
DORDER = ["AC-like", "MES-like", "OPC/NPC-like", "macrophage / microglia", "vascular", "other non-malignant"]
DCOL = {"AC-like": "#b2182b", "MES-like": "#ef8a62", "OPC/NPC-like": "#f6c3a4", "macrophage / microglia": "#2166ac", "vascular": "#4dac26", "other non-malignant": "0.75"}
rows = []
for g in ["TGFB2", "TGFB1"]:
    v = np.asarray(C[:, vn.index(g)].todense()).ravel()
    df = pd.DataFrame({"patient": pat, "group": pd.Series(ann).map(DISP).values, "n": v})
    for p, d in df.groupby("patient"):
        s = d.groupby("group").n.sum(); s = s / s.sum()
        for G in DORDER: rows.append({"gene": g, "patient": p, "group": G, "share": float(s.get(G, 0.0))})
    s = df.groupby("group").n.sum(); s = s / s.sum()
    for G in DORDER: rows.append({"gene": g, "patient": "all", "group": G, "share": float(s.get(G, 0.0))})
B = pd.DataFrame(rows)
os.makedirs(f"{FIG}/data", exist_ok=True); A.to_csv(f"{FIG}/data/panel_a_dotplot.tsv", sep="\t", index=False); B.to_csv(f"{FIG}/data/panel_b_sources.tsv", sep="\t", index=False)
def heading(f, letter, text, proj, y=0.97, x0=0.0, dx=0.075):
    f.text(x0, y, letter, fontsize=40, weight="bold", va="baseline"); f.text(x0 + dx, y, text, fontsize=32 if proj else 27, weight="bold", va="baseline")
def draw_a(version):
    """Two annotated heatmaps: mean log1p CP10k and % cells expressing."""
    proj = version == "projection"; plt.rcParams.update({"font.size": 20})
    G3 = ["TGFB1", "TGFB2", "TGFBI"]
    ROWS = ORDER[:7]                                                                      # tumour + immune classes only
    M = A.pivot(index="class", columns="gene", values="mean_log1p_cp10k").loc[ROWS, G3]
    Pc = A.pivot(index="class", columns="gene", values="pct_expressing").loc[ROWS, G3]
    f, ax = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw={"wspace": 0.85})
    for a, Z, cmap, lab, fmt, vmax in ((ax[0], M, "viridis", "mean expression\n(log1p CP10k)", "{:.2f}", float(M.values.max())),
                                        (ax[1], Pc, "YlOrRd", "% cells expressing", "{:.0f}", 100.0)):
        im = a.imshow(Z.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                v = Z.values[i, j]; rgba = im.cmap(im.norm(v)); lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                a.text(j, i, fmt.format(v), ha="center", va="center", fontsize=16, color="black" if lum > 0.55 else "white")
        a.set_xticks(range(3)); a.set_xticklabels(G3, fontsize=20); a.set_yticks(range(len(ROWS))); a.set_yticklabels(ROWS, fontsize=19)
        for t in a.get_yticklabels()[:4]: t.set_color("#b2182b")
        a.set_xticks(np.arange(-0.5, 3, 1), minor=True); a.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
        a.grid(which="minor", color="white", lw=1.5); a.tick_params(which="minor", length=0)
        a.axhline(3.5, color="red", ls="--", lw=2.5)
        for s_ in a.spines.values(): s_.set_visible(False)
        cb = f.colorbar(im, ax=a, fraction=0.07, pad=0.04); cb.set_label(lab, fontsize=18)
    for a in ax[:1]:                                                                          # group labels left of the row names (left heatmap only)
        a.annotate("TUMOUR", xy=(-0.80, 0.71), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=18, color="#b2182b", weight="bold")
        a.annotate("IMMUNE", xy=(-0.80, 0.21), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=18, color="#2166ac", weight="bold")
    ax[0].set_title("Mean expression", fontsize=24, pad=14); ax[1].set_title("% cells expressing", fontsize=24, pad=14)
    f.canvas.draw(); rr = f.canvas.get_renderer()                                         # put the letter at the left edge of the group labels
    xl = min(t.get_window_extent(rr).x0 for t in ax[0].texts if t.get_text() in ("TUMOUR", "IMMUNE")); xl = f.transFigure.inverted().transform((xl, 0))[0]
    heading(f, "a", "TGF-β genes by cell type", proj, y=1.0, x0=xl - 0.005, dx=0.035)
    os.makedirs(f"{FIG}/drafts", exist_ok=True)
    for ext in ("png", "pdf"): f.savefig(f"{FIG}/drafts/panel_a_expression_{version}.{ext}", dpi=90 if ext == "png" else None, bbox_inches="tight")
    plt.close(f)
def draw_b(version):
    """Stacked bars pooled over all cells (no per-patient bars).  The per-patient shares are in data/panel_b_sources.tsv
    (tumour share of TGFB2 75-92% across patients) for the caption."""
    proj = version == "projection"; plt.rcParams.update({"font.size": 20})
    f, a = plt.subplots(figsize=(13, 7.5)); f.subplots_adjust(top=0.86, bottom=0.34)   # same height as panel a
    genes = ["TGFB2", "TGFB1"]
    for i, g in enumerate(genes):
        left = 0.0
        for G in DORDER:
            v = 100 * B[(B.gene == g) & (B.patient == "all") & (B.group == G)].share.iloc[0]
            a.barh(i, v, left=left, color=DCOL[G], edgecolor="white", linewidth=1.0, height=0.7)
            if v >= 6: a.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=17, color="white" if G in ("AC-like", "macrophage / microglia", "vascular") else "black")
            left += v
    a.set_yticks(range(len(genes))); a.set_yticklabels(genes, fontsize=21); a.invert_yaxis()
    a.set_xlim(0, 100); a.set_xlabel("% of all transcripts of the gene", fontsize=20)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.legend(handles=[Patch(color=DCOL[G], label=G) for G in DORDER], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=17, frameon=False)
    heading(f, "b", "Who produces TGF-β ligand transcripts", proj, y=0.95, x0=0.0, dx=0.045)
    for ext in ("png", "pdf"): f.savefig(f"{FIG}/drafts/panel_b_sources_{version}.{ext}", dpi=90 if ext == "png" else None, bbox_inches="tight")
    plt.close(f)
for v in ("projection", "archive"): draw_a(v); draw_b(v)
pd.set_option("display.width", 200)
print(A.pivot(index="class", columns="gene", values="pct_expressing").loc[ORDER].round(0).to_string())
print(A.pivot(index="class", columns="gene", values="mean_log1p_cp10k").loc[ORDER].round(2).to_string())
print(B[B.patient == "all"].pivot(index="group", columns="gene", values="share").loc[DORDER].round(3).to_string())
