"""Figure 5 (niche), version 13 (183 x 192 mm).

a  Five recurrent niches in glioblastoma (S1 OPC-rich, S2 AC-rich, S3 NPC / microglia, S4 MES / macrophage / fibroblast, S5 normal brain /
   vascular): one example region per niche (cell_cell_interactions/figures/design_v6, design_v8) as H&E registered to Xenium and as RNA cell
   types on the Xenium nucleus outlines; 50-um scale bars without text (lengths in the legend).
b  Share of niches S3-S5 per ROI, Core vs Edge, in the 6 paired patients (compute/output/v1/B_niche_shares): box plots with patient points
   (no connecting lines); the direction with more patients is written above (E > C or C > E; patient counts in the caption); broken y axis
   with a lower axis 0-56 % and an upper axis 96-101 % for the two ROIs at 99.8 %.
c  Tumour-state neighbourhood matrix, Core and Edge pooled (distance_matrix/output/v2/matrix_cells.tsv, metric count, level a_region): patient
   median log2 ratio of non-tumour neighbours within 50 um, state vs other tumour states; full colour = consistent across patients, lighter
   with a dot = not consistent, grey with a dash = not evaluable (< 3 patients); Astrocyte row omitted.
d  Example ROI GBM9_Core (the ROI with the most niches holding >= 20 macrophages) and the volcano of the DESeq2 differential expression of
   macrophages in S4 vs S1 + S2 (gbm/pipeline/niche_macrophage_de, 4 patients, 27 DE genes), coloured by direction only (#b2182b higher in S4,
   #2166ac higher in S1 + S2, the Figure 4 colours); genes without adjusted P are not drawn.  Labelled: the 5 DE genes with the smallest
   adjusted P outside the genes of e, GPNMB and the homeostatic-microglia genes; TGFBI (not DE) as a legend entry with its q value.
e  Per-patient log2FC (S4 vs S1 + S2) of GPNMB, TGFBI, P2RY12, CX3CR1 and P2RY13 in GBM1, GBM7, GBM9 and GBM10, with the DESeq2 estimate,
   its q value and the number of patients in the direction of the estimate.
Output: drafts/figure5_v13.{png,pdf} when run directly; refuses to overwrite."""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.ndimage import map_coordinates
import sys
sys.path.insert(0, os.environ["GBM_ROOT"] + "/gbm/pipeline/acmes_env_macrophage_de")
from volcano_common import draw_updown, repel   # imported before the rcParams below (the module sets its own defaults)
import volcano_common; volcano_common.UPDOWN.update({"up": "#b2182b", "down": "#2166ac"})   # Figure 4 red / blue poles (the module file itself is not changed)
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure5_Niche"; CO = FIG / "compute/output/v1"
CCI = ROOT / "cell_cell_interactions/figures"
HE = ROOT / "HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff"
TR = ROOT / "HE_Xenium_Dissections/Xenium_HE_alignment/alignment_results/transforms/per_core_affine_xenium_um_to_he_px_refit.json"
BOUND = ROOT / "Xenium Dataset/nucleus_boundaries.parquet"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
PCOL = {"GBM1": "#0072B2", "GBM2": "#E69F00", "GBM3": "#009E73", "GBM4": "#999933", "GBM5": "#882255", "GBM6": "#CC79A7", "GBM7": "#56B4E9",
        "GBM9": "#D55E00", "GBM10": "#4d4d4d"}   # Figure 6 palette; GBM5 (not in Figure 6) added
COHORT = {"GBM": ("Glioblastoma", "#333333"), "AA": ("Astrocytoma", "#d4a017"), "Oligo": ("Oligodendroglioma", "#2a9d8f")}
STATES = ["AC-like", "OPC-like", "NPC-like", "MES-like"]
TARGETS = ["Macrophage-like", "Microglia-like", "Vascular", "Fibroblast/stromal", "Oligodendrocyte", "Astrocyte-lineage", "Neuron"]
TLAB = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "Vascular": "Vascular", "Fibroblast/stromal": "Fibroblast",
        "Oligodendrocyte": "Oligodendrocyte", "Astrocyte-lineage": "Astrocyte", "Neuron": "Neuron"}
VD = pd.read_csv(CO / "C_vessel_distance/roi_core.tsv", sep="\t")
NS = pd.read_csv(CO / "B_niche_shares/roi_shares.tsv", sep="\t")
WMM, HMM = 183, 192; DY = 52.0   # row 3 (d, e) under row 2
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])
# ---------------------------------------------------------------- a: five niches in tissue
head("a", "Recurrent niches in glioblastoma", 1.5, HMM - 3.0)
chosen = pd.read_csv(CCI / "design_v6/selected_niche_examples.tsv", sep="\t").sort_values("niche")
disp = pd.read_csv(CCI / "design_v8/displayed_nuclei.tsv.gz", sep="\t")
tr = json.loads(TR.read_text())["transforms"]; polys = pd.read_parquet(BOUND)
DT = {"AC-like": PAL["AC-like"], "OPC-like": PAL["OPC-like"], "NPC-like": PAL["NPC-like"], "MES-like": PAL["MES-like"], "macrophage": PAL["Macrophage-like"],
      "microglia": PAL["Microglia-like"], "T": PAL["T-like"], "vascular": PAL["Vascular"], "stromal": PAL["Fibroblast/stromal"], "brain": "#a9a9a9", "Unclassified / QC": "#e3e3e3"}
NAMES = {1: "S1  OPC-rich", 2: "S2  AC-rich", 3: "S3  NPC / microglia", 4: "S4  MES / macrophage /\nfibroblast", 5: "S5  Normal brain /\nvascular"}
PW = 32.0; PX0 = 9.0; PSTEP = 34.6
ty = HMM - 7.5; hy = ty - 5.5 - PW; ry = hy - 1.6 - PW
for i, q in enumerate(chosen.itertuples()):
    x = PX0 + i * PSTEP
    L.text(x, ty, NAMES[q.niche], ha="left", va="top", fontsize=6, weight="bold", linespacing=1.0)
    ids = disp[disp.niche.eq(q.niche)].set_index("cell"); p = polys[polys.cell_id.isin(ids.index)]
    shapes, cols = [], []
    for cid, g in p.groupby("cell_id", sort=False):
        shapes.append(g[["vertex_x", "vertex_y"]].to_numpy(float) - [q.x_um - 100, q.y_um - 100]); cols.append(DT[ids.loc[cid, "display_type"]])
    assert len(shapes) == len(ids)
    t = tr[q.roi]; assert t["guard_pass"]; m = t["affine_um_to_he_localpx_selected"]
    im = tifffile.imread(HE / f"{q.roi}_HE_tight_level0_0p25um.ome.tif")
    xx, yy = np.meshgrid(q.x_um - 100 + (np.arange(800) + .5) * .25, q.y_um - 100 + (np.arange(800) + .5) * .25)
    hx, hy_ = m["a"] * xx + m["b"] * yy + m["c"], m["d"] * xx + m["e"] * yy + m["f"]
    crop = np.stack([map_coordinates(im[:, :, k], [hy_, hx], order=1, mode="constant", cval=255) for k in range(3)], axis=-1); del im
    a1 = ax_mm(x, hy, PW, PW); a1.imshow(crop, extent=[0, 200, 200, 0]); a1.set_xticks([]); a1.set_yticks([])
    a2 = ax_mm(x, ry, PW, PW); a2.set_facecolor("white"); a2.add_collection(PolyCollection(shapes, facecolors=cols, edgecolors="white", linewidths=.13))
    a2.set_xlim(0, 200); a2.set_ylim(200, 0); a2.set_xticks([]); a2.set_yticks([])
    for a_ in (a1, a2):
        for s_ in a_.spines.values(): s_.set_linewidth(.3)
        a_.plot([140, 190], [188, 188], color="black", lw=1.2)
    pass   # no length text on the scale bars (50 um, given in the legend)
L.text(2.6, hy + PW / 2, "H&E", rotation=90, ha="center", va="center", fontsize=6, weight="bold")
L.text(2.6, ry + PW / 2, "RNA cell types", rotation=90, ha="center", va="center", fontsize=6, weight="bold")
LEG = [("AC", PAL["AC-like"]), ("OPC", PAL["OPC-like"]), ("NPC", PAL["NPC-like"]), ("MES", PAL["MES-like"]), ("Macrophage", PAL["Macrophage-like"]),
       ("Microglia", PAL["Microglia-like"]), ("T cell", PAL["T-like"]), ("Vascular", PAL["Vascular"]), ("Fibroblast", PAL["Fibroblast/stromal"]),
       ("Normal brain", "#a9a9a9"), ("Unclassified", "#e3e3e3")]
lx = 9.0; ly = ry - 3.2
for lab, col in LEG:
    L.add_patch(plt.Rectangle((lx, ly - .9), 2.0, 1.8, facecolor=col, edgecolor="none")); L.text(lx + 2.6, ly, lab, ha="left", va="center", fontsize=6)
    lx += 2.6 + len(lab) * 1.15 + 2.6
# ---------------------------------------------------------------- row 2 geometry
R2 = ly - 6.5; PY0, PY1 = 9.0 + DY, R2 - 9.0     # titles at R2; plot axes from PY0 to PY1 (row 2 lifted by DY)
# ---------------------------------------------------------------- b: niche share, Core vs Edge, 6 paired patients
head("b", "Niche share (6 patients)", 1.5, R2)
PAIRED = ["GBM1", "GBM3", "GBM5", "GBM7", "GBM9", "GBM10"]
BT, BG = 4.0, 1.5; BTOP = PY1 - 2.0; HL = BTOP - BT - BG - PY0; YLO, YHI = -1.5, 56.0   # broken y axis (upper BT mm, gap BG mm)
bx = ax_mm(10.0, PY0, 25.0, HL); bxT = ax_mm(10.0, BTOP - BT, 25.0, BT)
for a_ in (bx, bxT): a_.axvspan(1 - .45, 1 + .45, color=PAL["MES-like"], alpha=.12, lw=0, zorder=0)
BXK = dict(widths=.3, showfliers=False, medianprops=dict(color="black", lw=.7), boxprops=dict(lw=.5), whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
SHOW = [3, 4, 5]; YCAP = 50.0
for j, n in enumerate(SHOW):
    w = NS[NS.niche.eq(n) & NS.patient.isin(PAIRED)].pivot_table(index="patient", columns="region", values="share") * 100
    assert len(w) == 6 and w.notna().all().all()
    bx.boxplot([w.Core, w.Edge], positions=[j - .2, j + .2], zorder=1, **BXK)
    up, dn = int((w.Edge > w.Core).sum()), int((w.Core > w.Edge).sum())
    lab = "E > C" if up > dn else "C > E"   # patient counts are given in the caption
    bxT.text(j, 1.15, lab, transform=bxT.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, linespacing=1.0)   # above the upper axis
    for k_, (pt, r) in enumerate(w.iterrows()):   # points only, no connecting lines; small fixed offsets so tied zeros stay visible
        dx_ = (k_ - 2.5) * .03
        for xp_, v_ in ((j - .2 + dx_, r.Core), (j + .2 + dx_, r.Edge)):   # values above YCAP are drawn on the upper axis
            if v_ <= YCAP: bx.scatter([xp_], [v_], s=5, color=PCOL[pt], lw=0, zorder=3)
            else: assert v_ > 96; bxT.scatter([xp_], [v_], s=5, color=PCOL[pt], lw=0, zorder=3)   # upper axis, an ordinary point
bx.set_xlim(-.55, len(SHOW) - .45); bx.set_ylim(YLO, YHI); bx.set_yticks([0, 25, 50])   # 50 sits ~2.5 mm below the break
bxT.set_xlim(-.55, len(SHOW) - .45); bxT.set_ylim(96, 101); bxT.set_yticks([100]); bxT.tick_params(labelsize=6, length=1.5, pad=1); bxT.tick_params(axis="x", bottom=False, labelbottom=False)
for s_ in ("top", "right", "bottom"): bxT.spines[s_].set_visible(False)
for a_, yy, h_ in ((bxT, 0.0, BT), (bx, 1.0, HL)):   # break marks on the y axis (as Fig 1 d), 1.6 x 1.0 mm
    a_.plot([-0.8 / 25, 0.8 / 25], [yy - 0.5 / h_, yy + 0.5 / h_], transform=a_.transAxes, color="black", lw=0.6, clip_on=False)
bx.set_xticks([j + d for j in range(len(SHOW)) for d in (-.2, .2)]); bx.set_xticklabels(["C", "E"] * len(SHOW), fontsize=6)
for j, n in enumerate(SHOW): bx.text(j, YLO - 4.56 * (YHI - YLO) / HL, f"S{n}", ha="center", va="top", fontsize=6, weight="bold", transform=bx.transData, clip_on=False)
bx.tick_params(labelsize=6, length=1.5, pad=1)
for s_ in ("top", "right"): bx.spines[s_].set_visible(False)
bx.set_ylabel("% of ROI", fontsize=6, labelpad=1)
# the vessel distance (VD) is shown in Extended Data, not in this figure
KP = sorted(set(PAIRED), key=lambda p: int(p[3:]))   # patient key for b and d (the d patients GBM1, 7, 9, 10 are all in b)
L.text(2.0, R2 - 3.6, "Patients", fontsize=6, weight="bold", va="center")   # 2 rows x 3, inside the width of b
for i_, pt in enumerate(KP):
    kx_, ky_ = 12.5 + (i_ % 3) * 8.6, R2 - 3.6 - (i_ // 3) * 2.6
    L.scatter([kx_], [ky_], s=7, color=PCOL[pt], lw=0); L.text(kx_ + 1.3, ky_, pt, fontsize=6, va="center")
# ---------------------------------------------------------------- c: pooled Core + Edge distance-count matrix, three gliomas
DM = pd.read_csv(FIG / "distance_matrix/output/v2/matrix_cells.tsv", sep="\t")
DM = DM[(DM.metric == "count") & (DM.level == "a_region")].set_index(["cohort", "state", "target"]); assert not DM.index.duplicated().any()
TG8 = ["Macrophage-like", "Microglia-like", "Vascular", "Fibroblast/stromal", "Oligodendrocyte", "Neuron"]   # Astrocyte row omitted
TLAB = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "Vascular": "Vascular", "Fibroblast/stromal": "Fibroblast",
        "Oligodendrocyte": "Oligodendrocyte", "Neuron": "Neuron"}
X0, TW, TH, SG, CG = 62.0, 8.6, 4.0, 0.5, 4.0
head("c", "Tumour-state neighbourhoods (Core and Edge pooled)", 41.0, R2)
gtop = R2 - 13.0; cmap = plt.cm.PRGn; norm = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1); NAFILL = "#e5e5e5"
def na_cell(x, y, w, h):
    L.add_patch(plt.Rectangle((x, y), w, h, facecolor=NAFILL, edgecolor="white", lw=.35))
    L.plot([x + w * .37, x + w * .63], [y + h / 2] * 2, color="black", lw=.5, solid_capstyle="butt")
x = X0; ncell = dict(full=0, light=0, na=0)
for c in COHORT:
    x0 = x
    for st in STATES:
        L.text(x + TW / 2, gtop + 1.0, st.replace("-like", ""), ha="center", va="bottom", fontsize=6, weight="bold")
        for i, t in enumerate(TG8):
            yy = gtop - (i + 1) * TH; key = (c, st, t)
            if key not in DM.index or not DM.loc[key, "shown"]: na_cell(x, yy, TW, TH); ncell["na"] += 1; continue
            r = DM.loc[key]; fc_ = np.array(cmap(norm(np.clip(r.median_log2r, -1, 1)))[:3])
            if not r.consistent: fc_ = fc_ * .5 + .5
            L.add_patch(plt.Rectangle((x, yy), TW, TH, facecolor=fc_, edgecolor="white", lw=.35))
            if r.consistent: ncell["full"] += 1
            else: L.scatter([x + TW / 2], [yy + TH / 2], s=1.6, color="black", lw=0, zorder=5); ncell["light"] += 1
        x += TW + SG
    x -= SG
    L.plot([x0 + .2, x - .2], [gtop + 5.0, gtop + 5.0], color=COHORT[c][1], lw=1.2, solid_capstyle="butt")
    L.text((x0 + x) / 2, gtop + 5.6, COHORT[c][0], ha="center", va="bottom", fontsize=6.5, weight="bold")   # black text; cohort colour on the bar
    x += CG
AX1 = x - CG; sub = DM.loc[[k for k in DM.index if k[2] in TG8]]
assert ncell["full"] == int((sub.shown & sub.consistent).sum()) and ncell["light"] == int((sub.shown & ~sub.consistent).sum()) and sum(ncell.values()) == 72
for i, t in enumerate(TG8): L.text(X0 - .8, gtop - (i + .5) * TH, TLAB[t], ha="right", va="center", fontsize=6)
gbot = gtop - len(TG8) * TH
cb = ax_mm(X0, gbot - 5.0, 18.0, 1.6); cb.imshow(np.linspace(-1, 1, 256)[None, :], aspect="auto", cmap=cmap, norm=norm, extent=[-1, 1, 0, 1])
cb.set_yticks([]); cb.set_xticks([-1, 0, 1]); cb.set_xticklabels(["≤−1", "0", "≥1"]); cb.tick_params(labelsize=6, length=1, pad=.6); [s_.set_linewidth(.3) for s_ in cb.spines.values()]
L.text(X0 + 20.0, gbot - 4.2, "log2 ratio of non-tumour neighbours within 50 µm, state vs other tumour states (patient median)", ha="left", va="center", fontsize=6)
ly2 = gbot - 8.4; full_ = np.array(cmap(norm(.65))[:3])
L.add_patch(plt.Rectangle((X0 + 20.0, ly2 - .8), 2.6, 1.6, facecolor=full_, edgecolor="none")); L.text(X0 + 23.3, ly2, "consistent across patients", ha="left", va="center", fontsize=6)
L.add_patch(plt.Rectangle((X0 + 52.0, ly2 - .8), 2.6, 1.6, facecolor=full_ * .5 + .5, edgecolor="none")); L.scatter([X0 + 53.3], [ly2], s=1.6, color="black", lw=0, zorder=5)
L.text(X0 + 55.3, ly2, "not consistent (lighter, dot)", ha="left", va="center", fontsize=6)
na_cell(X0 + 86.0, ly2 - .8, 2.6, 1.6); L.text(X0 + 89.3, ly2, "not evaluable (< 3 patients)", ha="left", va="center", fontsize=6)
# ---------------------------------------------------------------- row 3 geometry and shared data
import anndata as ad
from matplotlib.lines import Line2D
SR = ROOT / "gbm/pipeline/state_resolved/output/v1/6_5c_niche_macrophages"; PIPE = ROOT / "gbm/pipeline"; NDE = PIPE / "niche_macrophage_de/output/v1"
NA = pd.read_csv(SR / "roi_niche_adjusted_means.tsv", sep="\t"); NM = pd.read_csv(SR / "macrophages.tsv.gz", sep="\t", index_col=0)
NC = {"S1": PAL["OPC-like"], "S2": PAL["AC-like"], "S3": PAL["NPC-like"], "S4": PAL["MES-like"], "S5": "#b3b3b3"}
NLAB = {"S1": "S1 OPC-rich", "S2": "S2 AC-rich", "S3": "S3 NPC / microglia", "S4": "S4 MES / macrophage /\nfibroblast", "S5": "S5 Normal brain /\nvascular"}
R3 = PY0 - 12.0
# ---------------------------------------------------------------- d: example ROI + volcano, macrophages in S4 vs S1 + S2
cnt = NA[NA.gene == "TREM2"].groupby("roi").agg(n=("niche", "size"), mac=("macrophages", "sum")).sort_values(["n", "mac"], ascending=False); EX = cnt.index[0]
assert EX == "GBM9_Core"   # example rule: the ROI with the most niches holding >= 20 macrophages
gg = pd.read_parquet(PIPE / "niche_redo/output/v1/resolution_checks/state_composition/grid_niches.parquet"); gg = gg[gg.ok50 & gg.primary_adequate & (gg.roi == EX)].copy()
gg["niche"] = "S" + gg.niche.astype(int).astype(str)
xyo = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad", backed="r").obs[["x_centroid", "y_centroid"]]; mmac = NM[NM.roi == EX].join(xyo)
head("d", "Macrophages in the MES-rich niche S4 vs S1 + S2 (4 patients)", 1.5, R3)
mx = ax_mm(2.0, 6.0, 30.0, R3 - 12.0); mx.set_aspect("equal"); mx.axis("off"); gx0, gy0 = gg.x_um.min(), gg.y_um.min()
for n, q in gg.groupby("niche"): mx.scatter(q.x_um - gx0, -(q.y_um - gy0), s=3.0, marker="s", lw=0, color=NC[n], alpha=.85)
mx.scatter(mmac.x_centroid - gx0, -(mmac.y_centroid - gy0), s=1.2, color="black", lw=0, zorder=3)
yb_ = -(gg.y_um.max() - gy0) - 25; mx.plot([0, 100], [yb_, yb_], color="black", lw=.8)   # 100 um, length in the legend
L.text(17.0, R3 - 4.8, f"Example: {EX.replace('_', ' ')}", ha="center", va="center", fontsize=6)
ly3 = R3 - 8.5
for n in ["S1", "S2", "S3", "S4", "S5"]:
    L.add_patch(plt.Rectangle((33.0, ly3 - .8), 1.6, 1.6, facecolor=NC[n], edgecolor="none")); L.text(35.3, ly3, NLAB[n], ha="left", va="top" if "\n" in NLAB[n] else "center", fontsize=6, linespacing=1.0)
    ly3 -= 3.0 if "\n" not in NLAB[n] else 5.4
L.scatter([33.8], [ly3], s=4, color="black", lw=0); L.text(35.3, ly3, "Macrophage", ha="left", va="center", fontsize=6)
DV = pd.read_csv(NDE / "all_genes.tsv", sep="\t"); T = DV[DV.tested]; assert int(T.de_gene.sum()) == 27
vx = ax_mm(68.0, 9.0, 42.0, R3 - 17.0)
_, n_na = draw_updown(vx, T, "log2FC", "padj", "", "log2FC, S4 vs S1 + S2", "higher in S4", "higher in S1 + S2"); assert n_na == 62
vx.set_ylim(0, 34)   # head room for the legend above OLIG1
vx.set_ylabel("−log10 adjusted P", fontsize=6, labelpad=1); vx.set_xlabel("log2FC, S4 vs S1 + S2", fontsize=6, labelpad=1); vx.tick_params(labelsize=6, length=1.5, pad=1)
EG = ["GPNMB", "TGFBI", "P2RY12", "CX3CR1", "P2RY13"]   # the genes of e (not ringed in the volcano)
# legend drawn after the TGFBI point (below)
TOP = T[T.de_gene & ~T.gene.isin(EG)].nsmallest(5, "padj").gene.tolist()   # 5 genes, so that the labels do not crowd those of the microglia genes
VLAB = [(r.log2FC, -np.log10(r.padj), r.gene, False) for r in T[T.gene.isin(TOP) & ~T.gene.isin(["LOX", "CAV1"])].itertuples()]; assert {"LOX", "CAV1"} <= set(TOP)   # LOX, CAV1 and GPNMB are labelled by hand (below); no bold
GPX, GPY = 1.95, 13.6   # GPNMB label position (data units)
MG = ["P2RY12", "CX3CR1", "P2RY13"]   # labelled by hand (clustered just above the threshold); stacked in the free space between the fold-change lines
# TGFBI (not DE): its grey point sits under the S4 cluster, so it is redrawn on top and shown as a legend entry
tg_ = T.set_index("gene").loc["TGFBI"]; tx_, ty_ = tg_.log2FC, -np.log10(tg_.padj)
vx.scatter([tx_], [ty_], s=12, color="#d9d9d9", edgecolors="black", linewidths=.4, zorder=6)
vx.scatter([], [], s=12, color="#d9d9d9", edgecolors="black", linewidths=.4, label=f"TGFBI (q = {tg_.padj:.2g})")   # legend entry instead of a leader (TGFBI sits inside the S4 cluster)
vx.legend(fontsize=6, frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=.2, loc="upper left", bbox_to_anchor=(.03, 1.04), handletextpad=.1, borderaxespad=0).set_zorder(10)   # white box over the fold-change lines, clear of the y axis
gp_ = T.set_index("gene").loc["GPNMB"]; assert gp_.de_gene
vx.annotate("GPNMB", xy=(gp_.log2FC, -np.log10(gp_.padj)), xytext=(GPX, GPY), fontsize=6, ha="center", va="bottom", zorder=6,
            arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=0, shrinkB=2, relpos=(.5, 0)))   # own leader, clear of LOX
lo_ = T.set_index("gene").loc["LOX"]; vx.annotate("LOX", xy=(lo_.log2FC, -np.log10(lo_.padj)), xytext=(0, 3.0), textcoords="offset points", ha="center", va="bottom", fontsize=6, zorder=6)   # directly above its point
cv_ = T.set_index("gene").loc["CAV1"]; vx.annotate("CAV1", xy=(cv_.log2FC, -np.log10(cv_.padj)), xytext=(-3.5, 0), textcoords="offset points", ha="right", va="center", fontsize=6, zorder=6)   # left of its point
L.text(89.0, R3 - 4.8, "Macrophage DE, 4 patients (DESeq2)", ha="center", va="center", fontsize=6)   # subtitle, as "Example: GBM9 Core"
# ---------------------------------------------------------------- e: selected genes, per patient
head("e", "Selected genes, per patient", 116.0, R3)
EP = ["GBM1", "GBM7", "GBM9", "GBM10"]
P = pd.read_csv(NDE / "deseq2/per_patient_log2FC.csv").set_index("gene").loc[EG, EP]; RV = DV.set_index("gene").loc[EG]
ex = ax_mm(131.0, 9.0, 27.0, R3 - 19.0); yv = {g: len(EG) - 1 - i for i, g in enumerate(EG)}; yv["GPNMB"] += .55; yv["TGFBI"] += .55
def fq(q):
    if q < 1e-3: m_, e_ = f"{q:.0e}".split("e"); return f"q = {m_} × 10", f"−{abs(int(e_))}"   # base + exponent, both 6 pt
    return f"q = {q:.2g}", None
for g in EG:
    for k, p in enumerate(EP): ex.scatter(P.at[g, p], yv[g] + (k - 1.5) * .09, s=8, color=PCOL[p], lw=0, zorder=3)
    ex.plot([RV.at[g, "log2FC"]] * 2, [yv[g] - .28, yv[g] + .28], color="black", lw=1.2, zorder=4, solid_capstyle="butt")
    npos = int((np.sign(P.loc[g]) == np.sign(RV.at[g, "log2FC"])).sum())
    b_, e_ = fq(RV.at[g, "padj"]); bt0 = ex.text(1.03, yv[g], b_ if e_ else f"{b_} ({npos}/4)", transform=ex.get_yaxis_transform(), va="center", ha="left", fontsize=6)
    if e_:   # exponent at 6 pt, centred on the top of the base text; then the patient count on the base line
        et_ = ex.annotate(e_, xy=(1, 1), xycoords=bt0, xytext=(.3, -.6), textcoords="offset points", ha="left", va="center", fontsize=6)
        ex.annotate(f" ({npos}/4)", xy=(1, .5), xycoords=(et_, bt0), ha="left", va="center", fontsize=6)
ex.axvline(0, color="black", lw=.5, ls=(0, (2, 2)))
ex.set_yticks([yv[g] for g in EG]); ex.set_yticklabels(EG, fontsize=6); ex.set_ylim(-.6, max(yv.values()) + .6)
ex.set_xlim(np.floor(np.nanmin(P.to_numpy())) - .3, np.ceil(np.nanmax(P.to_numpy())) + .3); ex.set_xlabel("log2FC, S4 vs S1 + S2", fontsize=6, labelpad=1)
ex.tick_params(labelsize=6, length=1.5, pad=1)
from matplotlib.transforms import blended_transform_factory as btf
bt_ = btf(ex.transAxes, ex.transData); ex.plot([-.40, -.40], [yv["P2RY13"] - .3, yv["P2RY12"] + .3], color="black", lw=.6, transform=bt_, clip_on=False)
ex.text(-.47, (yv["P2RY12"] + yv["P2RY13"]) / 2, "Homeostatic\nmicroglia", rotation=90, ha="center", va="center", fontsize=6, linespacing=1.0, transform=bt_)
for s_ in ("top", "right"): ex.spines[s_].set_visible(False)
kx_ = 118.0; ky_ = R3 - 5.0
for p in EP: L.scatter([kx_], [ky_], s=7, color=PCOL[p], lw=0); L.text(kx_ + 1.3, ky_, p, fontsize=6, va="center"); kx_ += 4.0 + 1.2 * len(p)
L.plot([kx_, kx_], [ky_ - 1.0, ky_ + 1.0], color="black", lw=1.2, solid_capstyle="butt"); L.text(kx_ + 1.3, ky_, "DESeq2 estimate", fontsize=6, va="center")
MY = {"P2RY12": 8.4, "CX3CR1": 6.0, "P2RY13": 3.6}   # rightmost point on top, so the leaders (from the left edge of each label) do not cross
for g in MG:
    r_ = T.set_index("gene").loc[g]; assert r_.de_gene
    vx.annotate(g, xy=(r_.log2FC, -np.log10(r_.padj)), xytext=(0, MY[g]), fontsize=6, ha="center", va="center", zorder=6,
                bbox=dict(fc="white", ec="none", pad=.4), arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=0, shrinkB=2, relpos=(0, .5)))
repel(vx, VLAB, extra_pts=[(xx_, yy_) for yy_ in MY.values() for xx_ in (-.5, -.2, .1, .4)] + [(r.log2FC, -np.log10(r.padj)) for r in T[T.de_gene].itertuples()] + [(xx_, GPY + dy_) for xx_ in (1.55, 1.95, 2.35) for dy_ in (.4, 1.4)] + [(1.95 + .53 * t_, GPY - 3.33 * t_) for t_ in (.2, .4, .6, .8)] + [(lo_.log2FC + dx_, -np.log10(lo_.padj) + dy_) for dx_ in (-.2, 0, .2) for dy_ in (1.0, 2.0)] + [(cv_.log2FC - dx_, -np.log10(cv_.padj)) for dx_ in (.25, .5, .75)])   # keep the TGFBI label free   # after all axes are placed; avoid all DE points
if __name__ == "__main__":
    assert not any((FIG / f"drafts/figure5_v13.{e}").exists() for e in ("png", "pdf"))
    for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/figure5_v13.{ext}", dpi=600)
print("size mm", WMM, HMM, "| row 2 title y", round(R2, 1), "| matrix x", X0, "-", round(AX1, 1), "| matrix bottom", round(gbot, 1), "| cells", ncell,
      "| volcano labels", [v[2] for v in VLAB])
