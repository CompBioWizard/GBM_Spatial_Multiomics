#!/usr/bin/env python3
"""Figure 1 panel c: H&E and Xenium nuclei on the same section, adapted from Figures/Figure2_Alignment/scripts/panel_a_he_zoom.py.

Content: 2 x 2 method tiles, a 250-um field with all Xenium nucleus outlines on the H&E, and a close-up (no whole-ROI H&E; panel b shows the
whole tissue).  Example ROI GBM3_Edge, the ROI of panel b (H&E residual 0.77 um, 97.2 % of H&E nuclei matched; GBM7_Core 0.80 um, 97.5 %).
Visible text says 'ROI' rather than 'core', to avoid confusion with the tumour Core region.
Method shown: H&E nuclei segmented by CellViT (segmentation only, no CellViT classes), Xenium nuclei, per-ROI affine ICP (MI warm start;
25 iterations, 12-um gate, >= 30 inliers), matched = mutual nearest neighbours < 5 um.
Window rules (fixed before drawing): 250-um window with >= 85 % tissue maximising 10 x n distinct labels + n cells; inside
it, the 50-um window with the most matched nuclei; method tiles = 45-um window around its centre.  Choices saved in data/panel_c_he_choices.json.
Output: drafts/panel_c_he_align_archive.{png,pdf} (133 x 52 mm)"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, tifffile, pyarrow.dataset as ds
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, ConnectionPatch, FancyBboxPatch, FancyArrowPatch
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure1"; R = "GBM3_Edge"; UM = 0.25
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
LMAP = {"macrophage-like": "Macrophage-like", "microglia-like": "Microglia-like", "T-like": "T-like", "oligodendrocyte": "Oligodendrocyte", "normal OPC": "OPC (non-malignant)",
        "normal astrocyte": "Astrocyte-lineage", "neuron": "Neuron", "vascular": "Vascular", "fibroblast-like": "Fibroblast/stromal"}
QC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_HE_alignment/alignment_results/tables/per_core_alignment_qc.tsv", sep="\t").set_index("spot_id")
img = tifffile.imread(ROOT / f"HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff/{R}_HE_tight_level0_0p25um.ome.tif")[..., :3]; H, W = img.shape[:2]
tr = json.load(open(ROOT / f"IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms/{R}_transforms.json"))["he_methods"]["validated_per_core_tight_affine"]
A, cb = tr["xenium_to_he_fullpx_selected"], tr["tight_crop_bounds_level0"]
def to_px(x, y): return A["a"] * x + A["b"] * y + A["c"] - cb[0], A["d"] * x + A["e"] * y + A["f"] - cb[1]
o = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").obs; o = o[o["sample"].astype(str) == R].copy()
o["px"], o["py"] = to_px(o.x_centroid.values, o.y_centroid.values)
o["disp"] = [a if c == "malignant" else LMAP.get(a, "QC") for a, c in zip(o.annotation.astype(str), o.call.astype(str))]
o = o[(o.px >= 0) & (o.px < W) & (o.py >= 0) & (o.py < H)]
tissue = img.mean(2) < 220
pool = pd.read_parquet(ROOT / "embeddings/cell_pool_16um.parquet"); pool = pool[pool.spot_id == R]
Z = int(250 / UM); best = None
for y0 in range(0, H - Z, int(20 / UM)):
    for x0 in range(0, W - Z, int(20 / UM)):
        if tissue[y0:y0 + Z, x0:x0 + Z].mean() < 0.85: continue
        c = o[(o.px >= x0) & (o.px < x0 + Z) & (o.py >= y0) & (o.py < y0 + Z) & (o.disp != "QC")]; s = 10 * c.disp.nunique() + len(c)
        if best is None or s > best[0]: best = (s, x0, y0)
_, zx, zy = best
M = int(50 / UM); bm = None
inz = pool[(pool.cellvit_x_local_px >= zx) & (pool.cellvit_x_local_px < zx + Z) & (pool.cellvit_y_local_px >= zy) & (pool.cellvit_y_local_px < zy + Z)]
for y0 in range(zy, zy + Z - M + 1, int(5 / UM)):
    for x0 in range(zx, zx + Z - M + 1, int(5 / UM)):
        n = int(((inz.cellvit_x_local_px >= x0) & (inz.cellvit_x_local_px < x0 + M) & (inz.cellvit_y_local_px >= y0) & (inz.cellvit_y_local_px < y0 + M)).sum())
        if bm is None or n > bm[0]: bm = (n, x0, y0)
_, mx, my = bm
ids = list(o.index[(o.px >= mx - 40) & (o.px < mx + M + 40) & (o.py >= my - 40) & (o.py < my + M + 40)])
nb = ds.dataset(ROOT / "Xenium Dataset/nucleus_boundaries.parquet").to_table(filter=ds.field("cell_id").isin(ids)).to_pandas()
json.dump({"roi": R, "zoom250_px": [int(zx), int(zy), Z], "zoom40_px": [int(mx), int(my), M], "matched_in_zoom40": int(bm[0]),
           "residual_median_um": float(QC.loc[R, "final_median_matched_distance_um"]), "matched_fraction": float(QC.loc[R, "final_xenium_matched_fraction"])},
          open(FIG / "data/panel_c_he_choices.json", "w"), indent=1)
# ---------------- drawing ----------------
import glob
WMM, HMM = 133, 52; fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
FR, FW = "0.55", 0.4
def ax_mm(x, y, w, h):
    a = fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM]); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_linewidth(FW); s_.set_color(FR)
    return a
def sub(a, t, c="black"): a.set_title(t, fontsize=6.5, pad=1.6, color=c)
def sbar(a, um, side_px, label, col):
    L = um / UM; x1 = side_px * 0.94; yb = side_px * 0.93
    a.plot([x1 - L, x1], [yb, yb], color=col, lw=1.2, solid_capstyle="butt", zorder=6); a.text(x1 - L / 2, yb - side_px * 0.03, label, color=col, ha="center", va="bottom", fontsize=6, zorder=6)
def arrow(x0, y0_, x1, y1):
    fig.patches.append(FancyArrowPatch((x0 / WMM, y0_ / HMM), (x1 / WMM, y1 / HMM), arrowstyle="-|>", mutation_scale=4.5, lw=0.5, color="0.45", transform=fig.transFigure))
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "c", fontsize=9, fontweight="bold", va="center"); fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "H&E and Xenium on the same section", fontsize=7, fontweight="bold", va="center")
TOP = HMM - 7.0; S1 = 40.5; y0 = TOP - S1
cv = json.loads(Path(glob.glob(str(ROOT / f"HE_Xenium_Dissections/Xenium_HE_alignment/cellvit_runs/per_core_20260729_215113/outputs/{R}/*/cells.json"))[0]).read_text())["cells"]
P6 = int(45 / UM); px0, py0 = mx + M // 2 - P6 // 2, my + M // 2 - P6 // 2
inw = lambda x, y: (x >= px0 - 20) & (x < px0 + P6 + 20) & (y >= py0 - 20) & (y < py0 + P6 + 20)
ids6 = list(o.index[inw(o.px.values, o.py.values)])
nb6 = ds.dataset(ROOT / "Xenium Dataset/nucleus_boundaries.parquet").to_table(filter=ds.field("cell_id").isin(ids6)).to_pandas()
XN = {cid: np.column_stack(to_px(g.vertex_x.values, g.vertex_y.values)) for cid, g in nb6.groupby("cell_id")}
CVP = [np.asarray(c["contour"], float) for c in cv]; CVP = [c for c in CVP if inw(c[:, 0].mean(), c[:, 1].mean())]
CVCOL, XCOL = "#d6336c", "#e0a800"
# method, 2 x 2 tiles
T, G0 = 18.4, 1.7; XL = 2.0; YT = y0 + S1 - T                                # 3.7 mm between tile rows for the title
def tile(x, y):
    a = ax_mm(x, y, T, T); a.set_xlim(0, P6); a.set_ylim(P6, 0); a.set_aspect("equal"); return a
def outlines(a, polys, col, lw=0.55):
    for v in polys: a.add_patch(Polygon(v - [px0, py0], closed=True, fill=False, ec=col, lw=lw))
patch = img[py0:py0 + P6, px0:px0 + P6]; faded = (255 - 0.45 * (255 - patch.mean(2, keepdims=True).repeat(3, 2))).astype(np.uint8)
t1 = tile(XL, YT); t1.imshow(patch, extent=(0, P6, P6, 0), interpolation="lanczos"); outlines(t1, CVP, CVCOL); sub(t1, "H&E nuclei (CellViT)", CVCOL)
L10 = 10 / UM; t1.plot([P6 * 0.94 - L10, P6 * 0.94], [P6 * 0.92] * 2, color="white", lw=1.0, solid_capstyle="butt"); t1.text(P6 * 0.94 - L10 / 2, P6 * 0.89, "10 µm", color="white", fontsize=6, ha="center", va="bottom")
t2 = tile(XL + T + G0, YT); t2.imshow(np.full_like(patch, 255), extent=(0, P6, P6, 0)); outlines(t2, XN.values(), XCOL); sub(t2, "Xenium nuclei", "#b38600")
t3 = tile(XL, y0); t3.imshow(faded, extent=(0, P6, P6, 0), interpolation="lanczos"); outlines(t3, CVP, CVCOL, 0.5); outlines(t3, XN.values(), XCOL, 0.5); sub(t3, "Matched nuclei")
bx = XL + T + G0; ic = fig.add_axes([(bx + 1.5) / WMM, (y0 + 7.0) / HMM, (T - 3.0) / WMM, 8.0 / HMM]); ic.set_xlim(0, 13.5); ic.set_ylim(0, 7.5); ic.axis("off"); ic.set_aspect("equal")
def grid_lines(Mx, off, col_):
    for t_ in np.linspace(0, 1, 4):
        for a_, b_ in [((t_, 0), (t_, 1)), ((0, t_), (1, t_))]:
            p_ = np.array([a_, b_]) @ Mx.T + off; ic.plot(p_[:, 0], p_[:, 1], lw=0.45, color=col_)
grid_lines(np.eye(2) * 4.0, np.array([0.3, 1.8]), "0.65")
th = np.deg2rad(18); Ma = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1.0, 0.35], [0.0, 0.85]]) * 3.8
grid_lines(Ma, np.array([9.4, 1.2]), "0.2"); ic.annotate("", xy=(7.9, 3.8), xytext=(5.0, 3.8), arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.45", mutation_scale=4.5))
fig.text((bx + T / 2) / WMM, (y0 + 4.6) / HMM, "Per-ROI affine", ha="center", va="center", fontsize=6.5, fontweight="bold")
fig.text((bx + T / 2) / WMM, (y0 + 2.0) / HMM, "ICP fit", ha="center", va="center", fontsize=6.5, fontweight="bold")
arrow(XL + T + G0 + T / 2, YT - 0.4, XL + T + G0 + T / 2, y0 + T - 0.6)
arrow(XL + T - 0.6, YT - 0.4, XL + T + G0 + 1.2, y0 + T - 0.6)
arrow(bx - 0.2, y0 + T / 2, XL + T + 0.2, y0 + T / 2)
# 250-um field: every Xenium nucleus outline on the H&E
ids_f = list(o.index[(o.px >= zx - 40) & (o.px < zx + Z + 40) & (o.py >= zy - 40) & (o.py < zy + Z + 40)])
nbf = ds.dataset(ROOT / "Xenium Dataset/nucleus_boundaries.parquet").to_table(filter=ds.field("cell_id").isin(ids_f)).to_pandas()
XM = XL + 2 * T + G0 + 4.0; a2 = ax_mm(XM, y0, S1, S1); a2.imshow(img[zy:zy + Z, zx:zx + Z], interpolation="lanczos"); a2.set_xlim(0, Z); a2.set_ylim(Z, 0)
for cid, g in nbf.groupby("cell_id"):
    vx, vy = to_px(g.vertex_x.values, g.vertex_y.values); a2.add_patch(Polygon(np.column_stack([vx - zx, vy - zy]), closed=True, fill=False, ec=XCOL, lw=0.3))
a2.add_patch(Rectangle((mx - zx, my - zy), M, M, fill=False, ec="black", lw=0.7)); sub(a2, "Xenium nuclei on H&E"); sbar(a2, 50, Z, "50 µm", "black")
# close-up
XR = XM + S1 + 4.0; a3 = ax_mm(XR, y0, S1, S1); a3.imshow(img[my:my + M, mx:mx + M], interpolation="lanczos"); a3.set_xlim(0, M); a3.set_ylim(M, 0)
for cid, g in nb.groupby("cell_id"):
    vx, vy = to_px(g.vertex_x.values, g.vertex_y.values); a3.add_patch(Polygon(np.column_stack([vx - mx, vy - my]), closed=True, fill=False, ec=XCOL, lw=0.7))
sub(a3, "Close-up"); sbar(a3, 10, M, "10 µm", "white")
for (bx_, by_), (fx, fy) in (((mx - zx + M, my - zy), (XR, y0 + S1)), ((mx - zx + M, my - zy + M), (XR, y0))):
    fig.add_artist(ConnectionPatch((bx_, by_), (fx / WMM, fy / HMM), coordsA="data", coordsB="figure fraction", axesA=a2, color="0.55", lw=0.4))
for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/panel_c_he_align_archive.{ext}", dpi=600)
print(json.load(open(FIG / "data/panel_c_he_choices.json")), "field nuclei", nbf.cell_id.nunique())
